import crypto from 'crypto';
import { Router } from 'express';
import type { Request, Response } from 'express';
import { z } from 'zod';
import type { ChatMessage } from '@freellmapi/shared/types.js';
import { routeRequest, recordRateLimitHit, recordSuccess, type RouteResult } from '../services/router.js';
import type { ChatContentPart } from '@freellmapi/shared/types.js';
import { recordRequest, recordTokens, setCooldown } from '../services/ratelimit.js';
import { canSpendPaid, estimateCostUsd, recordPaidSpend, getSpentTodayUsd, getDailyCapUsd } from '../services/paidGuard.js';
import { getDb, getUnifiedApiKey } from '../db/index.js';

export const proxyRouter = Router();

// Constant-time string comparison for the unified API key. Plain `===` leaks
// length and per-character timing, which a network attacker could in principle
// use to recover the key one byte at a time.
function timingSafeStringEqual(provided: string, expected: string): boolean {
  const a = Buffer.from(provided);
  const b = Buffer.from(expected);
  // Compare against a same-length buffer regardless of input length so the
  // comparison itself runs in constant time; the explicit length check at the
  // end is what actually decides equality when lengths differ.
  const compareA = a.length === b.length ? a : Buffer.alloc(b.length);
  return crypto.timingSafeEqual(compareA, b) && a.length === b.length;
}

// Sticky sessions: track which model served each "session"
// Key: hash of first user message → model_db_id
// This prevents model switching mid-conversation which causes hallucination
const stickySessionMap = new Map<string, { modelDbId: number; lastUsed: number }>();
const STICKY_TTL_MS = 30 * 60 * 1000; // 30 min session TTL

function getSessionKey(messages: ChatMessage[]): string {
  // Use the first user message as session identifier — clients like Hermes
  // re-send the full conversation each turn, so the first user message is
  // stable across turns. Hash the FULL message (not a 100-char slice) so
  // distinct conversations with identical openings don't collide.
  const firstUser = messages.find(m => m.role === 'user');
  if (!firstUser || typeof firstUser.content !== 'string') return '';
  const hash = crypto.createHash('sha1').update(firstUser.content).digest('hex');
  return `${hash}:${messages.length > 2 ? 'multi' : 'single'}`;
}

function getStickyModel(messages: ChatMessage[]): number | undefined {
  // Only apply sticky for multi-turn (has assistant messages = continuation)
  const hasAssistant = messages.some(m => m.role === 'assistant');
  if (!hasAssistant) return undefined;

  const key = getSessionKey(messages);
  if (!key) return undefined;

  const entry = stickySessionMap.get(key);
  if (!entry) return undefined;

  if (Date.now() - entry.lastUsed > STICKY_TTL_MS) {
    stickySessionMap.delete(key);
    return undefined;
  }
  return entry.modelDbId;
}

function setStickyModel(messages: ChatMessage[], modelDbId: number) {
  const key = getSessionKey(messages);
  if (!key) return;
  stickySessionMap.set(key, { modelDbId, lastUsed: Date.now() });

  // Cleanup old entries
  if (stickySessionMap.size > 500) {
    const now = Date.now();
    for (const [k, v] of stickySessionMap) {
      if (now - v.lastUsed > STICKY_TTL_MS) stickySessionMap.delete(k);
    }
  }
}

// OpenAI-compatible /models endpoint (used by Hermes for metadata)
proxyRouter.get('/models', (_req: Request, res: Response) => {
  const db = getDb();
  const models = db.prepare('SELECT platform, model_id, display_name, context_window FROM models WHERE enabled = 1 ORDER BY intelligence_rank').all() as any[];
  res.json({
    object: 'list',
    data: models.map(m => ({
      id: m.model_id,
      object: 'model',
      created: 0,
      owned_by: m.platform,
      name: m.display_name,
      context_window: m.context_window,
    })),
  });
});

const MAX_RETRIES = 20;

/**
 * Normalize an assistant message so the `content` field is always PRESENT.
 *
 * On a tool-call turn, providers legitimately return no text — but they differ
 * in HOW: Google/OpenRouter emit `"content": null` (key present), while Groq
 * OMITS the `content` key entirely. Some agentic clients (Hermes One) read the
 * assistant message as "empty" when the key is absent and silently retry the
 * turn forever — an infinite spin with no error surfaced. Forcing an explicit
 * empty string makes every provider's tool-call response look identical and is
 * semantically equivalent to "no text content" under the OpenAI spec.
 */
function ensureAssistantContent(message: any): void {
  if (!message || typeof message !== 'object') return;
  if (message.content === undefined) {
    message.content = '';
  }
}

/** Apply content normalization to every choice in a non-streaming completion. */
function normalizeCompletion(result: any): void {
  if (!result?.choices) return;
  for (const choice of result.choices) {
    ensureAssistantContent(choice?.message);
  }
}

/**
 * Normalize a streaming chunk's deltas: only when a delta carries tool_calls
 * but omits content, so ordinary text-delta chunks aren't padded with "".
 */
function normalizeStreamChunk(chunk: any): void {
  if (!chunk?.choices) return;
  for (const choice of chunk.choices) {
    const delta = choice?.delta;
    if (delta && delta.tool_calls && delta.content === undefined) {
      delta.content = '';
    }
  }
}

const toolCallSchema = z.object({
  id: z.string().min(1),
  type: z.literal('function'),
  function: z.object({
    name: z.string().min(1),
    arguments: z.string(),
  }),
  thought_signature: z.string().optional(),
  // Gemini OpenAI-compat-vorm: tool_calls[].extra_content.google.thought_signature.
  // LiveKit-agents (Jarvis) stuurt de handtekening alleen zo terug (25-12).
  extra_content: z.object({
    google: z.object({ thought_signature: z.string().optional() }).passthrough().optional(),
  }).passthrough().optional(),
});

const systemMessageSchema = z.object({
  role: z.literal('system'),
  content: z.string(),
  name: z.string().optional(),
});

// Multimodaal: een user-bericht is óf een kale string, óf een lijst delen.
// Alleen `data:image/...;base64,` gaat erdoor. Een http(s)-URL wordt geweigerd
// en niet opgehaald: de gateway draait binnen ons netwerk, dus zelf fetchen
// zou een SSRF-oppervlak openen dat we hier niet nodig hebben.
const DATA_URL_RE = /^data:image\/(jpeg|jpg|png|webp|gif);base64,[A-Za-z0-9+/]+=*$/;

const contentPartSchema = z.union([
  z.object({ type: z.literal('text'), text: z.string() }),
  z.object({
    type: z.literal('image_url'),
    image_url: z.object({
      url: z.string().refine(u => DATA_URL_RE.test(u), {
        message: 'image_url.url must be a data:image/...;base64,... URL (remote URLs are not fetched by this gateway)',
      }),
      detail: z.enum(['low', 'high', 'auto']).optional(),
    }),
  }),
]);

const userMessageSchema = z.object({
  role: z.literal('user'),
  content: z.union([z.string(), z.array(contentPartSchema).min(1)]),
  name: z.string().optional(),
});

const assistantMessageSchema = z.object({
  role: z.literal('assistant'),
  content: z.string().nullable().optional(),
  name: z.string().optional(),
  tool_calls: z.array(toolCallSchema).optional(),
}).refine((msg) => {
  const hasContent = typeof msg.content === 'string' && msg.content.length > 0;
  const hasToolCalls = (msg.tool_calls?.length ?? 0) > 0;
  return hasContent || hasToolCalls;
}, {
  message: 'assistant messages must include non-empty content or tool_calls',
});

const toolMessageSchema = z.object({
  role: z.literal('tool'),
  content: z.string(),
  tool_call_id: z.string().min(1),
  name: z.string().optional(),
});

const toolDefinitionSchema = z.object({
  type: z.literal('function'),
  function: z.object({
    name: z.string().min(1),
    description: z.string().optional(),
    parameters: z.record(z.string(), z.unknown()).optional(),
    strict: z.boolean().optional(),
  }),
});

const toolChoiceSchema = z.union([
  z.enum(['none', 'auto', 'required']),
  z.object({
    type: z.literal('function'),
    function: z.object({
      name: z.string().min(1),
    }),
  }),
]);

const chatCompletionSchema = z.object({
  messages: z.array(z.union([
    systemMessageSchema,
    userMessageSchema,
    assistantMessageSchema,
    toolMessageSchema,
  ])).min(1),
  model: z.string().optional(),
  temperature: z.number().min(0).max(2).optional(),
  max_tokens: z.number().int().positive().optional(),
  top_p: z.number().min(0).max(1).optional(),
  stream: z.boolean().optional(),
  tools: z.array(toolDefinitionSchema).optional(),
  tool_choice: toolChoiceSchema.optional(),
  parallel_tool_calls: z.boolean().optional(),
  // Opt-in to the paid tier up-front (default false = free-first, unchanged for
  // B3/B4). Used by the swarm to deliberately route heavy reasoning to a pinned
  // paid model (e.g. Kimi K2.5). Still gated by the daily spend cap.
  allow_paid: z.boolean().optional(),
});

function isRetryableError(err: any): boolean {
  const msg = (err.message ?? '').toLowerCase();
  return msg.includes('429') || msg.includes('rate limit') || msg.includes('too many requests')
    || msg.includes('quota') || msg.includes('resource_exhausted')
    || msg.includes('aborted') || msg.includes('timeout') || msg.includes('etimedout')
    || msg.includes('econnrefused') || msg.includes('econnreset')
    || msg.includes('503') || msg.includes('unavailable')
    || msg.includes('500') || msg.includes('internal server error')
    // A stale/decommissioned upstream model id (free-tier models churn often)
    // returns 404 model_not_found. For a FALLBACK proxy the correct behaviour
    // is to skip that route and fall through to the next model in the chain —
    // NOT to 502 the whole request. Pinned-model requests are pre-validated
    // against the enabled catalog (see ~line 266) so a genuine typo still 400s
    // before this loop; only catalog rows whose upstream id went stale reach here.
    || msg.includes('404') || msg.includes('not found') || msg.includes('does not exist')
    || msg.includes('model_not_found') || msg.includes('unavailable_model')
    // A per-key account restriction (e.g. Groq "Organization has been restricted")
    // is a permanent failure for THAT key but the other keys / models are fine.
    // Treat it as retryable so routeRequest skips the bad key and falls through
    // instead of 502-ing a request that other keys could have served.
    || msg.includes('organization has been restricted')
    // 402 Payment Required: this provider's free allowance is spent (or the
    // account balance hit zero). Same shape as the two cases above — permanently
    // dead for THIS route, nothing wrong with the rest of the chain. On 20-8
    // Cerebras started answering 402 on every call and, because 402 was missing
    // here, one exhausted provider 502'd the entire proxy: the demo factory got
    // "Bad Gateway" on all four languages and silently shipped placeholder-only
    // sites, one of which went out as a real email to a prospect.
    // Note this can only fail over to other FREE routes — paid models still
    // require the explicit allowPaid opt-in in routeRequest(), so this never
    // turns a free request into a billable one.
    || msg.includes('402') || msg.includes('payment required')
    || msg.includes('insufficient balance') || msg.includes('insufficient_quota');
}

// A 413 "request too large" is NOT a transient rate limit — it means THIS request
// exceeds the model's per-request / TPM size cap (e.g. Groq free tier caps
// llama-3.3-70b at 12000 TPM, so a 26k-token request 413s every time). Retrying
// the same small-limit model is pointless, but failing over to a higher-limit model
// (e.g. gemini-2.5-flash, 1M context) serves the request. Unlike a rate limit, we do
// NOT cooldown/penalize the model afterwards — it's still fine for smaller requests.
function isRequestTooLargeError(err: any): boolean {
  const msg = (err.message ?? '').toLowerCase();
  return msg.includes('413') || msg.includes('request too large')
    || msg.includes('request_too_large') || msg.includes('too large for model')
    || msg.includes('tokens per minute') || msg.includes('reduce your message size')
    || msg.includes('context length') || msg.includes('maximum context')
    || msg.includes('context_length_exceeded') || msg.includes('too many tokens');
}

proxyRouter.post('/chat/completions', async (req: Request, res: Response) => {
  const start = Date.now();

  // Authenticate with unified API key. Local requests (127.0.0.1) skip the check
  // since they came from the same machine running the server. Non-local requests
  // MUST present a valid Bearer token — missing or wrong → 401.
  //
  // Note: req.ip is the actual TCP socket peer because we never set
  // `trust proxy`, so X-Forwarded-For cannot spoof a localhost identity.
  // If a future change enables `trust proxy`, this localhost bypass MUST be
  // re-evaluated.
  const isLocal = req.ip === '127.0.0.1' || req.ip === '::1' || req.ip === '::ffff:127.0.0.1';
  if (!isLocal) {
    const token = req.headers.authorization?.replace(/^Bearer\s+/i, '');
    const unifiedKey = getUnifiedApiKey();
    if (!token || !timingSafeStringEqual(token, unifiedKey)) {
      res.status(401).json({
        error: { message: 'Invalid API key', type: 'authentication_error' },
      });
      return;
    }
  }

  // Validate request
  const parsed = chatCompletionSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({
      error: {
        message: `Invalid request: ${parsed.error.errors.map(e => e.message).join(', ')}`,
        type: 'invalid_request_error',
      },
    });
    return;
  }

  const { model: requestedModel, temperature, max_tokens, top_p, stream, tools, tool_choice, parallel_tool_calls, allow_paid } = parsed.data;
  const messages: ChatMessage[] = parsed.data.messages.map((m): ChatMessage => {
    if (m.role === 'assistant') {
      return {
        role: 'assistant',
        content: m.content ?? null,
        ...(m.name ? { name: m.name } : {}),
        ...(m.tool_calls ? { tool_calls: m.tool_calls.map(tc => ({
          id: tc.id,
          type: tc.type,
          function: tc.function,
          thought_signature: tc.thought_signature ?? tc.extra_content?.google?.thought_signature,
        })) } : {}),
      };
    }

    if (m.role === 'tool') {
      return {
        role: 'tool',
        content: m.content,
        tool_call_id: m.tool_call_id,
        ...(m.name ? { name: m.name } : {}),
      };
    }

    return {
      role: m.role,
      content: m.content,
      ...(m.name ? { name: m.name } : {}),
    };
  });

  // Token estimation is intentionally a heuristic (~4 chars per token). Used
  // for routing decisions (skip a model whose budget is too small) and for
  // streaming bookkeeping where the provider doesn't echo a final usage count.
  // Non-streaming requests reconcile against the provider's real `usage` block
  // (see line ~340). Streaming will drift from real consumption — accepted
  // tradeoff because per-request usage isn't always returned mid-stream.
  // Count EVERYTHING the provider's tokenizer will see, not just string content.
  // The previous version skipped any non-string content (`typeof !== 'string'`),
  // so tool_calls, multimodal array content, AND the `tools` definitions were all
  // estimated as zero tokens. For a tool-calling agent the tool schemas alone are
  // several thousand tokens — that undercount let the router pick a small-TPM model
  // (Groq llama-3.3-70b, 12k TPM) for a 26k-token request, which then 413s upstream.
  const charLen = (v: unknown): number => {
    if (v == null) return 0;
    if (typeof v === 'string') return v.length;
    try { return JSON.stringify(v).length; } catch { return 0; }
  };
  // Een afbeelding is GEEN tekst. Zou je de base64 als karakters tellen, dan
  // schat een foto van 1 MB ~250.000 tokens en valt elke route af op zijn
  // TPM-limiet — de aanvraag krijgt dan 429 terwijl er niets aan de hand is.
  // Providers rekenen een plaatje af als een vast blok; 1.200 is de ruime kant
  // van wat Gemini/GPT-4o voor een enkel beeld in rekening brengen.
  const TOKENS_PER_IMAGE = 1200;
  const contentTokens = (v: unknown): number => {
    if (Array.isArray(v)) {
      return (v as ChatContentPart[]).reduce((n, part) => {
        if (part?.type === 'image_url') return n + TOKENS_PER_IMAGE;
        return n + Math.ceil(charLen((part as { text?: string })?.text) / 4);
      }, 0);
    }
    return Math.ceil(charLen(v) / 4);
  };
  const estimatedInputTokens = messages.reduce((sum, m) => {
    let tokens = contentTokens(m.content);
    if (m.role === 'assistant' && m.tool_calls) tokens += Math.ceil(charLen(m.tool_calls) / 4);
    return sum + tokens;
  }, 0);
  // Tool/function definitions are part of the prompt the model is billed for.
  const estimatedToolTokens = tools ? Math.ceil(charLen(tools) / 4) : 0;
  const estimatedTotal = estimatedInputTokens + estimatedToolTokens + (max_tokens ?? 1000);

  // Draagt deze aanvraag een afbeelding? Zo ja, dan mag hij ALLEEN naar een
  // model dat beeld kan lezen. Een tekstmodel weigert zo'n verzoek namelijk
  // niet: het krijgt het beeld nooit te zien en verzint een antwoord over
  // niets. Dat is precies de stille kwaliteits-noodgreep die we niet willen —
  // liever een harde 400 dan een plausibel verzonnen oordeel.
  const requireVision = messages.some(
    m => Array.isArray(m.content) && (m.content as ChatContentPart[]).some(part => part?.type === 'image_url')
  );

  // Explicit `model` field pins routing. If the catalog has no enabled row
  // matching the requested id, return 400 — silently auto-routing to a
  // different model would be surprising to OpenAI-compatible clients.
  // Sticky-session is the fallback when no `model` field was sent at all.
  let preferredModel: number | undefined;
  // An explicit pin of a PAID model is itself a deliberate opt-in to the paid
  // tier (the swarm pins Kimi K2.5 this way via profile config, which can't
  // easily add an `allow_paid` body param). Still cap-gated below.
  let requestedModelIsPaid = false;
  if (requestedModel) {
    const db = getDb();
    const enabled = db.prepare('SELECT id, is_paid, supports_vision FROM models WHERE model_id = ? AND enabled = 1').get(requestedModel) as { id: number; is_paid: number; supports_vision: number } | undefined;
    if (enabled && requireVision && !enabled.supports_vision) {
      // Expliciet gevraagd model kan geen beeld: zeggen wat er mis is, niet
      // stilletjes naar een ander model afbuigen (dat verbergt de fout tot in
      // de uitkomst).
      res.status(400).json({
        error: {
          message: `Model '${requestedModel}' cannot read images. Call /v1/models and pick one with supports_vision, or omit 'model' to auto-route.`,
          type: 'invalid_request_error',
          code: 'model_lacks_vision',
        },
      });
      return;
    }
    if (enabled) {
      preferredModel = enabled.id;
      requestedModelIsPaid = !!enabled.is_paid;
    } else {
      const disabled = db.prepare('SELECT id FROM models WHERE model_id = ?').get(requestedModel) as { id: number } | undefined;
      const reason = disabled ? 'is disabled' : 'is not in the catalog';
      res.status(400).json({
        error: {
          message: `Model '${requestedModel}' ${reason}. Omit the 'model' field to auto-route, or call /v1/models for the available list.`,
          type: 'invalid_request_error',
          code: 'model_not_found',
        },
      });
      return;
    }
  } else {
    preferredModel = getStickyModel(messages);
  }

  // Retry loop: on 429/rate limit, skip that model+key and try the next one
  const skipKeys = new Set<string>();
  let lastError: any = null;
  // Free-first: paid models stay out of routing until every free route is
  // exhausted AND the daily spend cap still has room (see services/paidGuard).
  // EXCEPTION: a caller may opt in to the paid tier up-front via `allow_paid`
  // (the swarm uses this to deliberately route heavy reasoning to Kimi K2.5).
  // The daily cap STILL gates it — if today's spend is maxed, allowPaid stays
  // false and routing silently falls back to the free tier instead of erroring.
  const estimatedPaidCost = estimateCostUsd('google/gemini-2.5-flash', estimatedInputTokens, max_tokens ?? 1000);
  let allowPaid = (allow_paid === true || requestedModelIsPaid) && canSpendPaid(estimatedPaidCost);

  for (let attempt = 0; attempt < MAX_RETRIES; attempt++) {
    let route: RouteResult;
    try {
      route = routeRequest(estimatedTotal, skipKeys.size > 0 ? skipKeys : undefined, preferredModel, allowPaid, requireVision);
    } catch (err: any) {
      // Free routes exhausted. Escalate to the paid last-resort tier once, if
      // the cap allows, before surfacing an error to the client.
      if (!allowPaid && canSpendPaid(estimatedPaidCost)) {
        allowPaid = true;
        console.warn(`[Paid] all free routes exhausted — escalating to paid tier (est. $${estimatedPaidCost.toFixed(4)}, today $${getSpentTodayUsd().toFixed(4)}/$${getDailyCapUsd().toFixed(2)})`);
        continue;
      }
      // No more models available
      if (lastError) {
        res.status(429).json({
          error: {
            message: `All models rate-limited. Last error: ${lastError.message}`,
            type: 'rate_limit_error',
          },
        });
      } else {
        res.status(err.status ?? 503).json({
          error: { message: err.message, type: 'routing_error' },
        });
      }
      return;
    }

    recordRequest(route.platform, route.modelId, route.keyId);

    try {
      if (stream) {
        // Lazy header set: pre-stream errors stay retryable (no headers sent yet);
        // mid-stream errors emit an `error` SSE frame so the client sees a real signal
        // instead of a silently truncated stream.
        let totalOutputTokens = 0;
        let streamStarted = false;
        try {
          const gen = route.provider.streamChatCompletion(
            route.apiKey, messages, route.modelId,
            { temperature, max_tokens, top_p, tools, tool_choice, parallel_tool_calls },
          );

          for await (const chunk of gen) {
            if (!streamStarted) {
              res.setHeader('Content-Type', 'text/event-stream');
              res.setHeader('Cache-Control', 'no-cache');
              res.setHeader('Connection', 'keep-alive');
              res.setHeader('X-Routed-Via', `${route.platform}/${route.modelId}`);
              if (attempt > 0) res.setHeader('X-Fallback-Attempts', String(attempt));
              streamStarted = true;
            }
            const text = chunk.choices[0]?.delta?.content ?? '';
            totalOutputTokens += Math.ceil(text.length / 4);
            normalizeStreamChunk(chunk);
            res.write(`data: ${JSON.stringify(chunk)}\n\n`);
          }

          if (!streamStarted) {
            // Upstream returned no chunks — emit minimal successful stream.
            res.setHeader('Content-Type', 'text/event-stream');
            res.setHeader('X-Routed-Via', `${route.platform}/${route.modelId}`);
          }
          res.write('data: [DONE]\n\n');
          res.end();

          recordTokens(route.platform, route.modelId, route.keyId, estimatedInputTokens + totalOutputTokens);
          recordSuccess(route.modelDbId);
          if (route.isPaid) {
            recordPaidSpend(estimateCostUsd(route.modelId, estimatedInputTokens, totalOutputTokens));
          }
          setStickyModel(messages, route.modelDbId);
          logRequest(route.platform, route.modelId, 'success', estimatedInputTokens, totalOutputTokens, Date.now() - start, null);
          return;
        } catch (streamErr: any) {
          if (streamStarted) {
            // Mid-stream error — finish the SSE response cleanly instead of leaving
            // the client hanging or letting Express's default handler take over.
            // Full upstream message goes to the log; the client sees a generic
            // message so we don't leak provider internals into a partial stream.
            console.error(`[Proxy] Mid-stream error from ${route.displayName}:`, streamErr.message);
            const payload = { error: { message: `Provider error (${route.displayName}): stream interrupted`, type: 'stream_error' } };
            try { res.write(`data: ${JSON.stringify(payload)}\n\n`); } catch { /* socket gone */ }
            try { res.write('data: [DONE]\n\n'); res.end(); } catch { /* socket gone */ }
            logRequest(route.platform, route.modelId, 'error', estimatedInputTokens, totalOutputTokens, Date.now() - start, streamErr.message);
            return;
          }
          // Pre-stream error — bubble to outer retry/502 handler.
          throw streamErr;
        }
      } else {
        const result = await route.provider.chatCompletion(
          route.apiKey, messages, route.modelId,
          { temperature, max_tokens, top_p, tools, tool_choice, parallel_tool_calls },
        );

        const totalTokens = result.usage?.total_tokens ?? 0;
        recordTokens(route.platform, route.modelId, route.keyId, totalTokens);
        recordSuccess(route.modelDbId);
        setStickyModel(messages, route.modelDbId);

        if (route.isPaid) {
          recordPaidSpend(estimateCostUsd(route.modelId, result.usage?.prompt_tokens ?? estimatedInputTokens, result.usage?.completion_tokens ?? 0));
        }

        // Ensure assistant `content` is always present so agentic clients that
        // treat an absent key as "empty" (and retry forever) don't hang.
        normalizeCompletion(result);

        res.setHeader('X-Routed-Via', `${route.platform}/${route.modelId}`);
        if (attempt > 0) res.setHeader('X-Fallback-Attempts', String(attempt));
        res.json(result);

        logRequest(
          route.platform, route.modelId, 'success',
          result.usage?.prompt_tokens ?? 0,
          result.usage?.completion_tokens ?? 0,
          Date.now() - start, null,
        );
        return;
      }
    } catch (err: any) {
      const latency = Date.now() - start;
      logRequest(route.platform, route.modelId, 'error', estimatedInputTokens, 0, latency, err.message);

      // Size error: this request is too big for the current model. Skip it for
      // THIS request only (no cooldown/penalty — the model stays usable for
      // smaller requests) and fall through to a higher-limit model.
      if (isRequestTooLargeError(err)) {
        skipKeys.add(`${route.platform}:${route.modelId}:${route.keyId}`);
        lastError = err;
        console.log(`[Proxy] request too large for ${route.displayName} (no cooldown), falling over to higher-limit model (attempt ${attempt + 1}/${MAX_RETRIES})`);
        continue;
      }

      if (isRetryableError(err)) {
        // Put this model+key on cooldown and try the next one
        const skipId = `${route.platform}:${route.modelId}:${route.keyId}`;
        skipKeys.add(skipId);
        setCooldown(route.platform, route.modelId, route.keyId, 120_000);
        recordRateLimitHit(route.modelDbId);
        lastError = err;
        console.log(`[Proxy] ${err.message.slice(0, 60)} from ${route.displayName}, falling back (attempt ${attempt + 1}/${MAX_RETRIES})`);
        continue;
      }

      // Non-retryable error (auth, 4xx, etc.): don't retry
      res.status(502).json({
        error: {
          message: `Provider error (${route.displayName}): ${err.message}`,
          type: 'provider_error',
        },
      });
      return;
    }
  }

  // Exhausted all retries
  res.status(429).json({
    error: {
      message: `All models rate-limited after ${MAX_RETRIES} attempts. Last: ${lastError?.message}`,
      type: 'rate_limit_error',
    },
  });
});

function logRequest(
  platform: string,
  modelId: string,
  status: string,
  inputTokens: number,
  outputTokens: number,
  latencyMs: number,
  error: string | null,
) {
  try {
    const db = getDb();
    db.prepare(`
      INSERT INTO requests (platform, model_id, status, input_tokens, output_tokens, latency_ms, error)
      VALUES (?, ?, ?, ?, ?, ?, ?)
    `).run(platform, modelId, status, inputTokens, outputTokens, latencyMs, error);
  } catch (e) {
    console.error('Failed to log request:', e);
  }
}
