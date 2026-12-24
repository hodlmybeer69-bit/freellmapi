import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { GoogleProvider, SKIP_THOUGHT_SIGNATURE } from '../../providers/google.js';

// 25-12: Gemini (ook gemini-2.5-flash) geeft 400 "Function call is missing a thought_signature"
// als de eerste functionCall van een stap geen handtekening heeft. LiveKit-agents (Jarvis)
// stuurt alleen tool_calls[].extra_content.google.thought_signature terug.

function okFetch(capture: { body?: any }, parts: any[] = [{ text: 'ok' }]) {
  return vi.spyOn(global, 'fetch').mockImplementation(async (_url, init) => {
    capture.body = JSON.parse((init as any).body);
    return {
      ok: true,
      json: () => Promise.resolve({
        candidates: [{ content: { parts }, finishReason: 'STOP' }],
        usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
      }),
    } as any;
  });
}

const history = (toolCalls: any[]) => [
  { role: 'user' as const, content: 'Weather?' },
  { role: 'assistant' as const, content: null, tool_calls: toolCalls },
  { role: 'tool' as const, tool_call_id: toolCalls[0].id, content: '{"temp":12}' },
];

describe('GoogleProvider thought signatures', () => {
  let provider: GoogleProvider;
  beforeEach(() => { provider = new GoogleProvider(); });
  afterEach(() => { vi.restoreAllMocks(); });

  it('geeft de handtekening ook als extra_content.google terug (Gemini OpenAI-compat-vorm)', async () => {
    const cap: { body?: any } = {};
    okFetch(cap, [{ functionCall: { id: 'c1', name: 'get_weather', args: { city: 'Paris' } }, thoughtSignature: 'sig_A' }]);
    const res = await provider.chatCompletion('k', [{ role: 'user', content: 'Weather?' }], 'gemini-2.5-flash');
    const tc = res.choices[0].message.tool_calls![0];
    expect(tc.thought_signature).toBe('sig_A');
    expect(tc.extra_content?.google?.thought_signature).toBe('sig_A');
  });

  it('leest de handtekening uit extra_content.google als het platte veld ontbreekt', async () => {
    const cap: { body?: any } = {};
    okFetch(cap);
    await provider.chatCompletion('k', history([
      { id: 'c1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
        extra_content: { google: { thought_signature: 'sig_B' } } },
    ]) as any, 'gemini-2.5-flash');
    const model = cap.body.contents.find((c: any) => c.role === 'model');
    expect(model.parts[0].thoughtSignature).toBe('sig_B');
  });

  it('zet de dummy alleen op de eerste call zonder handtekening (bv. call van Groq)', async () => {
    const cap: { body?: any } = {};
    okFetch(cap);
    await provider.chatCompletion('k', history([
      { id: 'c1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } },
      { id: 'c2', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Rome"}' } },
    ]) as any, 'gemini-2.5-flash');
    const model = cap.body.contents.find((c: any) => c.role === 'model');
    expect(model.parts[0].thoughtSignature).toBe(SKIP_THOUGHT_SIGNATURE);
    expect(model.parts[1].thoughtSignature).toBeUndefined();
  });

  it('laat een echte handtekening ongemoeid', async () => {
    const cap: { body?: any } = {};
    okFetch(cap);
    await provider.chatCompletion('k', history([
      { id: 'c1', type: 'function', function: { name: 'get_weather', arguments: '{}' }, thought_signature: 'sig_C' },
    ]) as any, 'gemini-2.5-flash');
    const model = cap.body.contents.find((c: any) => c.role === 'model');
    expect(model.parts[0].thoughtSignature).toBe('sig_C');
  });
});
