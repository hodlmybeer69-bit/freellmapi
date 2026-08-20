import { describe, it, expect, beforeAll, beforeEach, afterEach, vi } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { initDb, getDb } from '../../db/index.js';

// 20-8: de demo-fabriek kreeg op élke aanroep "502 Bad Gateway", drie pogingen
// per taal, vier talen. De echte melding eronder:
//   Provider error (GPT-OSS 120B (Cerebras)): Cerebras API error 402: Payment Required
// Eén provider met een lege gratis-quota legde zo de HELE keten stil, terwijl er
// gewoon werkende gratis routes in de catalogus stonden. Gevolg: vijf demo's
// werden gebouwd met alleen plaatshouders — en één daarvan ging 19-8 als echte
// mail naar Beauty Center IJmuiden.
//
// Een 402 is voor een fallback-proxy exact hetzelfde geval als de 404 (stale
// model id) en de Groq-"organization has been restricted" die al in
// isRetryableError staan: permanent kapot voor DEZE route, niets aan de hand met
// de rest. Doorschuiven gebeurt alleen naar andere GRATIS routes — het
// allowPaid-mechanisme blijft ongemoeid, dus dit zet nooit betaald verkeer aan.

async function request(app: Express, method: string, path: string, body?: any) {
  const server = app.listen(0);
  const addr = server.address() as any;
  const url = `http://127.0.0.1:${addr.port}${path}`;
  const res = await fetch(url, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.text();
  server.close();
  let json: any = null;
  try { json = JSON.parse(data); } catch {}
  return { status: res.status, body: json, headers: res.headers, raw: data };
}

function geminiOk(text: string) {
  return {
    ok: true,
    status: 200,
    json: () => Promise.resolve({
      candidates: [{ content: { parts: [{ text }] }, finishReason: 'STOP' }],
      usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 3, totalTokenCount: 13 },
    }),
  } as any;
}

// De letterlijke Cerebras-afwijzing van 20-8.
function cerebras402() {
  return {
    ok: false,
    status: 402,
    statusText: 'Payment Required',
    json: () => Promise.resolve({
      error: { message: 'Cerebras API error 402: Payment Required' },
    }),
  } as any;
}

describe('Proxy 402 Payment Required (lege gratis-quota bij één provider)', () => {
  let app: Express;

  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    app = createApp();
  });

  beforeEach(async () => {
    const db = getDb();
    db.prepare('DELETE FROM api_keys').run();
    db.prepare('DELETE FROM requests').run();
    for (const platform of ['cerebras', 'google']) {
      const res = await request(app, 'POST', '/api/keys', {
        platform, key: `${platform}_402_test`, label: `${platform}-402`,
      });
      expect(res.status).toBe(201);
    }
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('schuift door naar een andere gratis route i.p.v. de hele aanvraag te 502-en', async () => {
    const origFetch = global.fetch;
    vi.spyOn(global, 'fetch').mockImplementation(async (url, init) => {
      const u = typeof url === 'string' ? url : url.toString();
      if (u.includes('cerebras')) return cerebras402();
      if (u.includes('generativelanguage.googleapis.com')) return geminiOk('doorgeschoven');
      return origFetch(url, init);
    });

    const { status, headers } = await request(app, 'POST', '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'hallo' }],
      max_tokens: 16,
    });

    expect(status).toBe(200);
    expect(headers.get('x-routed-via')).toContain('google');
  });

  it('meldt een 402 op ALLE routes als uitputting, niet als provider-fout', async () => {
    const origFetch = global.fetch;
    vi.spyOn(global, 'fetch').mockImplementation(async (url, init) => {
      const u = typeof url === 'string' ? url : url.toString();
      if (u.includes('cerebras') || u.includes('googleapis.com')) return cerebras402();
      return origFetch(url, init);
    });

    const { status } = await request(app, 'POST', '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'hallo' }],
      max_tokens: 16,
    });

    // 429 = "alles op, probeer later" — dat is de waarheid en het is voor een
    // aanroeper iets heel anders dan 502 "die ene provider is stuk".
    expect(status).toBe(429);
  });
});
