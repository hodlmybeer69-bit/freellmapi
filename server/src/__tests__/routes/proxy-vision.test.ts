import { describe, it, expect, beforeAll, beforeEach } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { initDb, getDb } from '../../db/index.js';

async function request(app: Express, method: string, path: string, body?: any) {
  const server = app.listen(0);
  const addr = server.address() as any;
  const res = await fetch(`http://127.0.0.1:${addr.port}${path}`, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const raw = await res.text();
  server.close();
  let json: any = null;
  try { json = JSON.parse(raw); } catch { /* non-JSON */ }
  return { status: res.status, body: json, raw };
}

// Een 1x1 JPEG is genoeg: deze tests gaan over de POORT, niet over het oordeel.
const PIXEL =
  'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsL' +
  'DBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAAB' +
  'AAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AKp//2Q==';

function imageBody(model?: string) {
  return {
    ...(model ? { model } : {}),
    messages: [{
      role: 'user',
      content: [
        { type: 'text', text: 'What is in this photo?' },
        { type: 'image_url', image_url: { url: PIXEL } },
      ],
    }],
  };
}

describe('Proxy: multimodale aanvragen', () => {
  let app: Express;

  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    app = createApp();
  });

  beforeEach(() => {
    const db = getDb();
    db.prepare('DELETE FROM api_keys').run();
    db.prepare('DELETE FROM requests').run();
  });

  it('laat een beeld-bericht door het schema (was: 400 Invalid input)', async () => {
    const res = await request(app, 'POST', '/v1/chat/completions', imageBody());
    // Zonder sleutels is 429/503 het juiste eindpunt. Waar het om gaat: het
    // struikelt NIET meer op schema-validatie.
    expect(res.body?.error?.type).not.toBe('invalid_request_error');
  });

  it('weigert een remote http-URL in plaats van hem op te halen (SSRF)', async () => {
    const res = await request(app, 'POST', '/v1/chat/completions', {
      messages: [{
        role: 'user',
        content: [{ type: 'image_url', image_url: { url: 'http://169.254.169.254/latest/meta-data/' } }],
      }],
    });
    expect(res.status).toBe(400);
    expect(res.body?.error?.type).toBe('invalid_request_error');
  });

  it('weigert een expliciet gevraagd model dat geen beeld kan lezen', async () => {
    const db = getDb();
    const textOnly = db
      .prepare('SELECT model_id FROM models WHERE supports_vision = 0 AND enabled = 1 LIMIT 1')
      .get() as { model_id: string } | undefined;
    expect(textOnly, 'catalogus heeft een tekst-only model nodig').toBeTruthy();

    const res = await request(app, 'POST', '/v1/chat/completions', imageBody(textOnly!.model_id));
    expect(res.status).toBe(400);
    expect(res.body?.error?.code).toBe('model_lacks_vision');
  });

  it('routeert een beeld NOOIT naar een tekstmodel — ook niet als dat de enige route is', async () => {
    const db = getDb();
    // Deze test is alleen iets waard als er WEL een bruikbare tekstroute is.
    // Anders faalt hij toch al bij gebrek aan sleutels en zou hij ook groen
    // staan zonder de fix — precies het soort test dat niets bewaakt.
    const textOnly = db
      .prepare('SELECT platform, model_id FROM models WHERE supports_vision = 0 AND enabled = 1 AND is_paid = 0 LIMIT 1')
      .get() as { platform: string; model_id: string };
    expect(textOnly).toBeTruthy();
    const added = await request(app, 'POST', '/api/keys', {
      platform: textOnly.platform, key: 'sk_vision_guard_test', label: 'vision-guard',
    });
    expect(added.status).toBe(201);

    // Bewijs dat die route nu ECHT gebruikt zou worden: een tekstvraag komt
    // wél bij een provider aan.
    let calls = 0;
    const origFetch = global.fetch;
    global.fetch = (async (url: any, init: any) => {
      const u = String(url);
      if (u.includes('127.0.0.1')) return origFetch(url, init);
      calls++;
      throw new Error('upstream blocked in test');
    }) as any;

    try {
      await request(app, 'POST', '/v1/chat/completions', {
        messages: [{ role: 'user', content: 'plain text' }],
      });
      expect(calls, 'tekstvraag hoort een provider te bereiken').toBeGreaterThan(0);

      // Nu hetzelfde, maar met een beeld en met alle vision-modellen uit.
      calls = 0;
      db.prepare('UPDATE models SET enabled = 0 WHERE supports_vision = 1').run();
      const res = await request(app, 'POST', '/v1/chat/completions', imageBody());

      // De kern: er is GEEN provider aangeroepen. Zonder de fix zou het beeld
      // naar het tekstmodel zijn gegaan, dat het plaatje nooit ziet en toch
      // een antwoord verzint.
      expect(calls, 'beeld mag geen tekstmodel bereiken').toBe(0);
      expect(res.body?.choices).toBeUndefined();
      expect(String(res.body?.error?.message ?? '')).toMatch(/vision/i);
    } finally {
      global.fetch = origFetch;
      db.prepare('UPDATE models SET enabled = 1 WHERE supports_vision = 1').run();
    }
  });

  it('telt een beeld als blok, niet als karakters', async () => {
    // Regressie: JSON.stringify van de base64 maakte van één foto ~250k tokens,
    // waardoor elke route op zijn TPM-limiet afviel.
    const big = 'data:image/jpeg;base64,' + 'A'.repeat(400_000) + '==';
    const res = await request(app, 'POST', '/v1/chat/completions', {
      messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: big } }] }],
    });
    expect(res.body?.error?.message ?? '').not.toMatch(/context|too large|exhausted their/i);
  });
});
