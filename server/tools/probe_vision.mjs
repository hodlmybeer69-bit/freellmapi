/**
 * Meet welke modellen ECHT een afbeelding lezen. Niet: welke zeggen dat ze het
 * kunnen. De catalogus-vlag `supports_vision` (db/index.ts) hoort met dit
 * gereedschap gezet te worden — een verkeerde 1 stuurt beelden naar een model
 * dat ze niet ziet en tóch antwoordt.
 *
 *   node server/tools/probe_vision.mjs <foto.jpg> [model ...]
 */
import { readFileSync } from 'node:fs';

const [imgPath, ...models] = process.argv.slice(2);
if (!imgPath) {
  console.error('gebruik: node probe_vision.mjs <foto.jpg> [model ...]');
  process.exit(1);
}
const b64 = readFileSync(imgPath).toString('base64');
const BASE = process.env.FREELLM_BASE ?? 'http://127.0.0.1:3001';

const candidates = models.length > 0 ? models : await (async () => {
  const r = await fetch(`${BASE}/v1/models`);
  const d = await r.json();
  return d.data.map(m => m.id);
})();

// Een vraag met een controleerbaar antwoord: een model dat het beeld NIET ziet
// kan hier niet omheen bluffen zonder te gokken.
const PROMPT = 'Answer with ONE word only: how many human faces are visible in this image? Reply with a number.';

for (const model of candidates) {
  const t = Date.now();
  try {
    const res = await fetch(`${BASE}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model, max_tokens: 30, temperature: 0,
        messages: [{ role: 'user', content: [
          { type: 'text', text: PROMPT },
          { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${b64}` } },
        ] }],
      }),
    });
    const body = await res.json();
    const ms = Date.now() - t;
    if (!res.ok) {
      console.log(`  --  ${model.padEnd(38)} ${String(ms).padStart(6)}ms  ${res.status} ${body?.error?.code ?? (body?.error?.message ?? '').slice(0, 60)}`);
      continue;
    }
    const txt = (body.choices?.[0]?.message?.content ?? '').trim().replace(/\s+/g, ' ');
    console.log(`  OK  ${model.padEnd(38)} ${String(ms).padStart(6)}ms  ${JSON.stringify(txt.slice(0, 60))}`);
  } catch (e) {
    console.log(`  ERR ${model.padEnd(38)} ${String(Date.now() - t).padStart(6)}ms  ${e.message.slice(0, 60)}`);
  }
}
