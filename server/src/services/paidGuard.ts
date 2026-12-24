import { getDb } from '../db/index.js';

/**
 * Paid-tier spend guard.
 *
 * The proxy is free-first: paid models (is_paid=1) are only routed to after
 * EVERY free route is exhausted, and only while today's spend stays under a
 * daily USD cap. This module owns the cap check and the per-day spend ledger,
 * both persisted in the `settings` table so they survive restarts.
 *
 *   settings['paid_daily_cap_usd']      -> the cap (string float), default 1.0
 *   settings['paid_spend_YYYY-MM-DD']   -> cumulative USD spent that day
 */

const DEFAULT_DAILY_CAP_USD = 1.0;

/** Approximate OpenRouter pricing (USD per 1M tokens) for the paid last-resort models. */
const PRICING: Record<string, { inPerM: number; outPerM: number }> = {
  'google/gemini-2.5-flash': { inPerM: 0.30, outPerM: 2.50 },
  // Deliberate paid tier for the swarm's heavy-reasoning workers (opt-in via
  // `allow_paid`). Live OpenRouter pricing as of 2026-06-24.
  'moonshotai/kimi-k2.5': { inPerM: 0.375, outPerM: 2.025 },
};
// Conservative default for any paid model not in the table above.
const FALLBACK_PRICING = { inPerM: 1.0, outPerM: 3.0 };

function todayKey(now = new Date()): string {
  return `paid_spend_${now.toISOString().slice(0, 10)}`;
}

export function getDailyCapUsd(): number {
  const row = getDb().prepare("SELECT value FROM settings WHERE key = 'paid_daily_cap_usd'").get() as
    | { value: string }
    | undefined;
  const parsed = row ? Number(row.value) : NaN;
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : DEFAULT_DAILY_CAP_USD;
}

export function getSpentTodayUsd(): number {
  const row = getDb().prepare('SELECT value FROM settings WHERE key = ?').get(todayKey()) as
    | { value: string }
    | undefined;
  const parsed = row ? Number(row.value) : 0;
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
}

/** Estimate the USD cost of a request given token counts and the model id. */
export function estimateCostUsd(modelId: string, inputTokens: number, outputTokens: number): number {
  const p = PRICING[modelId] ?? FALLBACK_PRICING;
  return (inputTokens / 1_000_000) * p.inPerM + (outputTokens / 1_000_000) * p.outPerM;
}

/**
 * Can we afford a paid call whose estimated cost is `estimatedUsd` without
 * breaching today's cap? A cap of 0 disables the paid tier entirely.
 */
export function canSpendPaid(estimatedUsd: number): boolean {
  const cap = getDailyCapUsd();
  if (cap <= 0) return false;
  return getSpentTodayUsd() + estimatedUsd <= cap;
}

/** Record actual USD spent on a paid call (idempotent per call, additive per day). */
export function recordPaidSpend(usd: number): void {
  if (!(usd > 0)) return;
  const db = getDb();
  const key = todayKey();
  const next = getSpentTodayUsd() + usd;
  db.prepare(
    `INSERT INTO settings (key, value) VALUES (?, ?)
     ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
  ).run(key, next.toFixed(6));
  console.warn(
    `[Paid] spent $${usd.toFixed(4)} on a last-resort paid call — today's total $${next.toFixed(4)} / cap $${getDailyCapUsd().toFixed(2)}`,
  );
}
