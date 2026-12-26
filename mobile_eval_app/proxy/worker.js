/**
 * EduTerm AI — Free Non-Commercial Cloudflare Worker Proxy
 *
 * Keeps EVREN_API_KEY secret on Cloudflare's edge (never baked into the Play Store AAB),
 * enforces per-IP daily rate limits (default: 15 requests/day), and forwards
 * OpenAI-compatible /v1/chat/completions requests to EVREN.
 *
 * Secrets (set via `wrangler secret put EVREN_API_KEY`):
 *   - EVREN_API_KEY
 * Optional KV namespace binding for durable rate limiting:
 *   - QUOTA_KV
 */

const EVREN_UPSTREAM = 'https://evren-llmapi.ssyz.org.tr/v1/chat/completions';
const DAILY_LIMIT = 15;
const ALLOWED_MODELS = new Set([
  'qwen3.8-flash-next',
  'deepseek-v4.1-flash',
  'glm-5.3',
  'gemma-4-31b',
  'auto',
]);

// Lightweight per-isolate fallback map if KV is not bound yet
const memQuota = new Map();

function todayUtc() {
  return new Date().toISOString().slice(0, 10);
}

async function checkAndIncrementQuota(env, ip) {
  const key = `q:${todayUtc()}:${ip}`;
  if (env.QUOTA_KV) {
    const cur = parseInt((await env.QUOTA_KV.get(key)) || '0', 10);
    if (cur >= DAILY_LIMIT) return { ok: false, remaining: 0 };
    await env.QUOTA_KV.put(key, String(cur + 1), { expirationTtl: 90000 });
    return { ok: true, remaining: DAILY_LIMIT - cur - 1 };
  }
  const cur = memQuota.get(key) || 0;
  if (cur >= DAILY_LIMIT) return { ok: false, remaining: 0 };
  memQuota.set(key, cur + 1);
  return { ok: true, remaining: DAILY_LIMIT - cur - 1 };
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === 'GET' && url.pathname === '/health') {
      return Response.json({ ok: true, service: 'eduterm-proxy', daily_limit: DAILY_LIMIT });
    }
    if (request.method !== 'POST' || !url.pathname.endsWith('/chat/completions')) {
      return Response.json({ error: 'Not found' }, { status: 404 });
    }
    if (!env.EVREN_API_KEY) {
      return Response.json({ error: 'Server key not configured' }, { status: 503 });
    }

    const ip = request.headers.get('CF-Connecting-IP') || 'unknown';
    const quota = await checkAndIncrementQuota(env, ip);
    if (!quota.ok) {
      return Response.json(
        { error: 'QUOTA_EXCEEDED', message: 'Daily free limit reached. Enter your own API key in the app.' },
        { status: 429 }
      );
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return Response.json({ error: 'Invalid JSON body' }, { status: 400 });
    }

    // Enforce safe model allowlist and token cap to prevent abuse
    const model = ALLOWED_MODELS.has(body.model) ? body.model : 'qwen3.8-flash-next';
    const maxTokens = Math.min(Number(body.max_tokens) || 1200, 1800);
    const forwarded = {
      model,
      messages: Array.isArray(body.messages) ? body.messages.slice(-12) : [],
      temperature: typeof body.temperature === 'number' ? body.temperature : 0.2,
      max_tokens: maxTokens,
    };
    if (body.reasoning_effort && !model.includes('gemma')) {
      forwarded.reasoning_effort = body.reasoning_effort;
    }

    const upstream = await fetch(EVREN_UPSTREAM, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${env.EVREN_API_KEY}`,
      },
      body: JSON.stringify(forwarded),
    });

    const text = await upstream.text();
    return new Response(text, {
      status: upstream.status,
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'X-EduTerm-Remaining': String(quota.remaining),
      },
    });
  },
};
