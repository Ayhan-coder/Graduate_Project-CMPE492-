# EduTerm AI — Play Store Key-Safe Proxy (Cloudflare Workers Free Tier)

Before uploading a release `.aab` to Google Play Store, **do not** embed your `EVREN_API_KEY` directly in the app binary. Deploy this free Cloudflare Worker (100,000 requests/day free tier) in 2 minutes:

```bash
cd mobile_eval_app/proxy
npx wrangler login
npx wrangler secret put EVREN_API_KEY   # paste your evren-... key
npx wrangler deploy
```

Then build the signed Play Store `.aab` pointing to your deployed Worker URL:

```bash
cd mobile_eval_app/android
gradle :studio:bundleRelease -PplayProxyUrl=https://eduterm-ai-proxy.<your-subdomain>.workers.dev/v1
```

Result:
- Your `EVREN_API_KEY` **never** leaves Cloudflare's server.
- Every user gets **15 free daily requests** (enforced both on-device and per-IP at the edge).
- When a user enters their own OpenAI / Gemini / Groq / OpenRouter / EVREN key in the app, requests go directly from their device to their chosen provider with unlimited usage.
