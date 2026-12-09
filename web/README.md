# Web app

React 19 + TypeScript + Tailwind 4 + Recharts, built with Vite. It reads everything from the FastAPI backend
(`src/promo_api`); no number is typed into the frontend.

```bash
npm ci
npm run dev        # http://localhost:5173, proxies /api to http://127.0.0.1:7860 (run `make api` first)
npm test           # vitest
npm run build      # static site in dist/, deployed to Vercel
```

Set `VITE_API_BASE` to the API's public URL for a production build.
