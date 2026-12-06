# Thai-QGen web app

The browser side of Thai-QGen: a React single-page app that talks to the JSON API under
`/api`. In production the API server serves the built files from `dist/`; in development Vite
serves the app and proxies `/api` to the API server.

## Requirements

- Node.js 20.19 or newer (npm comes with it).
- For end-to-end tests: Microsoft Edge installed. Playwright drives the installed Edge
  (`channel: "msedge"`), so no browser download is needed.

## Commands

Run these in `frontend/`.

| Command | What it does |
|---|---|
| `npm ci` | Installs the exact versions in `package-lock.json`. |
| `npm run dev` | Starts the app on http://localhost:5173 with `/api` proxied to http://127.0.0.1:8000. Start the API first with `uv run qgen serve`. |
| `npm run gen:api` | Generates `src/api/schema.gen.ts` from `../docs/api/openapi.yaml`. The build, tests and type check run it first. |
| `npm run typecheck` | Type-checks the app, the tests and the tool configs. |
| `npm run lint` | ESLint with the TypeScript and React hooks rules. |
| `npm test -- --run` | Unit and component tests (Vitest, Testing Library, MSW). |
| `npm run build` | Type-checks, then builds `dist/`. The entry chunk must stay under 300 kB gzip. |
| `npm run e2e` | Playwright smoke tests in Edge against the dev server (started if not running). Set `E2E_BASE_URL` to test another server, and `E2E_API=1` to include the tests that need the API. |

## Layout

| Folder | Content |
|---|---|
| `src/app` | Providers, router, session and owner guards, error boundary. |
| `src/api` | Typed client (openapi-fetch), problem errors, query keys, shared queries and mutations. |
| `src/theme`, `src/styles` | Design tokens (CSS and TypeScript, kept equal by a test), MUI theme, colour theme switch, fonts, CSS layers. |
| `src/shell` | App shell (sidebar, top bar, drawer, account menu, theme switch), sign-in shell, public shell. |
| `src/components` | Shared components: icons, notices, chips, row cards, tables, toasts, confirm dialog, copy field. |
| `src/glyph` | The glyph field behind every page (WebGL with a Canvas 2D fallback) and the Motion switch. |
| `src/lib` | Formatters (tested against cases recorded from the server's Python helpers), `safeNext`, polling and live-update hooks. |
| `src/pages` | Sign-in pages, Account, Admin, Owner only, Not found. |
| `src/features` | Feature pages (library, inspector, sets, practice). Each adds its routes in its own `routes.tsx`. |
| `src/i18n` | Typed English UI text; a later locale must have every key. |
| `src/test` | Test setup, MSW handlers and fixtures typed against the API schema. |
| `e2e` | Playwright tests. |

## Conventions

- CSS layers, lowest first: `theme, base, mui, components, utilities`. MUI styles sit in the
  `mui` layer, so the shared component classes and Tailwind utilities override them. Colours
  are CSS variables from `src/styles/tokens.css`; components never use `dark:` variants.
- API calls go through `api` in `src/api/client.ts`. A 401 sends the browser to
  `/login?next=...`; any other refusal is thrown as `ApiError` with the server's sentence in
  `detail` and the field at fault in `field`.
- New pages load lazily: add them to the feature's `routes.tsx` with `lazyPage` from
  `src/app/lazyPage.ts`.
- UI text lives in `src/i18n/en/*.ts`; server sentences are shown as the server sends them.
- Debug aids in the browser console: `qgenGlyphField.stats()` reports the glyph renderer and
  frame times; the query `?glyph=2d` forces the Canvas 2D renderer.
