# Login with Mezon on Cloudflare Pages

This course site is hosted on Cloudflare Pages (project `deep-learning-self-learning`, <https://deep-learning-self-learning.pages.dev/>) with
"Login with Mezon" and a page gate. GitHub Pages is no longer used.
Mezon guide: <https://mezon.ai/docs/developer/oauth2/authorization-code-flow/>
(claims: <https://mezon.ai/docs/developer/oauth2/claims-and-id-tokens/>).

## Deploys

- Every push to `main` runs `.github/workflows/cloudflare-pages.yml`: Jekyll build with
  `_config.yml,_config.cloudflare.yml`, a check that no private/student folder (e.g. `2026/`) is in `_site`,
  the login unit tests, then `wrangler pages deploy _site --project-name=deep-learning-self-learning --branch=main`.
- Repo secrets: `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` (Cloudflare API token with "Cloudflare Pages: Edit").
  Without the token the workflow builds and checks but does not deploy.
- Manual deploy (from a clean checkout, never from a folder holding untracked student files):
  `bundle exec jekyll build --config _config.yml,_config.cloudflare.yml && npx wrangler pages deploy _site --project-name deep-learning-self-learning --branch main`
  Run it from the repo root so `functions/` is uploaded with the site.
- Pages secrets (set once, value via stdin): `MEZON_CLIENT_ID`, `MEZON_CLIENT_SECRET`, `SESSION_SECRET`
  (`npx wrangler pages secret put <NAME> --project-name deep-learning-self-learning`). Never commit them; `.dev.vars` is git-ignored.
- Mezon developer portal (<https://mezon.ai/developers/applications>, OAuth2 tab): the redirect
  `https://deep-learning-self-learning.pages.dev/auth/callback` must be registered and the `openid` scope enabled.

## Files

| Path | Purpose |
|---|---|
| `functions/auth/login.js` | `GET /auth/login?return=/path` -> Mezon `/oauth2/auth` (scope `openid`, `state`, PKCE `S256`; state and verifier in a 10-minute encrypted HttpOnly cookie). |
| `functions/auth/callback.js` | Checks `state`, `POST /oauth2/token` (form-urlencoded, `client_secret_post`, `code_verifier`), reads `/userinfo`, sets the session cookie. |
| `functions/auth/me.js`, `logout.js` | Who is logged in / log out. |
| `functions/_middleware.js` + `functions/_lib/config.js` | Page gate. Config: public vs login paths. |
| `_includes/mezon-login.html`, `public/js/mezon-login.js`, `public/css/mezon-login.css` | Header button / user badge. |
| `login.html` | Public `/login/` page. |
| `_config.cloudflare.yml` | `baseurl: ""`, the pages.dev `url`, `mezon_login.enabled: true`. |
| `_routes.json` | Paths that skip Functions (`/public/*`, `/img/*`). Keep consistent with `publicPaths`. |
| `tests/mezon-auth/auth.test.mjs` | `node --test tests/mezon-auth/auth.test.mjs` |

Session: HMAC-signed cookie `mz_session` (HttpOnly, Secure, SameSite=Lax, 7 days; `SESSION_TTL_SECONDS` to change)
with only `user_id`, username, display name and avatar. Email is never stored. Users are keyed on `user_id`, not `mezon_id`.

## Gate rules (`functions/_lib/config.js`)

- Default: every page needs a Mezon login except the home page (and its pagination), `/login/`, `/auth/*`,
  `/public/`, `/img/`, `robots.txt`, sitemaps and common asset files (css, js, images, video).
- `defaultAccess: 'public'` + `loginPaths: [...]` protects only listed prefixes; the longest matching rule wins.
- `gateEnabled: false` keeps login but protects nothing. If the three secrets are missing the gate is off.
- Anonymous page requests -> `302 /login/?return=<path>`; others -> 401. Protected pages are `Cache-Control: private, no-store`.

## Local test

```bash
cp .dev.vars.example .dev.vars   # fill in; git-ignored
bundle exec jekyll build --config _config.yml,_config.cloudflare.yml
npx wrangler pages dev _site --port 8788
node --test tests/mezon-auth/auth.test.mjs
```

## Reuse in another course

Copy `functions/`, `tests/mezon-auth/`, `_routes.json`, `login.html`, `_includes/mezon-login.html`, `public/js/mezon-login.js`,
`public/css/mezon-login.css`, `.dev.vars.example`, `_config.cloudflare.yml`, `.github/workflows/cloudflare-pages.yml`;
add the include to the header, the CSS/JS tags (wrapped in `{% if site.mezon_login.enabled %}`), the `mezon_login:` block and
`exclude: [functions, tests, MEZON_LOGIN.md]` / `include: [_routes.json]` in `_config.yml`; create the Pages project, set the
three secrets, and register `https://<project>.pages.dev/auth/callback` in the Mezon OAuth2 tab.

## Limits

- Sessions are stateless: logout clears the cookie; a copied cookie stays valid until it expires.
- Functions run for every path not excluded in `_routes.json`; static-only traffic is free, Functions requests count toward the Cloudflare quota.
