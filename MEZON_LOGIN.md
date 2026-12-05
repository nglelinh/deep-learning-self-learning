# Login with Mezon on Cloudflare Pages

This course site is hosted on Cloudflare Pages (project `deep-learning-self-learning`, <https://deep-learning-self-learning.pages.dev/>) with
"Login with Mezon" (Pages Functions only under `/auth/*`) and a client-side page gate. GitHub Pages is no longer used.
Old GitHub Pages URLs are sent to the same page here by static rules in `_redirects`.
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
| `functions/auth/callback.js` | Checks `state`, `POST /oauth2/token` (form-urlencoded, `client_secret_post`, `code_verifier`), reads `/userinfo`, sets the session cookie plus the readable `mz_auth=1` and `mz_name` cookies. |
| `functions/auth/me.js`, `logout.js` | Who is logged in / log out (clears all three cookies). |
| `functions/_lib/config.js`, `mezon.js` | Cookie names, login page; shared crypto/cookie helpers. |
| `_includes/mezon-gate.html` (top of `_includes/head.html`) | Client-side page gate: no `mz_auth=1` cookie -> page hidden, `location.replace('/login/?return=<path>')`. |
| `_config.yml` -> `mezon_login.public_paths` | The one list of pages readable without login (`page.url`, trailing `*` = prefix). |
| `_includes/mezon-login.html`, `public/js/mezon-login.js`, `public/css/mezon-login.css` | Header button / user badge. |
| `login.html` | Public `/login/` page. |
| `_config.cloudflare.yml` | `baseurl: ""`, the pages.dev `url`, `mezon_login.enabled: true`. |
| `_routes.json` | `include: ["/auth/*"]`: only the login endpoints run a Pages Function; every page/asset is plain CDN. |
| `_redirects` | Static 301s from an old GitHub Pages prefix (`/<old-repo>/* /:splat 301`); served by the CDN, no function. |
| `tests/mezon-auth/auth.test.mjs` | `node --test tests/mezon-auth/auth.test.mjs` |

Session: HMAC-signed cookie `mz_session` (HttpOnly, Secure, SameSite=Lax, 7 days; `SESSION_TTL_SECONDS` to change)
with only `user_id`, username, display name and avatar. Email is never stored. Users are keyed on `user_id`, not `mezon_id`.

## Page gate (client-side)

Pages are not checked on the server, so viewing a page costs no Pages Function request.
- Every page rendered with the default layout carries a tiny inline script at the top of `<head>`
  (`_includes/mezon-gate.html`). Without the readable cookie `mz_auth=1` it hides the body and replaces the location
  with `/login/?return=<path+query>`. With it, the page shows immediately.
- Public pages are decided at build time: `mezon_login.public_paths` in `_config.yml` (default: home, its pagination,
  `/404.html`), the login page, and any page with `mezon_public: true` in its front matter. Files without the layout
  (images, css, js, videos, standalone interactive HTML) are never gated.
- The header shows the name from `mz_name` at once and calls `/auth/me` once per browser session (cached in
  `sessionStorage`) for the avatar and to confirm the session; if the session is gone the flag cookies are cleared and
  a protected page goes to the login page.
- `/login/` calls `/auth/me` once: an older session without `mz_auth` gets the flag back; if the Mezon secrets are not
  set (`configured: false`) it sets `mz_open=1` for a day and the site stays open, as before.
- This is a convenience gate, not secrecy: anyone with a direct link (or with JS off, or who sets the cookie by hand)
  can read a page. Lesson sources are also in the GitHub repo.

## Local test

```bash
cp .dev.vars.example .dev.vars   # fill in; git-ignored
bundle exec jekyll build --config _config.yml,_config.cloudflare.yml
npx wrangler pages dev _site --port 8788
node --test tests/mezon-auth/auth.test.mjs
```

## Reuse in another course

Copy `functions/`, `tests/mezon-auth/`, `_routes.json`, `_redirects`, `login.html`, `_includes/mezon-login.html`, `_includes/mezon-gate.html`, `public/js/mezon-login.js`,
`public/css/mezon-login.css`, `.dev.vars.example`, `_config.cloudflare.yml`, `.github/workflows/cloudflare-pages.yml`;
add the include to the header, the CSS/JS tags (wrapped in `{% if site.mezon_login.enabled %}`), the `mezon_login:` block and
`exclude: [functions, tests, MEZON_LOGIN.md]` / `include: [_routes.json, _redirects]` and `mezon_login.public_paths` in `_config.yml`,
`{% include mezon-gate.html %}` at the top of `_includes/head.html`; create the Pages project, set the
three secrets, and register `https://<project>.pages.dev/auth/callback` in the Mezon OAuth2 tab.

## Limits

- Sessions are stateless: logout clears the cookie; a copied cookie stays valid until it expires.
- Only `/auth/*` runs a function (login, callback, logout, and one `/auth/me` per browser session); page views are
  static CDN traffic and do not count toward the Functions quota.
- Old links to `https://nglelinh.github.io/<old-repo>/...` in lesson sources should be made root-relative at build time
  (`{{ site.baseurl }}/...` or `/...`); there is no runtime link rewriting.
