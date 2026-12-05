// Settings for "Login with Mezon" (Cloudflare Pages Functions, only under /auth/*; see _routes.json).
// No secrets here. Secrets/ids come from Pages environment variables:
//   MEZON_CLIENT_ID, MEZON_CLIENT_SECRET, SESSION_SECRET
// Optional env vars: MEZON_REDIRECT_URI (force the callback URL), SESSION_TTL_SECONDS (default 7 days).
//
// Pages are NOT checked on the server. The page gate is a small inline script in every page
// (_includes/mezon-gate.html) that sends visitors without the readable `authCookie` to `loginPage`.
// Which pages are public is set in _config.yml -> mezon_login.public_paths.

export default {
  // Where the client-side gate sends visitors who are not logged in; login errors are sent here too.
  loginPage: '/login/',

  // HttpOnly, HMAC-signed session (user id, name, avatar). Only the /auth/* functions read it.
  sessionCookie: 'mz_session',

  // Readable flag "logged in" (value 1, same lifetime as the session). Read by the page gate script.
  authCookie: 'mz_auth',

  // Readable display name (URL-encoded) so the header can show it without calling /auth/me.
  nameCookie: 'mz_name',
};
