// GET /auth/login?next=/some/page  ->  302 to Mezon (Authorization Code + PKCE S256 + state)
// "next" (alias "return") is the page to come back to. It is checked by safeReturnPath (same-site path only),
// kept in the encrypted transaction cookie and used by /auth/callback. A visitor who already has a valid
// session skips Mezon and goes straight back to that page (or "/").
import config from '../_lib/config.js';
import { MEZON_AUTH_URL, TX_COOKIE, TX_TTL_SECONDS, b64url, cookie, isConfigured, notConfigured, randomToken, readSession, redirect, redirectUri, returnParam, seal, sha256 } from '../_lib/mezon.js';

export async function onRequestGet({ request, env }) {
  if (!isConfigured(env)) return notConfigured();
  const url = new URL(request.url);
  const ret = returnParam(url);

  const session = await readSession(request, env);
  if (session) {
    const left = Math.max(60, session.exp - Math.floor(Date.now() / 1000));
    return redirect(ret, [
      cookie(request, config.authCookie, '1', { maxAge: left, httpOnly: false }),
      cookie(request, config.nameCookie, encodeURIComponent(String(session.name || session.username || '').slice(0, 80)), { maxAge: left, httpOnly: false }),
    ]);
  }

  const state = randomToken(32); // docs: at least 32 bytes
  const verifier = randomToken(48);
  const challenge = b64url(await sha256(verifier)); // BASE64URL(SHA256(verifier))
  const tx = await seal({ state, verifier, ret, exp: Math.floor(Date.now() / 1000) + TX_TTL_SECONDS }, env.SESSION_SECRET);

  const auth = new URL(MEZON_AUTH_URL);
  auth.search = new URLSearchParams({
    client_id: env.MEZON_CLIENT_ID,
    redirect_uri: redirectUri(request, env),
    response_type: 'code',
    scope: 'openid',
    state,
    code_challenge: challenge,
    code_challenge_method: 'S256',
  }).toString();

  return redirect(auth.toString(), [cookie(request, TX_COOKIE, tx, { path: '/auth', maxAge: TX_TTL_SECONDS })]);
}
