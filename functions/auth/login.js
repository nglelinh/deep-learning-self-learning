// GET /auth/login?return=/some/page  ->  302 to Mezon (Authorization Code + PKCE S256 + state)
import { MEZON_AUTH_URL, TX_COOKIE, TX_TTL_SECONDS, b64url, cookie, isConfigured, notConfigured, randomToken, redirect, redirectUri, safeReturnPath, seal, sha256 } from '../_lib/mezon.js';

export async function onRequestGet({ request, env }) {
  if (!isConfigured(env)) return notConfigured();
  const url = new URL(request.url);

  const state = randomToken(32); // docs: at least 32 bytes
  const verifier = randomToken(48);
  const challenge = b64url(await sha256(verifier)); // BASE64URL(SHA256(verifier))
  const ret = safeReturnPath(url.searchParams.get('return'));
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
