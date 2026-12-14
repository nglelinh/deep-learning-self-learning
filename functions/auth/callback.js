// GET /auth/callback?code&state  ->  verifies state, exchanges the code, reads /userinfo,
// sets the signed session cookie (HttpOnly) plus the readable flag + display-name cookies used by the
// page gate script, and returns the visitor to the page they came from.
import config from '../_lib/config.js';
import { recordLogin } from '../_lib/logins.js';
import { MEZON_TOKEN_URL, MEZON_USERINFO_URL, TX_COOKIE, cookie, getCookie, isConfigured, notConfigured, redirect, redirectUri, safeReturnPath, sessionTtl, signToken, unseal } from '../_lib/mezon.js';

export async function onRequestGet(context) {
  const { request, env } = context;
  if (!isConfigured(env)) return notConfigured();
  const url = new URL(request.url);
  const clearTx = cookie(request, TX_COOKIE, '', { path: '/auth', maxAge: 0 });

  const tx = await unseal(getCookie(request, TX_COOKIE), env.SESSION_SECRET);
  if (!tx) {
    return new Response('Login session expired or invalid. Go back to the site and try again.', { status: 400, headers: { 'Set-Cookie': clearTx, 'Cache-Control': 'no-store' } });
  }
  const fail = (code) => redirect(`${config.loginPage}?error=${code}&return=${encodeURIComponent(safeReturnPath(tx.ret))}`, [clearTx]);

  const state = url.searchParams.get('state');
  if (!state || state !== tx.state) return fail('state_mismatch');
  if (url.searchParams.get('error')) return fail('access_denied');
  const code = url.searchParams.get('code');
  if (!code) return fail('missing_code');

  // Token endpoint: application/x-www-form-urlencoded, client_secret_post (JSON bodies are rejected).
  const tokenRes = await fetch(MEZON_TOKEN_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      grant_type: 'authorization_code',
      code,
      redirect_uri: redirectUri(request, env),
      client_id: env.MEZON_CLIENT_ID,
      client_secret: env.MEZON_CLIENT_SECRET,
      code_verifier: tx.verifier,
    }),
  });
  if (!tokenRes.ok) return fail('token_exchange_failed');
  const tokens = await tokenRes.json();
  if (!tokens.access_token) return fail('token_exchange_failed');

  const infoRes = await fetch(MEZON_USERINFO_URL, { headers: { Authorization: 'Bearer ' + tokens.access_token } });
  if (!infoRes.ok) return fail('userinfo_failed');
  const info = await infoRes.json();
  // Docs: key users on user_id (never mezon_id). Email is deliberately NOT stored.
  if (!info.user_id) return fail('userinfo_failed');

  // Remember who logged in (best effort, never blocks login).
  const rec = recordLogin(env, request, info);
  if (typeof context.waitUntil === 'function') context.waitUntil(rec); else await rec;

  const now = Math.floor(Date.now() / 1000);
  const ttl = sessionTtl(env);
  const name = String(info.display_name || info.username || '');
  const session = await signToken(
    { sub: String(info.user_id), username: info.username || '', name, avatar: info.avatar || '', iat: now, exp: now + ttl },
    env.SESSION_SECRET
  );
  return redirect(safeReturnPath(tx.ret), [
    cookie(request, config.sessionCookie, session, { maxAge: ttl }),
    cookie(request, config.authCookie, '1', { maxAge: ttl, httpOnly: false }),
    cookie(request, config.nameCookie, encodeURIComponent(name.slice(0, 80)), { maxAge: ttl, httpOnly: false }),
    clearTx,
  ]);
}
