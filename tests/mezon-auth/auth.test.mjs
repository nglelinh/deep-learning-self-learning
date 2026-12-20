// Run: node --test tests/mezon-auth/auth.test.mjs   (Node >= 20, no network, no dependencies)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { onRequestGet as login } from '../../functions/auth/login.js';
import { onRequestGet as callback } from '../../functions/auth/callback.js';
import { onRequestGet as me } from '../../functions/auth/me.js';
import { onRequestPost as logout } from '../../functions/auth/logout.js';
import { safeReturnPath } from '../../functions/_lib/mezon.js';
import { onRequest as videoGate } from '../../functions/public/videos/[[path]].js';
import { existsSync, readFileSync } from 'node:fs';

const ROOT = new URL('../../', import.meta.url);

const env = { MEZON_CLIENT_ID: 'cid', MEZON_CLIENT_SECRET: 'csecret', SESSION_SECRET: 'test-session-secret-test-session-secret' };
const O = 'https://demo.pages.dev';
const req = (path, init) => new Request(O + path, init);

async function startLogin(ret = '/contents/en/chapter01/') {
  const res = await login({ request: req('/auth/login?return=' + encodeURIComponent(ret)), env });
  return { res, auth: new URL(res.headers.get('Location')), tx: res.headers.get('Set-Cookie').split(';')[0] };
}

function mockMezon(calls) {
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith('/oauth2/token')) return new Response(JSON.stringify({ access_token: 'AT' }), { status: 200 });
    if (String(url).endsWith('/userinfo')) {
      return new Response(JSON.stringify({ user_id: '1234567890123456789', username: 'mai', display_name: 'Mai', avatar: 'https://a/x.png', email: 'secret@example.com' }), { status: 200 });
    }
    return new Response('?', { status: 404 });
  };
}

async function fullLogin() {
  const { auth, tx } = await startLogin();
  const calls = [];
  mockMezon(calls);
  const res = await callback({ request: req(`/auth/callback?code=CODE&state=${auth.searchParams.get('state')}`, { headers: { Cookie: tx } }), env });
  const setCookies = res.headers.getSetCookie();
  const session = setCookies.find((c) => c.startsWith('mz_session=')).split(';')[0];
  return { res, auth, calls, session, setCookies };
}

test('login: PKCE S256 + state + exact redirect_uri, tx cookie HttpOnly/Secure/Lax', async () => {
  const { res, auth } = await startLogin();
  assert.equal(res.status, 302);
  assert.equal(auth.origin + auth.pathname, 'https://oauth2.mezon.ai/oauth2/auth');
  const p = auth.searchParams;
  assert.equal(p.get('client_id'), 'cid');
  assert.equal(p.get('redirect_uri'), O + '/auth/callback');
  assert.equal(p.get('response_type'), 'code');
  assert.equal(p.get('scope'), 'openid');
  assert.equal(p.get('code_challenge_method'), 'S256');
  assert.ok(p.get('state').length >= 43 && p.get('code_challenge'));
  assert.match(res.headers.get('Set-Cookie'), /HttpOnly; SameSite=Lax; Secure/);
});

test('return path: only same-site paths survive', () => {
  assert.equal(safeReturnPath('/a/b?x=1'), '/a/b?x=1');
  for (const bad of ['https://evil.example/', '//evil.example', '/\\evil', 'javascript:1', '', null, '/auth/me']) assert.equal(safeReturnPath(bad), '/', String(bad));
});

test('callback: exchanges code with client_secret_post + verifier, sets session cookie, redirects back', async () => {
  const { res, auth, calls, session } = await fullLogin();
  assert.equal(res.status, 302);
  assert.equal(res.headers.get('Location'), '/contents/en/chapter01/');
  const tokenCall = calls.find((c) => c.url.endsWith('/oauth2/token'));
  assert.equal(tokenCall.init.headers['Content-Type'], 'application/x-www-form-urlencoded');
  const form = new URLSearchParams(tokenCall.init.body);
  assert.equal(form.get('grant_type'), 'authorization_code');
  assert.equal(form.get('client_secret'), 'csecret');
  assert.equal(form.get('redirect_uri'), O + '/auth/callback');
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(form.get('code_verifier')));
  const chal = btoa(String.fromCharCode(...new Uint8Array(digest))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  assert.equal(chal, auth.searchParams.get('code_challenge'));
  assert.equal(calls.find((c) => c.url.endsWith('/userinfo')).init.headers.Authorization, 'Bearer AT');
  const payload = Buffer.from(session.split('=')[1].split('.')[0], 'base64url').toString();
  assert.ok(!payload.includes('secret@example.com'), 'email must not be stored');
});

test('session cookie flags and /auth/me', async () => {
  const { setCookies, session } = await fullLogin();
  assert.match(setCookies.find((c) => c.startsWith('mz_session=')), /Path=\/; Max-Age=604800; HttpOnly; SameSite=Lax; Secure/);
  const ok = await (await me({ request: req('/auth/me', { headers: { Cookie: session } }), env })).json();
  assert.equal(ok.user.id, '1234567890123456789');
  assert.equal(ok.user.name, 'Mai');
  assert.equal(ok.user.email, undefined);
  const anon = await (await me({ request: req('/auth/me'), env })).json();
  assert.equal(anon.user, null);
  const tampered = session.slice(0, -2) + (session.endsWith('AA') ? 'BB' : 'AA');
  assert.equal((await (await me({ request: req('/auth/me', { headers: { Cookie: tampered } }), env })).json()).user, null);
});

test('callback: wrong state or missing tx cookie is refused', async () => {
  const { tx } = await startLogin();
  mockMezon([]);
  const bad = await callback({ request: req('/auth/callback?code=C&state=nope', { headers: { Cookie: tx } }), env });
  assert.equal(bad.status, 302);
  assert.match(bad.headers.get('Location'), /error=state_mismatch/);
  const none = await callback({ request: req('/auth/callback?code=C&state=x'), env });
  assert.equal(none.status, 400);
});

test('callback also sets the readable flag and name cookies (not HttpOnly)', async () => {
  const { setCookies } = await fullLogin();
  const flag = setCookies.find((c) => c.startsWith('mz_auth='));
  const name = setCookies.find((c) => c.startsWith('mz_name='));
  assert.match(flag, /^mz_auth=1; Path=\/; Max-Age=604800; SameSite=Lax; Secure$/);
  assert.match(name, /^mz_name=Mai; Path=\/; Max-Age=604800; SameSite=Lax; Secure$/);
  assert.ok(!/HttpOnly/.test(flag) && !/HttpOnly/.test(name));
});

test('logout clears the session, flag and name cookies', async () => {
  const res = await logout({ request: req('/auth/logout', { method: 'POST' }) });
  const c = res.headers.getSetCookie();
  for (const n of ['mz_session', 'mz_auth', 'mz_name']) assert.ok(c.some((x) => x.startsWith(n + '=; ') && /Max-Age=0/.test(x)), n);
  assert.match(c.find((x) => x.startsWith('mz_session=')), /HttpOnly/);
});

test('plain http (wrangler pages dev) drops Secure', async () => {
  const res = await login({ request: new Request('http://localhost:8788/auth/login'), env });
  assert.ok(!/Secure/.test(res.headers.get('Set-Cookie')));
});

test('unconfigured site: /auth/me says so (the login page then keeps the site open)', async () => {
  const data = await (await me({ request: req('/auth/me'), env: {} })).json();
  assert.equal(data.configured, false);
  assert.equal(data.user, null);
});

test('_routes.json runs Functions only for /auth/* and /public/videos/*; no page middleware', () => {
  const routes = JSON.parse(readFileSync(new URL('_routes.json', ROOT), 'utf8'));
  assert.deepEqual(routes, { version: 1, include: ['/auth/*', '/public/videos/*'], exclude: [] });
  assert.ok(!routes.include.includes('/*'), 'must not run Functions on HTML pages');
  assert.ok(!existsSync(new URL('functions/_middleware.js', ROOT)), 'functions/_middleware.js would run for every request');
});

test('video gate function: blocks unauthenticated .mp4 with 401 and allows authenticated + non-video assets', async () => {
  let nextCalls = 0;
  const next = async () => { nextCalls += 1; return new Response('VIDEO_OK', { status: 200 }); };

  const anon = await videoGate({ request: req('/public/videos/demo.mp4'), env, next });
  assert.equal(anon.status, 401);
  assert.equal(nextCalls, 0);

  const sub = await videoGate({ request: req('/public/videos/demo.vtt'), env, next });
  assert.equal(sub.status, 200);
  assert.equal(nextCalls, 1);

  const uncfg = await videoGate({ request: req('/public/videos/demo.mp4'), env: {}, next });
  assert.equal(uncfg.status, 200);
  assert.equal(nextCalls, 2);

  const { session } = await fullLogin();
  const authed = await videoGate({ request: req('/public/videos/demo.mp4', { headers: { Cookie: session } }), env, next });
  assert.equal(authed.status, 200);
  assert.equal(nextCalls, 3);
});

test('_redirects: static 301 rules only, and Jekyll publishes it', () => {
  const lines = readFileSync(new URL('_redirects', ROOT), 'utf8').split('\n').map((l) => l.trim()).filter((l) => l && !l.startsWith('#'));
  for (const l of lines) {
    const [from, to, code, extra] = l.split(/\s+/);
    assert.ok(from.startsWith('/') && to.startsWith('/') && code === '301' && extra === undefined, l);
  }
  assert.match(readFileSync(new URL('_config.yml', ROOT), 'utf8'), /^\s*-\s*_redirects\s*$/m);
});

test('page gate include: checks mz_auth/mz_open and sends others to the login page', () => {
  const inc = readFileSync(new URL('_includes/mezon-gate.html', ROOT), 'utf8');
  assert.match(inc, /mz_\(\?:auth\|open\)=1/);
  assert.match(inc, /l\.replace\(/);
  assert.match(inc, /html\.mz-gate body\{display:none/);
  assert.match(readFileSync(new URL('_includes/head.html', ROOT), 'utf8'), /\{% include mezon-gate\.html %\}/);
});

// ---- return-to-page and "never show Login again" ----

test('return path: the login page itself is never a return target (no loop)', () => {
  for (const p of ['/login/', '/login', '/login/?next=/x', '/auth/login']) assert.equal(safeReturnPath(p), '/', p);
  assert.equal(safeReturnPath('/loginfo/page'), '/loginfo/page');
});

test('login: "next" is kept through Mezon and callback sends the visitor back to it', async () => {
  const res = await login({ request: req('/auth/login?next=' + encodeURIComponent('/lessons/a/b?x=1#y')), env });
  assert.equal(res.status, 302);
  assert.match(res.headers.get('Location'), /^https:\/\/oauth2\.mezon\.ai\//);
  const auth = new URL(res.headers.get('Location'));
  const tx = res.headers.get('Set-Cookie').split(';')[0];
  mockMezon([]);
  const cb = await callback({ request: req('/auth/callback?code=CODE&state=' + auth.searchParams.get('state'), { headers: { Cookie: tx } }), env });
  assert.equal(cb.status, 302);
  assert.equal(cb.headers.get('Location'), '/lessons/a/b?x=1');
});

test('login: no next, an unsafe next or the login page falls back to the homepage', async () => {
  for (const q of ['', '?next=https://evil.example/', '?next=//evil.example', '?next=/login/', '?return=javascript:1']) {
    const res = await login({ request: req('/auth/login' + q), env });
    const auth = new URL(res.headers.get('Location'));
    const tx = res.headers.get('Set-Cookie').split(';')[0];
    mockMezon([]);
    const cb = await callback({ request: req('/auth/callback?code=C&state=' + auth.searchParams.get('state'), { headers: { Cookie: tx } }), env });
    assert.equal(cb.headers.get('Location'), '/', q);
  }
});

test('login: the old "return" parameter still works, "next" wins when both are given', async () => {
  const one = await login({ request: req('/auth/login?return=/old/'), env });
  const two = await login({ request: req('/auth/login?return=/old/&next=/new/'), env });
  for (const [res, want] of [[one, '/old/'], [two, '/new/']]) {
    const auth = new URL(res.headers.get('Location'));
    const tx = res.headers.get('Set-Cookie').split(';')[0];
    mockMezon([]);
    const cb = await callback({ request: req('/auth/callback?code=C&state=' + auth.searchParams.get('state'), { headers: { Cookie: tx } }), env });
    assert.equal(cb.headers.get('Location'), want);
  }
});

test('login: a visitor who is already logged in skips Mezon and goes straight back', async () => {
  const { session } = await fullLogin();
  const res = await login({ request: req('/auth/login?next=/lessons/x/', { headers: { Cookie: session } }), env });
  assert.equal(res.status, 302);
  assert.equal(res.headers.get('Location'), '/lessons/x/');
  const c = res.headers.getSetCookie();
  assert.ok(c.some((x) => x.startsWith('mz_auth=1;')));
  assert.ok(!c.some((x) => x.startsWith('mz_tx=')), 'no new login transaction');
  const home = await login({ request: req('/auth/login?next=/login/', { headers: { Cookie: session } }), env });
  assert.equal(home.headers.get('Location'), '/');
});

test('login page + gate: logged-in visitors are redirected before the screen shows', () => {
  const gate = readFileSync(new URL('_includes/mezon-gate.html', ROOT), 'utf8');
  assert.match(gate, /\?next='\+encodeURIComponent\(l\.pathname\+l\.search\)/);
  assert.match(gate, /mz-checking/);
  assert.match(gate, /l\.replace\(n\)/);
  const js = readFileSync(new URL('public/js/mezon-login.js', ROOT), 'utf8');
  assert.match(js, /params\.get\('next'\)/);
  assert.match(js, /\/auth\/login\?next=/);
  assert.match(js, /onLoginPage && loggedIn/);
});
