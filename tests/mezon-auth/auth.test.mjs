// Run: node --test tests/mezon-auth/auth.test.mjs   (Node >= 20, no network, no dependencies)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { onRequestGet as login } from '../../functions/auth/login.js';
import { onRequestGet as callback } from '../../functions/auth/callback.js';
import { onRequestGet as me } from '../../functions/auth/me.js';
import { onRequestPost as logout } from '../../functions/auth/logout.js';
import { onRequest as gate } from '../../functions/_middleware.js';
import { classify, safeReturnPath } from '../../functions/_lib/mezon.js';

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

test('logout clears the cookie', async () => {
  const res = await logout({ request: req('/auth/logout', { method: 'POST' }) });
  assert.match(res.headers.get('Set-Cookie'), /^mz_session=; .*Max-Age=0/);
});

test('plain http (wrangler pages dev) drops Secure', async () => {
  const res = await login({ request: new Request('http://localhost:8788/auth/login'), env });
  assert.ok(!/Secure/.test(res.headers.get('Set-Cookie')));
});

test('classify: defaults keep home, assets, login public; lessons need login', () => {
  for (const p of ['/', '/index.html', '/page2/', '/page76/', '/public/css/x.css', '/img/a.png', '/login/', '/login', '/auth/login', '/robots.txt', '/contents/en/chapter01/diagram.svg', '/404.html']) {
    assert.equal(classify(p), 'public', p);
  }
  for (const p of ['/contents/en/chapter01/lesson/', '/contents/vi/chapter02/x', '/contents/vi/chapter02/x.html', '/page2x/', '//contents/en/', '/%63ontents/en/', '/home/']) {
    assert.equal(classify(p), 'login', p);
  }
});

test('classify: defaultAccess=public with loginPaths, longest rule wins', () => {
  const cfg = { loginPage: '/login/', defaultAccess: 'public', publicPaths: ['/contents/en/free/'], loginPaths: ['/contents/'], publicExtensions: [] };
  assert.equal(classify('/about/', cfg), 'public');
  assert.equal(classify('/contents/vi/a/', cfg), 'login');
  assert.equal(classify('/contents/en/free/intro/', cfg), 'public');
});

test('gate middleware', async () => {
  const next = async () => new Response('page', { status: 200 });
  const run = (path, init, e = env) => gate({ request: req(path, init), env: e, next, data: {} });
  // unconfigured -> served as-is
  assert.equal((await run('/contents/en/x/', {}, {})).status, 200);
  // anonymous page request -> login page with return
  const r1 = await run('/contents/en/x/?a=1', { headers: { Accept: 'text/html' } });
  assert.equal(r1.status, 302);
  assert.equal(r1.headers.get('Location'), '/login/?return=' + encodeURIComponent('/contents/en/x/?a=1'));
  // anonymous non-page request -> 401
  assert.equal((await run('/contents/en/x/data', { headers: { Accept: 'application/json' } })).status, 401);
  // public path passes
  assert.equal((await run('/')).status, 200);
  // logged in passes, and is not cached
  const { session } = await fullLogin();
  const r2 = await run('/contents/en/x/', { headers: { Cookie: session, Accept: 'text/html' } });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get('Cache-Control'), 'private, no-store');
});

test('legacy GitHub Pages paths redirect and links are fixed', async () => {
  const { fixLegacyUrl } = await import('../../functions/_middleware.js');
  const site = (await import('../../functions/_lib/site.js')).default;
  if (!site.legacyBase) return;
  const lb = site.legacyBase;
  assert.equal(fixLegacyUrl(site.legacyOrigin + lb + '/contents/a/?x=1#h'), '/contents/a/?x=1#h');
  assert.equal(fixLegacyUrl(lb + '/img/a.png'), '/img/a.png');
  assert.equal(fixLegacyUrl(site.legacyOrigin + lb), '/');
  assert.equal(fixLegacyUrl('https://example.com/x'), 'https://example.com/x');
  assert.equal(fixLegacyUrl(lb + 'x/y'), lb + 'x/y');
  const r = await gate({ request: new Request(O + lb + '/contents/en/?q=1'), env, next: async () => new Response('x'), data: {} });
  assert.equal(r.status, 301);
  assert.equal(r.headers.get('Location'), '/contents/en/?q=1');
});
