// Shared helpers for the Mezon login functions (no dependencies, Web Crypto only).
// Docs: https://mezon.ai/docs/developer/oauth2/authorization-code-flow/

import config from './config.js';

export const MEZON_AUTH_URL = 'https://oauth2.mezon.ai/oauth2/auth';
export const MEZON_TOKEN_URL = 'https://oauth2.mezon.ai/oauth2/token';
export const MEZON_USERINFO_URL = 'https://oauth2.mezon.ai/userinfo';

export const TX_COOKIE = 'mz_tx';
export const TX_TTL_SECONDS = 600;

const enc = new TextEncoder();
const dec = new TextDecoder();

export function b64url(bytes) {
  let s = '';
  for (const b of new Uint8Array(bytes)) s += String.fromCharCode(b);
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function b64urlDecode(str) {
  const pad = '='.repeat((4 - (str.length % 4)) % 4);
  const bin = atob(str.replace(/-/g, '+').replace(/_/g, '/') + pad);
  return Uint8Array.from(bin, (c) => c.charCodeAt(0));
}

export function randomToken(bytes = 32) {
  return b64url(crypto.getRandomValues(new Uint8Array(bytes)));
}

export async function sha256(input) {
  return crypto.subtle.digest('SHA-256', enc.encode(input));
}

// Domain-separated keys derived from SESSION_SECRET.
async function hmacKey(secret) {
  return crypto.subtle.importKey('raw', await sha256('hmac:' + secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign', 'verify']);
}
async function aesKey(secret) {
  return crypto.subtle.importKey('raw', await sha256('aes:' + secret), { name: 'AES-GCM' }, false, ['encrypt', 'decrypt']);
}

const nowSec = () => Math.floor(Date.now() / 1000);

// Signed token (HMAC-SHA256): base64url(payload).base64url(signature). Used for the session cookie.
export async function signToken(payload, secret) {
  const body = b64url(enc.encode(JSON.stringify(payload)));
  const sig = await crypto.subtle.sign('HMAC', await hmacKey(secret), enc.encode(body));
  return body + '.' + b64url(sig);
}

export async function verifyToken(token, secret) {
  if (typeof token !== 'string') return null;
  const parts = token.split('.');
  if (parts.length !== 2 || !parts[0] || !parts[1]) return null;
  try {
    const ok = await crypto.subtle.verify('HMAC', await hmacKey(secret), b64urlDecode(parts[1]), enc.encode(parts[0]));
    if (!ok) return null;
    const payload = JSON.parse(dec.decode(b64urlDecode(parts[0])));
    if (!payload || typeof payload.exp !== 'number' || payload.exp < nowSec()) return null;
    return payload;
  } catch (e) {
    return null;
  }
}

// Encrypted blob (AES-GCM) for the short-lived login transaction cookie (holds the PKCE verifier).
export async function seal(payload, secret) {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ct = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await aesKey(secret), enc.encode(JSON.stringify(payload)));
  return b64url(iv) + '.' + b64url(ct);
}

export async function unseal(value, secret) {
  try {
    const [ivPart, ctPart] = String(value).split('.');
    const pt = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: b64urlDecode(ivPart) }, await aesKey(secret), b64urlDecode(ctPart));
    const payload = JSON.parse(dec.decode(pt));
    if (!payload || payload.exp < nowSec()) return null;
    return payload;
  } catch (e) {
    return null;
  }
}

export function isConfigured(env) {
  return Boolean(env && env.MEZON_CLIENT_ID && env.MEZON_CLIENT_SECRET && env.SESSION_SECRET);
}

export function getCookie(request, name) {
  const header = request.headers.get('Cookie') || '';
  for (const part of header.split(';')) {
    const i = part.indexOf('=');
    if (i > 0 && part.slice(0, i).trim() === name) return part.slice(i + 1).trim();
  }
  return null;
}

// "Secure" is dropped only on plain http (local `wrangler pages dev`).
export function cookie(request, name, value, { path = '/', maxAge } = {}) {
  const secure = new URL(request.url).protocol === 'https:' ? '; Secure' : '';
  const age = maxAge === undefined ? '' : `; Max-Age=${maxAge}`;
  return `${name}=${value}; Path=${path}${age}; HttpOnly; SameSite=Lax${secure}`;
}

export function sessionTtl(env) {
  const n = Number(env.SESSION_TTL_SECONDS);
  return n > 0 ? n : 604800;
}

export function redirectUri(request, env) {
  return env.MEZON_REDIRECT_URI || new URL(request.url).origin + '/auth/callback';
}

// Accepts only same-site paths ("/x/y?z"); anything else becomes "/".
export function safeReturnPath(value) {
  if (typeof value !== 'string' || !value.startsWith('/') || value.startsWith('//') || value.startsWith('/\\')) return '/';
  try {
    const u = new URL(value, 'https://placeholder.invalid');
    if (u.origin !== 'https://placeholder.invalid' || u.pathname.startsWith('/auth/')) return '/';
    return u.pathname + u.search;
  } catch (e) {
    return '/';
  }
}

export async function readSession(request, env) {
  return verifyToken(getCookie(request, config.sessionCookie), env.SESSION_SECRET);
}

export function redirect(location, setCookies = []) {
  const h = new Headers({ Location: location, 'Cache-Control': 'no-store' });
  for (const c of setCookies) h.append('Set-Cookie', c);
  return new Response(null, { status: 302, headers: h });
}

export function jsonResponse(status, data, setCookies = []) {
  const h = new Headers({ 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  for (const c of setCookies) h.append('Set-Cookie', c);
  return new Response(JSON.stringify(data), { status, headers: h });
}

export function notConfigured() {
  return new Response('Mezon login is not configured: set MEZON_CLIENT_ID, MEZON_CLIENT_SECRET and SESSION_SECRET in the Pages project settings.', {
    status: 500,
    headers: { 'Cache-Control': 'no-store' },
  });
}

// ---------- page gate rules ----------

// Canonical form so /foo, /foo/, /foo.html and /foo/index.html are treated alike.
export function canonPath(path) {
  let p = path;
  try { p = decodeURIComponent(p); } catch (e) { /* keep raw */ }
  p = p.replace(/\/{2,}/g, '/');
  if (!p.startsWith('/')) p = '/' + p;
  if (p.endsWith('/index.html')) return p.slice(0, -'index.html'.length);
  if (p.endsWith('.html')) return p.slice(0, -'.html'.length) + '/';
  const last = p.slice(p.lastIndexOf('/') + 1);
  if (!p.endsWith('/') && !last.includes('.')) return p + '/';
  return p;
}

function ruleScore(rule, path) {
  if (rule instanceof RegExp) return rule.test(path) ? rule.source.length : -1;
  const r = canonPath(String(rule));
  if (r === '/') return path === '/' ? 1 : -1;
  if (r.endsWith('/')) return path.startsWith(r) ? r.length : -1;
  return path === r ? r.length : -1;
}

function bestScore(rules, path) {
  let best = -1;
  for (const r of rules || []) best = Math.max(best, ruleScore(r, path));
  return best;
}

// Returns 'public' or 'login' for a request pathname.
export function classify(pathname, cfg = config) {
  const path = canonPath(pathname);
  if (path.startsWith('/auth/')) return 'public';
  if (path === canonPath(cfg.loginPage)) return 'public';
  const ext = /\.([a-z0-9]+)$/i.exec(path);
  if (ext && (cfg.publicExtensions || []).includes(ext[1].toLowerCase())) return 'public';
  const pub = bestScore(cfg.publicPaths, path);
  const login = bestScore(cfg.loginPaths, path);
  if (pub < 0 && login < 0) return cfg.defaultAccess === 'public' ? 'public' : 'login';
  return pub > login ? 'public' : 'login';
}
