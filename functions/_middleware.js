// 1. Old GitHub Pages paths (/<repo>/...) -> 301 to the same page at the root.
// 2. Page gate: public paths pass; everyone else is sent to the login page.
//    Rules live in functions/_lib/config.js. If the Mezon secrets are not set, the site is served ungated.
// 3. HTML responses: links that still point at the old GitHub Pages site are rewritten to root-relative.
import config from './_lib/config.js';
import site from './_lib/site.js';
import { classify, isConfigured, readSession } from './_lib/mezon.js';

const LB = site.legacyBase || '';
const LO = (site.legacyOrigin || '') + LB;

export function fixLegacyUrl(v) {
  if (!LB || typeof v !== 'string') return v;
  if (v === LO || v === LO + '/') return '/';
  if (v.startsWith(LO + '/')) return v.slice(LO.length);
  if (v === LB) return '/';
  if (v.startsWith(LB + '/')) return v.slice(LB.length);
  return v;
}

function rewriteLinks(res) {
  const type = res.headers.get('Content-Type') || '';
  if (!LB || !type.includes('text/html') || typeof HTMLRewriter === 'undefined') return res;
  const attr = (name) => ({
    element(el) {
      const v = el.getAttribute(name);
      const nv = fixLegacyUrl(v);
      if (nv !== v) el.setAttribute(name, nv);
    },
  });
  return new HTMLRewriter()
    .on('a[href], link[href], area[href]', attr('href'))
    .on('img[src], script[src], source[src], iframe[src], video[src], audio[src], embed[src]', attr('src'))
    .on('object[data]', attr('data'))
    .transform(res);
}

export async function onRequest(context) {
  const { request, env } = context;
  const url = new URL(request.url);

  if (LB && (url.pathname === LB || url.pathname.startsWith(LB + '/'))) {
    return new Response(null, { status: 301, headers: { Location: (url.pathname.slice(LB.length) || '/') + url.search } });
  }

  if (!config.gateEnabled || !isConfigured(env) || classify(url.pathname) === 'public') {
    return rewriteLinks(await context.next());
  }

  const session = await readSession(request, env);
  if (session) {
    context.data.user = { id: session.sub, username: session.username, name: session.name };
    const res = rewriteLinks(await context.next());
    const out = new Response(res.body, res);
    out.headers.set('Cache-Control', 'private, no-store'); // protected pages must not be cached for others
    return out;
  }

  const wantsPage = (request.method === 'GET' || request.method === 'HEAD') && (request.headers.get('Accept') || '').includes('text/html');
  if (wantsPage) {
    const target = config.loginPage + '?return=' + encodeURIComponent(url.pathname + url.search);
    return new Response(null, { status: 302, headers: { Location: target, 'Cache-Control': 'no-store' } });
  }
  return new Response('Login required', { status: 401, headers: { 'Cache-Control': 'no-store' } });
}
