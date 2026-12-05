// Page gate: lets public paths through and sends everyone else to the login page.
// Rules live in functions/_lib/config.js. If the Mezon secrets are not set yet, the site
// is served as-is (ungated) so a first deploy never locks you out.
import config from './_lib/config.js';
import { classify, isConfigured, readSession } from './_lib/mezon.js';

export async function onRequest(context) {
  const { request, env } = context;
  if (!config.gateEnabled || !isConfigured(env)) return context.next();

  const url = new URL(request.url);
  if (classify(url.pathname) === 'public') return context.next();

  const session = await readSession(request, env);
  if (session) {
    context.data.user = { id: session.sub, username: session.username, name: session.name };
    const res = await context.next();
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
