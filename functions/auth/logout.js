// POST /auth/logout -> clears the session cookie and the readable flag/name cookies.
// (SameSite=Lax stops cross-site POSTs from carrying the session.)
import config from '../_lib/config.js';
import { cookie, jsonResponse } from '../_lib/mezon.js';

export async function onRequestPost({ request }) {
  return jsonResponse(200, { ok: true }, [
    cookie(request, config.sessionCookie, '', { maxAge: 0 }),
    cookie(request, config.authCookie, '', { maxAge: 0, httpOnly: false }),
    cookie(request, config.nameCookie, '', { maxAge: 0, httpOnly: false }),
  ]);
}
