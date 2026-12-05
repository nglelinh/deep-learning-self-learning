// POST /auth/logout -> clears the session cookie. (SameSite=Lax stops cross-site POSTs from carrying it.)
import config from '../_lib/config.js';
import { cookie, jsonResponse } from '../_lib/mezon.js';

export async function onRequestPost({ request }) {
  return jsonResponse(200, { ok: true }, [cookie(request, config.sessionCookie, '', { maxAge: 0 })]);
}
