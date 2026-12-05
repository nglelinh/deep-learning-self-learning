// GET /auth/me -> { user: {...} } or { user: null } (always 200, so the page console stays quiet)
import { isConfigured, jsonResponse, readSession } from '../_lib/mezon.js';

export async function onRequestGet({ request, env }) {
  if (!isConfigured(env)) return jsonResponse(200, { user: null, configured: false });
  const s = await readSession(request, env);
  if (!s) return jsonResponse(200, { user: null });
  return jsonResponse(200, { user: { id: s.sub, username: s.username, name: s.name, avatar: s.avatar, expires_at: s.exp } });
}
