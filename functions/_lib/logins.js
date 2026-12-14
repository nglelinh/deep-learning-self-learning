// Records which Mezon user logged in, in the shared D1 database bound as LOGINS_DB.
// Best effort: a missing binding or a database error never blocks the login.
// Email is not stored (see callback.js); the column stays NULL.
export async function recordLogin(env, request, info) {
  const db = env.LOGINS_DB;
  if (!db || !info || !info.user_id) return;
  try {
    const site = new URL(request.url).host;
    const id = String(info.user_id);
    const username = String(info.username || '').slice(0, 120);
    const name = String(info.display_name || info.username || '').slice(0, 120);
    const at = new Date().toISOString();
    await db.batch([
      db.prepare(
        'INSERT INTO logins (site, mezon_user_id, username, display_name, first_login, last_login, login_count) VALUES (?1, ?2, ?3, ?4, ?5, ?5, 1) ' +
        'ON CONFLICT(site, mezon_user_id) DO UPDATE SET username = excluded.username, display_name = excluded.display_name, last_login = excluded.last_login, login_count = login_count + 1'
      ).bind(site, id, username, name, at),
      db.prepare('INSERT INTO login_events (site, mezon_user_id, at) VALUES (?1, ?2, ?3)').bind(site, id, at),
    ]);
  } catch (e) {
    console.warn('recordLogin failed', e && e.message);
  }
}
