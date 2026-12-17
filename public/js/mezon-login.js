/*
 * "Login with Mezon" front end (vanilla JS, no dependencies).
 * Pages are served straight from the CDN; only /auth/* runs a Cloudflare Pages Function.
 * The session itself is an HttpOnly cookie this script never sees. /auth/callback also sets two
 * readable cookies: mz_auth=1 (logged in, read by the inline gate in _includes/mezon-gate.html)
 * and mz_name (display name, URL-encoded).
 *
 *   header       -> name from sessionStorage (filled by one GET /auth/me per browser session)
 *                   or from mz_name; login button when mz_auth is missing
 *   click login  -> /auth/login?next=<this page>
 *   click logout -> POST /auth/logout, clear the readable cookies + cache, reload
 *   /login/ page -> one GET /auth/me: an older session without mz_auth gets it back; a site without
 *                   Mezon secrets sets mz_open=1 (site stays open, like before); then back to ?return=
 *
 * Extras:
 *   - any <a data-mezon-login-link> gets href="/auth/login?return=<?return= param or this page>"
 *   - any element with data-mezon-login-error is shown when the page URL has ?error=...
 *   - window.MezonLogin.getUser(), .login(), .logout(); document event "mezon:change" (detail: user|null)
 */
(function () {
  'use strict';

  var CACHE_KEY = 'mz_user';
  var root = document.getElementById('mezon-login');
  var authBase = root ? (root.getAttribute('data-auth-base') || '').replace(/\/+$/, '') : '';
  var currentUser = null;

  function getCookie(name) {
    var m = document.cookie.match(new RegExp('(?:^|;\\s*)' + name + '=([^;]*)'));
    return m ? m[1] : null;
  }
  function setCookie(name, value, maxAge) {
    var secure = location.protocol === 'https:' ? '; Secure' : '';
    document.cookie = name + '=' + value + '; Path=/; Max-Age=' + maxAge + '; SameSite=Lax' + secure;
  }
  function clearLocal() {
    setCookie('mz_auth', '', 0);
    setCookie('mz_name', '', 0);
    try { sessionStorage.removeItem(CACHE_KEY); } catch (e) { /* private mode */ }
  }
  function readCache() {
    try { return JSON.parse(sessionStorage.getItem(CACHE_KEY) || 'null'); } catch (e) { return null; }
  }
  function writeCache(user) {
    try { sessionStorage.setItem(CACHE_KEY, JSON.stringify(user)); } catch (e) { /* private mode */ }
  }
  function safePath(p) {
    return typeof p === 'string' && p.charAt(0) === '/' && p.charAt(1) !== '/' && p.charAt(1) !== '\\' && p.indexOf('/auth/') !== 0 && !/^\/login\/?(?:[?#]|$)/.test(p) ? p : '/';
  }
  function loginUrl(returnPath) {
    return authBase + '/auth/login?next=' + encodeURIComponent(returnPath);
  }
  function here() {
    return window.location.pathname + window.location.search;
  }
  function fetchMe() {
    return fetch(authBase + '/auth/me', { credentials: 'same-origin' })
      .then(function (res) { return res.ok ? res.json() : null; })
      .catch(function () { return null; });
  }

  var loggedIn = getCookie('mz_auth') === '1';
  var openSite = getCookie('mz_open') === '1';
  if (!loggedIn) { try { sessionStorage.removeItem(CACHE_KEY); } catch (e) { /* ignore */ } }

  // Login page helpers (work even without the header widget).
  var params = new URLSearchParams(window.location.search);
  var back = safePath(params.get('next') || params.get('return') || '/');
  var loginLinks = document.querySelectorAll('[data-mezon-login-link]');
  Array.prototype.forEach.call(loginLinks, function (a) { a.setAttribute('href', loginUrl(back)); });
  if (params.get('error')) {
    Array.prototype.forEach.call(document.querySelectorAll('[data-mezon-login-error]'), function (el) { el.hidden = false; });
  }
  // Login page: never leave a logged-in visitor on the login screen. The inline script in
  // _includes/mezon-gate.html hides the page (html.mz-checking) and, with the mz_auth flag, has
  // already sent the visitor back; this is the backup, plus the check for a session whose flag cookie is missing.
  function reveal() { document.documentElement.classList.remove('mz-checking'); }
  var onLoginPage = loginLinks.length > 0;
  if (onLoginPage) {
    setTimeout(reveal, 2500);
    if (params.get('error')) {
      reveal();
    } else if (onLoginPage && loggedIn) {
      window.location.replace(back);
    } else {
      fetchMe().then(function (data) {
        if (data && data.configured === false) {
          setCookie('mz_open', '1', 86400);
          window.location.replace(back);
        } else if (data && data.user) {
          var left = Math.max(60, (data.user.expires_at || 0) - Math.floor(Date.now() / 1000));
          setCookie('mz_auth', '1', left);
          setCookie('mz_name', encodeURIComponent(data.user.name || data.user.username || ''), left);
          writeCache(data.user);
          window.location.replace(back);
        } else {
          reveal();
        }
      });
    }
  }

  if (!root) return;

  var loginBtn = root.querySelector('[data-mezon-action="login"]');
  var logoutBtn = root.querySelector('[data-mezon-action="logout"]');
  var userBox = root.querySelector('.mezon-login__user');
  var nameEl = root.querySelector('.mezon-login__name');
  var avatarEl = root.querySelector('.mezon-login__avatar');
  loginBtn.textContent = root.getAttribute('data-label-login');
  logoutBtn.textContent = root.getAttribute('data-label-logout');

  function render(user) {
    currentUser = user;
    loginBtn.hidden = !!user || openSite;
    userBox.hidden = !user;
    if (user) {
      nameEl.textContent = user.name || user.username || '';
      if (user.avatar && /^https?:\/\//.test(user.avatar)) {
        avatarEl.src = user.avatar;
        avatarEl.hidden = false;
      } else {
        avatarEl.hidden = true;
      }
    }
    document.dispatchEvent(new CustomEvent('mezon:change', { detail: user }));
  }

  function login() {
    window.location.href = loginUrl(here());
  }

  function logout() {
    fetch(authBase + '/auth/logout', { method: 'POST', credentials: 'same-origin' })
      .catch(function () {})
      .then(function () { clearLocal(); render(null); window.location.reload(); });
  }

  loginBtn.addEventListener('click', login);
  logoutBtn.addEventListener('click', logout);
  window.MezonLogin = { getUser: function () { return currentUser; }, login: login, logout: logout };

  if (!loggedIn) { render(null); return; }

  var cached = readCache();
  if (cached) { render(cached); return; }

  var name = getCookie('mz_name');
  var guess = null;
  try { guess = { name: name ? decodeURIComponent(name) : '' }; } catch (e) { guess = { name: '' }; }
  render(guess);

  // Once per browser session: confirm the session and fetch the avatar.
  fetchMe().then(function (data) {
    if (!data) return; // network trouble: keep the name from the cookie
    if (data.user) { writeCache(data.user); render(data.user); return; }
    if (data.configured === false) return;
    // The flag cookie outlived the real session (expired or the secret changed): log in again.
    clearLocal();
    if (window.MEZON_GATED) window.location.replace('/login/?next=' + encodeURIComponent(here()));
    else render(null);
  });
})();
