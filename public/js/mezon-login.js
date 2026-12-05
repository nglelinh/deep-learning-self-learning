/*
 * "Login with Mezon" front end (vanilla JS, no dependencies).
 * Talks to the same-origin Cloudflare Pages Functions in functions/auth/. The session is an
 * HttpOnly cookie, so this script never sees a token: it only asks /auth/me who is logged in.
 *
 *   click login  -> /auth/login?return=<this page>
 *   page load    -> GET /auth/me  -> shows name + avatar + logout, or the login button
 *   click logout -> POST /auth/logout, then reload
 *
 * Extras:
 *   - any <a data-mezon-login-link> gets href="/auth/login?return=<?return= param or this page>"
 *   - any element with data-mezon-login-error is shown when the page URL has ?error=...
 *   - window.MezonLogin.getUser(), .login(), .logout(); document event "mezon:change" (detail: user|null)
 */
(function () {
  'use strict';

  var root = document.getElementById('mezon-login');
  var authBase = root ? (root.getAttribute('data-auth-base') || '').replace(/\/+$/, '') : '';
  var currentUser = null;

  function loginUrl(returnPath) {
    return authBase + '/auth/login?return=' + encodeURIComponent(returnPath);
  }
  function here() {
    return window.location.pathname + window.location.search;
  }

  // Login page helpers (work even without the header widget).
  var params = new URLSearchParams(window.location.search);
  var back = params.get('return') || '/';
  Array.prototype.forEach.call(document.querySelectorAll('[data-mezon-login-link]'), function (a) {
    a.setAttribute('href', loginUrl(back));
  });
  if (params.get('error')) {
    Array.prototype.forEach.call(document.querySelectorAll('[data-mezon-login-error]'), function (el) { el.hidden = false; });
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
    loginBtn.hidden = !!user;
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
      .then(function () { render(null); window.location.reload(); });
  }

  loginBtn.addEventListener('click', login);
  logoutBtn.addEventListener('click', logout);
  window.MezonLogin = { getUser: function () { return currentUser; }, login: login, logout: logout };

  fetch(authBase + '/auth/me', { credentials: 'same-origin' })
    .then(function (res) { return res.ok ? res.json() : { user: null }; })
    .then(function (data) {
      render(data && data.user ? data.user : null);
      // Not configured / endpoint missing (e.g. GitHub Pages build): hide the button entirely.
      if (!data || data.configured === false) loginBtn.hidden = true;
    })
    .catch(function () { render(null); loginBtn.hidden = true; });
})();
