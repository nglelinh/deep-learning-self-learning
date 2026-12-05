// Settings for "Login with Mezon" + the page gate (Cloudflare Pages Functions).
// No secrets here. Secrets/ids come from Pages environment variables:
//   MEZON_CLIENT_ID, MEZON_CLIENT_SECRET, SESSION_SECRET
// Optional env vars: MEZON_REDIRECT_URI (force the callback URL), SESSION_TTL_SECONDS (default 7 days).
//
// Matching rules (applied to the request path after normalizing /index.html and .html):
//   '/'            exact home page only
//   '/dir/'        that directory and everything below it
//   '/file.txt'    that exact file
//   /regex/        a JavaScript RegExp tested on the normalized path
// If both lists match, the longer (more specific) rule wins; a tie means "login required".

export default {
  // Set to false to switch the page gate off (the /auth/* endpoints keep working).
  gateEnabled: true,

  // 'login' = every page needs a Mezon login unless it matches publicPaths.
  // 'public' = every page is open unless it matches loginPaths.
  defaultAccess: 'login',

  publicPaths: [
    '/',
    '/index.html',
    /^\/page\d+\/$/, // home page pagination
    '/public/',
    '/img/',
    '/robots.txt',
    '/sitemap.xml',
    '/atom.xml',
    '/feed.xml',
    '/404.html',
  ],

  loginPaths: [
    // e.g. '/contents/', when defaultAccess is 'public'
  ],

  // Files with these extensions are always public (css, images, video...). Empty the list to protect them too.
  publicExtensions: ['css', 'js', 'mjs', 'json', 'xml', 'txt', 'map', 'png', 'jpg', 'jpeg', 'gif', 'svg', 'webp', 'ico', 'woff', 'woff2', 'ttf', 'mp4', 'webm', 'mp3'],

  // Always public, so people can sign in. Unauthenticated page requests are sent here.
  loginPage: '/login/',

  sessionCookie: 'mz_session',
};
