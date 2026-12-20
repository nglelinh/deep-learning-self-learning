// Gate course video files (.mp4, .webm, .m4v, .mov) behind Mezon login.
// Keeps lesson HTML, subtitles (.vtt), and poster images public while blocking unauthenticated video downloads.
import { isConfigured, readSession } from '../../_lib/mezon.js';

const VIDEO_EXT = /\.(?:mp4|webm|m4v|mov)$/i;

export async function onRequest(context) {
  const { request, env } = context;
  const url = new URL(request.url);

  if (!VIDEO_EXT.test(url.pathname)) {
    return context.next();
  }

  if (!isConfigured(env)) {
    return context.next();
  }

  const session = await readSession(request, env);
  if (session) {
    return context.next();
  }

  return new Response('Authentication required. Please sign in with Mezon to watch course videos.', {
    status: 401,
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
      'Cache-Control': 'no-store, private',
      'X-Robots-Tag': 'noindex',
    },
  });
}
