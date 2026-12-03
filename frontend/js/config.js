/* Where the IMPKR-AGENT API runs.
   Served by the backend itself (python run.py on localhost, or opened through the ngrok address):
   the same server, ''.  Served by Vercel (or any other static host): the laptop backend, reached
   through its ngrok tunnel. */
(function () {
  const BACKEND = 'https://repeater-deeply-bodacious.ngrok-free.dev';
  const here = location.hostname;
  const sameServer = here === 'localhost' || here === '127.0.0.1' || here === new URL(BACKEND).hostname;
  window.IMPKR_API = window.IMPKR_API || (sameServer ? '' : BACKEND);
})();
