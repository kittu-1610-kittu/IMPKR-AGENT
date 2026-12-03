/* Where the IMPKR-AGENT API runs.
   ''  -> the same server that serves this page (python run.py, or the Render service itself).
   On Vercel, set it to the Render backend URL, e.g. 'https://impkr-agent.onrender.com'. */
window.IMPKR_API = window.IMPKR_API || '';
