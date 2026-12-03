@echo off
rem Expose the IMPKR-AGENT backend (python run.py, port 8000) at the fixed ngrok address used by the Vercel page.
rem Ollama stays private on this machine; only the backend is reachable.
ngrok http 8000 --url https://repeater-deeply-bodacious.ngrok-free.dev
