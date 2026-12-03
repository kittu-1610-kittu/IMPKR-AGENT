"""Question jobs must survive dropped connections: resumable, heart-beating event streams."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["IMPKR_LLM"] = "simulated"

import pytest  # noqa: E402


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from backend.api import server
    from backend.config import override
    server.cfg = override(server.cfg, {"embeddings.use_transformer": False, "verification.use_nli_model": False,
                                       "retrieval.web.online": False, "retrieval.kg.backend": "memory"})
    with TestClient(server.app) as c:
        for _ in range(120):
            if c.get("/api/status").json().get("ready"):
                break
            time.sleep(0.5)
        yield c


def _wait(c, jid, timeout=120):
    for _ in range(timeout * 4):
        info = c.get(f"/api/jobs/{jid}").json()
        if info["status"] in ("done", "error"):
            return info
        time.sleep(0.25)
    raise AssertionError("job did not finish")


def _events(c, jid, since=-1):
    import json
    out = []
    with c.stream("GET", f"/api/jobs/{jid}/stream?since={since}") as r:
        cur_id = None
        for line in r.iter_lines():
            if line.startswith("id: "):
                cur_id = int(line[4:])
            elif line.startswith("data: ") and cur_id is not None:
                out.append((cur_id, json.loads(line[6:])))
                cur_id = None
            elif line.startswith("event: end"):
                break
    return out


def test_job_completes_without_any_client(client):
    jid = client.post("/api/ask", json={"question": "Did Aristotle use a laptop?"}).json()["job_id"]
    info = _wait(client, jid)                               # nobody is listening while it runs
    assert info["status"] == "done"
    evs = _events(client, jid)                              # attach afterwards: everything is still there
    stages = [e["stage"] for _, e in evs]
    assert stages[-1] == "result" and "verification" in stages
    assert [i for i, _ in evs] == list(range(len(evs)))     # numbered, gap-free


def test_resume_from_last_event_id(client):
    jid = client.post("/api/ask", json={"question": "Who directed Inception?"}).json()["job_id"]
    _wait(client, jid)
    full = _events(client, jid)
    k = len(full) // 2
    rest = _events(client, jid, since=k)                    # reconnect after event k
    assert [i for i, _ in rest] == list(range(k + 1, len(full)))
    # Last-Event-ID header (what EventSource sends on reconnect) resumes the same way
    import json
    with client.stream("GET", f"/api/jobs/{jid}/stream", headers={"Last-Event-ID": str(k)}) as r:
        first = next(l for l in r.iter_lines() if l.startswith("id: "))
    assert int(first[4:]) == k + 1
    _ = json


def test_duplicate_question_joins_running_job_and_unknown_job_404(client):
    a = client.post("/api/ask", json={"question": "Can penguins fly?"}).json()["job_id"]
    b = client.post("/api/ask", json={"question": "Can penguins fly?"}).json()["job_id"]
    info = client.get(f"/api/jobs/{a}").json()
    assert a == b or info["status"] == "done"
    _wait(client, a)
    assert client.get("/api/jobs/doesnotexist").status_code == 404
