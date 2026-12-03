"""FastAPI server: REST + Server-Sent Events for the animated frontend."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.baselines import BASELINES, run_baseline
from backend.config import ROOT, get_config
from backend.core import formulas as F
from backend.datasets.loaders import DATASETS, FAMILY, load_dataset, make_custom
from backend.evaluation.metrics import score_instance
from backend.evaluation.runner import PAPER, ExperimentRunner, _json_default
from backend.offline.maintenance import OfflineMaintenance
from backend.orchestrator.orchestrator import ABLATIONS, IMPKRAgent

from .answer_cache import AnswerCache

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("impkr.api")

cfg = get_config()
app = FastAPI(title="IMPKR-AGENT", version="1.0.0",
              description="Adaptive Evidence-Grounded Multi-Agent Reasoning for Trustworthy LLMs")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

FRONTEND = ROOT / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

_state: dict[str, Any] = {"agent": None, "offline": None, "jobs": {}}
_run_lock = threading.Lock()
_init_lock = threading.Lock()


def agent() -> IMPKRAgent:
    with _init_lock:
        if _state["agent"] is None:
            t = time.time()
            _state["phase"] = "Loading models and building the knowledge base"
            try:
                _state["agent"] = IMPKRAgent(cfg)
            except Exception as e:
                _state["error"] = f"{type(e).__name__}: {e}"
                log.error("startup failed: %s", _state["error"])
                raise HTTPException(503, _state["error"])
            _state["error"] = None
            _state["offline"] = OfflineMaintenance(_state["agent"].kb, cfg)
            if _state["agent"].fast.enabled:
                try:                  # load the reader and run the encoders once: the first answer is not slowed
                    _state["phase"] = "Loading the fast-path reader"
                    _state["agent"].fast.warm()
                except Exception as e:
                    log.warning("fast path unavailable (%s); every question uses the full pipeline", e)
                    _state["agent"].fast.enabled = False
            _warm_llm(_state["agent"])
            log.info("IMPKR-AGENT ready in %.1fs (LLM: %s)", time.time() - t, _state["agent"].llm.name)
        return _state["agent"]


def _warm_llm(a: IMPKRAgent) -> None:
    """Load CodeLlama now (a cold load takes 15-30 s, half the response budget) and keep it loaded
    while the server runs: the model's keep_alive is refreshed every 20 minutes when idle."""
    llm = a.llm
    if not cfg.dget("llm.warm_on_start", True) or not hasattr(llm, "warm"):
        return
    from backend.reasoning.prompts import BUDGET_INSTRUCTION
    try:
        _state["phase"] = "Loading CodeLlama into memory"
        log.info("CodeLlama loaded in %.1fs", llm.warm(BUDGET_INSTRUCTION))
    except Exception as e:                                   # pragma: no cover
        log.warning("could not pre-load CodeLlama (%s)", e)
        return

    def keep():
        while True:
            time.sleep(20 * 60)
            if _run_lock.acquire(blocking=False):            # never compete with a running question
                try:
                    llm.warm(BUDGET_INSTRUCTION)
                except Exception:
                    pass
                finally:
                    _run_lock.release()
    threading.Thread(target=keep, daemon=True, name="llm-keepalive").start()


def dumps(o) -> str:
    return json.dumps(o, default=_json_default)


@app.on_event("startup")
def _warm() -> None:
    def go():
        try:
            agent()
        except Exception:
            pass
    threading.Thread(target=go, daemon=True).start()


@app.post("/api/retry")
def retry():
    """Retry initialisation after installing/starting a missing backend (e.g. Ollama)."""
    from backend.llm import factory
    factory._INSTANCE = None
    _state["error"] = None
    threading.Thread(target=lambda: _safe(agent), daemon=True).start()
    return {"ok": True}


def _safe(fn):
    try:
        fn()
    except Exception:
        pass


# ------------------------------------------------------------------ pages
@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


# ----------------------------------------------------------------- status
@app.get("/api/status")
def status():
    ready = _state["agent"] is not None
    if not ready:
        return {"ready": False, "error": _state.get("error"), "phase": _state.get("phase")}
    a = agent()
    return {"ready": True, "llm": a.llm.name, "simulated": a.llm.is_simulated, "encoder": a.kb.encoder.name,
            "nli": a.verifier.nli.name, "kb": a.kb.stats(), "platt": {"a": a.scaler.a, "b": a.scaler.b,
                                                                     "fitted": a.scaler.fitted,
                                                                     "per_dataset": a.scaler.per_dataset},
            "thresholds": {"tau_E": a.verifier.tau_E, "tau_C": a.verifier.tau_C, "tau_V": a.controller.tau_V,
                           "tau_c": a.controller.tau_c, "tau_R": a.controller.tau_R, "tau_abs": a.controller.tau_abs,
                           "I_max": a.controller.I_max, "tau_U": a.router.tau_U}}


@app.get("/api/config")
def config():
    return JSONResponse(json.loads(dumps(dict(cfg))))


@app.get("/api/paper")
def paper():
    return PAPER


@app.get("/api/datasets")
def datasets():
    out = []
    for d in DATASETS:
        items = load_dataset(d, cfg)
        out.append({"name": d, "family": FAMILY[d], "count": len(items), "source": items[0].meta.get("source") if items else None,
                    "task_type": items[0].task_type if items else None})
    return out


@app.get("/api/datasets/{name}")
def dataset_items(name: str, limit: int = 50):
    if name not in DATASETS:
        raise HTTPException(404, "unknown dataset")
    return [{"id": i.id, "question": i.question, "task_type": i.task_type, "answer": i.answer if i.task_type in ("qa", "boolean") else None,
             "prompt": i.prompt, "buggy_code": i.buggy_code, "language": i.language}
            for i in load_dataset(name, cfg, limit)]


# ------------------------------------------------------------------ query
class QueryIn(BaseModel):
    question: str | None = None
    dataset: str | None = None
    instance_id: str | None = None
    task_type: str | None = None
    seed: int = 42
    ablation: str = "full"
    method: str | None = None       # baseline name (optional)


def _resolve(q: QueryIn):
    if q.dataset and q.instance_id:
        for inst in load_dataset(q.dataset, cfg):
            if str(inst.id) == str(q.instance_id):
                return inst
        raise HTTPException(404, "instance not found")
    if not q.question:
        raise HTTPException(400, "question or (dataset, instance_id) required")
    return make_custom(q.question, q.task_type)


_BENCH_INDEX: dict | None = None


def benchmark_match(question: str):
    """A typed question that is a benchmark item gets that item's reference answer,
    so accuracy (Eq. 26) can be computed for it."""
    global _BENCH_INDEX
    from backend.core.text import normalize_answer
    if _BENCH_INDEX is None:
        _BENCH_INDEX = {}
        for d in DATASETS:
            for i in load_dataset(d, cfg):
                if i.task_type in ("qa", "boolean"):
                    _BENCH_INDEX[normalize_answer(i.question)] = i
    return _BENCH_INDEX.get(normalize_answer(question))


_answers = AnswerCache(ROOT / "data" / "answer_cache.sqlite", float(cfg.dget("answer_cache.ttl_hours", 24)),
                       bool(cfg.dget("answer_cache.enabled", True)))


def _from_cache(hit: dict, t0: float, emit=None) -> dict:
    """A repeated question: the verified answer is returned with this response's real latency."""
    ms = round((time.perf_counter() - t0) * 1000, 1)
    out, m = hit["out"], hit.get("metrics")
    orig = out.get("latency_ms", {}) or {}
    out["cached"] = {"verified_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(hit["verified_at"])),
                     "age_s": round(time.time() - hit["verified_at"]), "original_latency_ms": orig.get("L_total"),
                     "original_mode": out.get("mode")}
    zero = {"L_retrieval": 0.0, "L_reason": 0.0, "L_verify": 0.0, "L_refine": 0.0, "L_overhead": ms}
    out["latency_ms"] = {**zero, "L_total": ms, "L_cache": ms, "L_par": 0.0}
    out["llm_calls"] = {"N_LLM": 0, "nli_calls": 0}
    out["tokens"] = {"input": 0, "output": 0, "total": 0}
    if m is not None:
        m = {**m, "L_total": {"value": ms, "eq": "39", "parts": zero}, "L_par": {"value": 0.0, "eq": "38"},
             "N_LLM": {"value": 0, "eq": "40", "parts": {"reason": 0, "verify": 0, "refine": 0}},
             "N_tokens": {"value": 0, "eq": "41", "input": 0, "output": 0}, "cached": True}
        out.setdefault("extra", {})["metrics"] = m
        _state.setdefault("session", []).append(m)
    if emit:
        emit({"stage": "cache_hit", "data": {**out["cached"], "answer": out.get("answer"), "decision": out.get("decision"),
                                             "trust": out.get("trust"), "latency_ms": ms}})
        if m is not None:
            emit({"stage": "metrics", "data": m})
    return out


def _execute(q: QueryIn, emit=None) -> dict:
    t0 = time.perf_counter()
    a = agent()
    inst = _resolve(q)
    ref_inst = inst if inst.dataset != "custom" else benchmark_match(inst.question)
    use_cache = not q.method and q.ablation == "full" and inst.dataset == "custom"
    if use_cache:
        hit = _answers.get(inst.question)
        if hit is not None:
            return _from_cache(hit, t0, emit)
    with _run_lock:
        if q.method and q.method in BASELINES:
            res = run_baseline(q.method, a, inst, q.seed)
        else:
            res = a.run(inst, q.seed, emit=emit, ablation=ABLATIONS.get(q.ablation, ABLATIONS["full"]))
        if ref_inst is not None:
            score_instance(ref_inst, res)                       # correct / hallucinated vs the reference
    out = res.summary()
    m = res.extra.get("metrics")
    if m is not None:
        if res.correct is not None:
            m["correct"] = {"value": bool(res.correct), "eq": "26", "reference": ref_inst.answer}
            # with a known reference, Eq. (27) also counts a wrong answered response as hallucinated
            m["hallucinated"]["value"] = bool(res.hallucinated) or m["hallucinated"]["value"]
        _state.setdefault("session", []).append(m)
        emit and emit({"stage": "metrics", "data": m})
    out["reference"] = ref_inst.answer if ref_inst is not None and ref_inst.task_type in ("qa", "boolean") else None
    out["dataset"] = inst.dataset
    out["task_type"] = inst.task_type
    out["tree"] = res.extra.get("tree")
    out["messages"] = res.extra.get("messages")
    if use_cache:
        try:
            _answers.put(inst.question, json.loads(dumps(out)), json.loads(dumps(m)) if m is not None else None)
        except Exception as e:  # pragma: no cover
            log.warning("answer cache write failed: %s", e)
    return out


@app.post("/api/query")
def query(q: QueryIn):
    return JSONResponse(json.loads(dumps(_execute(q))))


# --------------------------------------------------------------- jobs
# A question is a server-side job: it runs to completion independently of any
# browser connection and keeps every event, so clients can (re)attach at any time
# and resume exactly where they left off (SSE ids + Last-Event-ID).
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
HEARTBEAT_S = 10


def _start_job(q: QueryIn) -> dict:
    key = (q.question or "").strip().lower(), q.dataset, q.instance_id
    with _jobs_lock:
        for j in _jobs.values():                 # same question already running -> join it
            if j["key"] == key and j["status"] in ("queued", "running"):
                return j
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "key": key, "question": q.question or q.instance_id, "status": "queued",
               "events": [], "created": time.time(), "cond": threading.Condition()}
        _jobs[jid] = job
        old = sorted(_jobs.values(), key=lambda j: j["created"])[:-50]     # keep the last 50 jobs
        for j in old:
            if j["status"] not in ("queued", "running"):
                _jobs.pop(j["id"], None)

    def emit(ev):
        with job["cond"]:
            job["events"].append(ev)
            job["cond"].notify_all()

    def worker():
        try:
            if _run_lock.locked():
                emit({"stage": "queued", "data": {"message": "waiting for the previous question to finish"}})
            job["status"] = "running"
            res = _execute(q, emit)
            emit({"stage": "result", "data": json.loads(dumps(res))})
            job["status"] = "done"
        except HTTPException as e:
            job["status"] = "error"
            emit({"stage": "error", "data": {"message": e.detail}})
        except Exception as e:  # pragma: no cover
            log.exception("pipeline failed")
            job["status"] = "error"
            emit({"stage": "error", "data": {"message": f"{type(e).__name__}: {e}"}})

    threading.Thread(target=worker, daemon=True, name=f"job-{jid}").start()
    return job


def _job_stream(job: dict, start: int) -> StreamingResponse:
    async def gen():
        yield "retry: 2000\n\n"
        i, last_beat = start, time.time()
        while True:
            evs = job["events"]
            while i < len(evs):
                yield f"id: {i}\ndata: {dumps(evs[i])}\n\n"
                i += 1
                last_beat = time.time()
            if job["status"] in ("done", "error") and i >= len(job["events"]):
                yield "event: end\ndata: {}\n\n"
                break
            if time.time() - last_beat >= HEARTBEAT_S:          # keep idle connections alive
                yield ": heartbeat\n\n"
                last_beat = time.time()
            await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})


@app.post("/api/ask")
def ask(q: QueryIn):
    """Start (or join) a question job; returns its id. The answer is produced even if no client is connected."""
    if not (q.question or (q.dataset and q.instance_id)):
        raise HTTPException(400, "question required")
    job = _start_job(q)
    return {"job_id": job["id"], "status": job["status"]}


@app.get("/api/jobs/{jid}")
def job_info(jid: str):
    job = _jobs.get(jid)
    if not job:
        raise HTTPException(404, "unknown job (the server may have been restarted)")
    return {"job_id": jid, "status": job["status"], "question": job["question"], "events": len(job["events"])}


@app.get("/api/jobs/{jid}/stream")
async def job_stream(jid: str, request: Request, since: int = -1):
    job = _jobs.get(jid)
    if not job:
        raise HTTPException(404, "unknown job (the server may have been restarted)")
    last = request.headers.get("last-event-id")
    start = int(last) + 1 if last and last.isdigit() else since + 1
    return _job_stream(job, max(0, start))


@app.get("/api/query/stream")
async def query_stream(request: Request, question: str | None = None, dataset: str | None = None,
                       instance_id: str | None = None, task_type: str | None = None, seed: int = 42,
                       ablation: str = "full"):
    """Backwards-compatible one-shot stream (now backed by a resumable job)."""
    q = QueryIn(question=question, dataset=dataset, instance_id=instance_id, task_type=task_type, seed=seed,
                ablation=ablation)
    job = _start_job(q)
    last = request.headers.get("last-event-id")
    return _job_stream(job, int(last) + 1 if last and last.isdigit() else 0)


@app.get("/api/session")
def session_metrics():
    """Metrics over all questions answered since the server started (manuscript equations)."""
    ms = _state.get("session", [])
    if not ms:
        return {"n": 0}
    mean = lambda k: sum(m[k]["value"] for m in ms) / len(ms)
    lat = [m["L_total"]["value"] for m in ms]
    scored = [m["correct"]["value"] for m in ms if "correct" in m]
    return {
        "n": len(ms),
        "HR": {"value": F.hallucination_rate([m["hallucinated"]["value"] for m in ms]), "eq": "27"},
        "accuracy": {"value": 100 * F.decision_accuracy(scored) if scored else None, "eq": "26", "n_ref": len(scored)},
        "response_control": {"value": F.response_control_proportions([m["decision"] for m in ms]), "eq": "43"},
        "L_avg": {"value": F.average_latency([0.0] * len(lat), lat), "eq": "37"},
        "T_mean": {"value": mean("T"), "eq": "22"}, "KGS_mean": {"value": mean("KGS"), "eq": "28"},
        "SD_mean": {"value": mean("SD"), "eq": "42"}, "V_mean": {"value": mean("V"), "eq": "18"},
        "R_mean": {"value": mean("R"), "eq": "19"},
        "N_LLM_total": {"value": sum(m["N_LLM"]["value"] for m in ms), "eq": "40"},
        "N_tokens_total": {"value": sum(m["N_tokens"]["value"] for m in ms), "eq": "41"},
        "refinement_rate": {"value": sum(1 for m in ms if m["iterations"] > 1) / len(ms)},
    }


@app.get("/api/baselines")
def baselines():
    return {"baselines": list(BASELINES), "ablations": {k: v.name for k, v in ABLATIONS.items()}}


# --------------------------------------------------------------------- KG
@app.get("/api/kg/graph")
def kg_graph(q: str = "Christopher Nolan", hops: int = 2):
    a = agent()
    seeds = a.kb.kg.link_entities(F_entities(q))
    return {"seeds": seeds, **a.kb.kg.store.subgraph(seeds, hops)}


def F_entities(q: str) -> list[str]:
    from backend.core.text import content_tokens, entities
    return entities(q) + [w for w in content_tokens(q) if len(w) > 3][:4]


@app.get("/api/kg/stats")
def kg_stats():
    a = agent()
    return {**a.kb.kg.stats(), "changelog": a.kb.kg.changelog[-10:], "quarantine": a.kb.kg.quarantine[-10:]}


# ---------------------------------------------------------------- offline
class OfflineIn(BaseModel):
    docs: list[dict] = []
    force_refresh: bool = False


@app.post("/api/offline/run")
def offline_run(body: OfflineIn):
    agent()
    with _run_lock:
        rep = _state["offline"].run(body.docs, force_refresh=body.force_refresh)
    return JSONResponse(json.loads(dumps(rep)))


# ------------------------------------------------------------ experiments
class ExpIn(BaseModel):
    include: list[str] = ["calibrate", "vii", "viii", "ix", "x", "xi", "sens"]
    datasets: list[str] | None = None
    limit: int | None = None
    seeds: list[int] | None = None


@app.post("/api/experiments/run")
def experiments_run(body: ExpIn):
    a = agent()
    job = uuid.uuid4().hex[:8]
    st = {"id": job, "status": "running", "progress": [], "started": time.time(), "result": None}
    _state["jobs"][job] = st

    def prog(p):
        st["progress"].append(p)
        st["progress"] = st["progress"][-200:]
        st["last"] = p

    def worker():
        try:
            r = ExperimentRunner(cfg, a, prog)
            if body.seeds:
                r.seeds = body.seeds
            with _run_lock:
                st["result"] = r.run_all(body.datasets, body.limit, tuple(body.include))
            st["status"] = "done"
        except Exception as e:  # pragma: no cover
            log.exception("experiment failed")
            st["status"], st["error"] = "error", f"{type(e).__name__}: {e}"

    threading.Thread(target=worker, daemon=True).start()
    return {"job": job}


@app.get("/api/experiments/status/{job}")
def experiments_status(job: str):
    st = _state["jobs"].get(job)
    if not st:
        raise HTTPException(404, "unknown job")
    return {"id": job, "status": st["status"], "last": st.get("last"), "elapsed": round(time.time() - st["started"], 1),
            "error": st.get("error")}


@app.get("/api/experiments/latest")
def experiments_latest():
    p = cfg.path(cfg.dget("project.artifacts_dir", "artifacts")) / "results" / "latest.json"
    if not p.exists():
        return {"available": False, "paper": PAPER}
    return JSONResponse({"available": True, **json.loads(p.read_text(encoding="utf-8"))})


# --------------------------------------------------------------- formulas
@app.get("/api/formulas/demo")
def formulas_demo():
    """Small worked example of the control equations for the UI."""
    V, A, M = 0.82, 0.67, 0.74
    r = F.raw_reliability(V, A, M, [0.5, 0.3, 0.2])
    c = F.platt(r, 7.0, -3.6)
    return {"V": V, "A": A, "M": M, "r": r, "c_hat": c, "band": F.confidence_band(c, 0.7, 0.4),
            "accept": F.accept(V, c, 0.0, 1, 0.7, 0.7, 0.2)}
