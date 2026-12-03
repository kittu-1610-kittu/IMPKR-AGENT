---
title: IMPKR-AGENT
emoji: 🧭
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Evidence-grounded multi-agent reasoning, verified
---

# IMPKR-AGENT

Implementation of *IMPKR-AGENT: Adaptive Evidence-Grounded Multi-Agent Reasoning for Trustworthy Large Language Models*: backend, multi-agent orchestration, evaluation harness and an animated web UI.

## Quick start

```powershell
cd "D:\Hari Krishna\IMPKR-Agent"
.\.venv\Scripts\python.exe run.py          # http://127.0.0.1:8000
```

The `.venv` was created from Anaconda Python 3.13 with `requirements-core.txt`, `faiss-cpu==1.14.2` and `neo4j==6.2.0`. To recreate it:

```powershell
C:\Users\panem\anaconda3\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt      # full paper stack (torch, transformers, ...)
```

Tests: `.\.venv\Scripts\python.exe -m pytest tests -q`

## Models (Table V): real models by default

| Component | Paper setting | Default in this implementation |
|---|---|---|
| Base LLM | CodeLlama-13B-Instruct, T=0.2, top-p=0.95, 2048 tokens | `codellama:13b-instruct` served by Ollama (`llm.backend: ollama`); `hf` runs it through transformers on a GPU |
| Embedding φ | microsoft/graphcodebert-base | GraphCodeBERT via transformers (required) |
| NLI | cross-encoder/nli-deberta-v3-base | DeBERTa cross-encoder via sentence-transformers (required) |
| Vector retrieval | faiss-cpu 1.14.2, cosine, k=10 | faiss-cpu 1.14.2 `IndexFlatIP` on L2-normalised embeddings |
| Relational retrieval | SQL database | SQLite with FTS5/BM25 |
| Web/document retrieval | Web search | local BM25 by default; `retrieval.web.online: true` uses the Wikipedia API |
| KG | Neo4j driver 6.2.0, 4-hop, 12 nodes/step | Neo4j when `NEO4J_PASSWORD` is set and the server is reachable, otherwise an in-memory graph with the same API |
| Calibration | Platt scaling | fitted on the validation split |

If the LLM backend is missing, the server does not silently fall back: the dashboard shows the error and the setup command. Setup:

```powershell
ollama pull codellama:13b-instruct
$env:NEO4J_PASSWORD = "<your Neo4j password>"     # optional, for the Neo4j KG backend
.\.venv\Scripts\python.exe run.py
```

On a CPU-only machine (no CUDA GPU), a full pipeline run makes 10–20 LLM calls and takes a few minutes per query. A five-seed evaluation over full benchmarks therefore needs a GPU or a lot of time; use `--limit` for small runs.

The offline simulator (`$env:IMPKR_LLM = "simulated"`) remains for tests and no-model demos. It extracts answers from evidence and is not CodeLlama, so numbers produced with it are not paper results. The dashboard marks such runs.

## Where each part of the manuscript lives

| Manuscript | Code |
|---|---|
| Eq. 1, Algorithms 1 & 2 | `backend/orchestrator/orchestrator.py` (`IMPKRAgent.run`, `_algorithm2`) |
| Eqs. 2–8, Table III (routing, re-orchestration) | `backend/orchestrator/routing.py` |
| Eq. 9, parallel retrieval, Eq. 38 | `backend/retrieval/parallel.py`, `vector_faiss.py`, `relational_sql.py`, `web_search.py`, `kg_neo4j.py` |
| Eqs. 10–11 (scoring, fusion), x_E | `backend/retrieval/fusion.py` |
| Eq. 12, KG maintenance G_t → G_t+1 | `backend/retrieval/kg_neo4j.py` (`KnowledgeGraph.update`) |
| Fig. 2 offline layer | `backend/offline/maintenance.py` |
| Eqs. 13–14 (CoT / ToT) | `backend/reasoning/engine.py` |
| Base and conditional agents, blackboard | `backend/agents/agents.py`, `backend/core/blackboard.py` |
| Eqs. 15–19 (NLI, status, s(c), V, R), CoVe, KG support | `backend/verification/` |
| Eqs. 20–22 (Platt) | `backend/calibration/platt.py` |
| Eqs. 23–25 (control, guardrails, refinement) | `backend/control/response_control.py`, `claim_verifier.refinement_query` |
| Eqs. 26–44 (all metrics) | `backend/core/formulas.py`, `backend/evaluation/metrics.py` |
| Baselines (Sec. IV-C) | `backend/baselines/baselines.py` (Vanilla, CoT, RAG, Self-Consistency, ReAct, AutoGen, Self-RAG, GraphRAG, RAPTOR, LightRAG, Graph of Thoughts) |
| Tables VII–XI, refinement ablation, threshold sensitivity, 5 seeds, 95% CI | `backend/evaluation/runner.py` |

Every formula is a pure function in `backend/core/formulas.py`, and each is unit-tested in `tests/test_formulas.py`.

## Datasets

Small subsets of all six benchmarks ship in `backend/datasets/samples/` in their native formats, so everything works offline. The HotpotQA and StrategyQA items are written in the benchmark format. Some MBPP items are MBPP-style rather than official. The Defects4J items are illustrative single-hunk Java bugs; they compile and run with the local JDK. For the full benchmarks:

```powershell
.\.venv\Scripts\python.exe -m pip install datasets
.\.venv\Scripts\python.exe scripts\download_datasets.py --all              # HotpotQA, StrategyQA, HumanEval, MBPP, QuixBugs
.\.venv\Scripts\python.exe scripts\download_datasets.py --defects4j --d4j-bugs Lang-1,Math-5   # needs the defects4j CLI
```

Files land in `data/<name>.jsonl` and take precedence over the samples. Real Defects4J patches are checked with `defects4j compile` and `defects4j test` (`backend/execution/defects4j.py`).

## Experiments

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py                    # calibration + Tables VII-XI + sensitivity, 5 seeds
.\.venv\Scripts\python.exe scripts\run_experiments.py --limit 5 --only vii x
```

Results go to `artifacts/results/latest.json`, and the Experiments page shows them next to the manuscript's values. The protocol: Platt (a, b) are fitted on the validation split (every third item); scores are computed on the test split; mean ± sample SD is taken over seeds {42, 52, 62, 72, 82}; 95% intervals use t₀.₉₇₅,₄ = 2.776.

Definitions used where the manuscript leaves room:

- **HR**: a response is hallucinated if it is answered (not abstained) and is either incorrect or contains a contradicted claim.
- **Reliability y_i**: correct and not hallucinated (Eq. 34).
- **F1 in the baseline table**: answer-token F1 for QA, and the fraction of tests passed for code.
- **Claim P/R/F1**: gold claim labels come from an oracle check against the gold supporting paragraphs (QA) or test execution (code).

## Web interface

A chat interface with two views on the same page.

**Chat.** Ask a question. The system works in the background (retrieval, reasoning, claim checking, accept/refine/abstain) and replies according to the decision:

- **Accept:** the answer, marked "Verified".
- **Refine:** the answer, marked "Verified after refinement".
- **Abstain:** "I could not verify an answer…", with the rejected draft labelled as unverified.

Each reply shows its trust score T (Eq. 22), how many claims were supported, and expandable lists of the checked claims and the evidence.

**Process.** Live tracking of the eight steps for each question, streamed over Server-Sent Events. CodeLlama's text streams into the active step. When the answer is done, a metrics table lists, each with its equation number: U_pre (3), U_post (7), V (18), R (19), r (20), ĉ (21), T (22), band (23), the Eq. 24 acceptance checks, KGS (28), SD (42), L_par (38), L_total and its parts (39), N_LLM (40) and N_tokens (41). A session panel tracks P_acc/P_ref/P_abs (43), L_avg (37) and mean T, V, R, KGS and SD across all questions asked.

## External and up-to-date knowledge

The four retrieval branches of Fig. 1 combine local and live sources:

| Branch | Local (datasets, curated KB) | Live, external |
|---|---|---|
| Vector | FAISS over GraphCodeBERT embeddings | – |
| Relational | SQLite (documents, facts, code, bug patterns) | – |
| Web / documents | BM25 over local documents | Wikipedia search + extracts, DuckDuckGo instant answers |
| Knowledge graph | G_t (in-memory or Neo4j), 4-hop traversal | Wikidata statements with validity qualifiers |

Entities are linked through Wikipedia search plus the question's own phrases, which also handles lower-case questions. Wikidata statements carry start and end dates, so current facts are marked as such and ended ones are kept out of "current" answers. For example, "Prime Minister of India — officeholder: Narendra Modi (since 2014-05-26; current)".

Every live fact also passes the validated KG update of Sec. III-D (entity alignment, provenance, conflict detection with validity windows, reliability) and becomes part of G_t+1. All external calls are cached, back off on HTTP 429, and fail soft, so retrieval falls back to local sources when offline.

## Latency and the fast path

On this CPU-only laptop (i5-13420H, 16 GB, no GPU), one CodeLlama-13B call takes about 10 s even for a 100-token prompt. A question in the full pipeline needs about 10 LLM calls, roughly 4–6 minutes. The manuscript's ~980 ms is a GPU-class figure, and the manuscript itself notes that latency depends on hardware, implementation and batching.

To answer within ~1 s on this hardware, factoid questions (who/what/which/when/where/how many) first take a **fast path** ([backend/orchestrator/fast_path.py](backend/orchestrator/fast_path.py)):

1. Algorithm 1, unchanged: x_Q, U_pre, parallel retrieval, Sync, x_E, Fuse → K*, U_post, π_post.
2. Answer generation: an extractive reader (`deepset/tinyroberta-squad2`, int8) extracts the answer span from K* instead of CodeLlama. Bridge passages handle two-hop questions.
3. Algorithm 2, with the same formulas: the answer claim gets P_E and P_C from DeBERTa NLI (Eq. 15), S_KG from G_t, and S_CoVe by independently re-answering from the evidence *without* the answer's source. Then Status, s(c), V, R, r, ĉ, T, band and the acceptance test Eq. 24 with the guardrail Π_G.
4. **Only an accepted answer is returned.** Anything else escalates to CodeLlama (the 30 s budgeted pipeline below, or the full pipeline when `latency_budget.enabled` is false), with the same acceptance test, so the fast path never lowers the acceptance bar.

Accepted answers are also kept in a **verified-answer cache** (24 h; 1 h for "current/latest" questions), so a repeated question is answered in milliseconds and labelled "from verified cache".

### The 30-second response budget

Questions the fast path does not accept, and questions that are not factoids (yes/no, why/how, code), go to the **budgeted pipeline** ([backend/orchestrator/budget_path.py](backend/orchestrator/budget_path.py), config `latency_budget`). Every answer is returned within `latency_budget.seconds` (30 s):

1. Algorithm 1 as before. The fast path's retrieval is reused, so nothing is fetched twice.
2. **One** CodeLlama call with a compact prompt: the 3 evidence items that cover the question best, 200 characters each, with the answer line first. A watchdog closes the connection at the deadline, Ollama cancels the request, and whatever was generated is kept.
3. A second, independent agent gives the consensus A(O_i): the extractive reader for QA, or the DeBERTa NLI verdict on the question's statement for yes/no.
4. Algorithm 2 with the same formulas (Eqs. 15–24), without LLM calls:
   - claims are the answer claim plus the model's reason sentence;
   - S_CoVe comes from the other agent's independent answer, or from held-out evidence;
   - chained entailment through reasoning claims that are already verified;
   - the entailing premise must mention the question's named entities.
5. One targeted refinement (Eq. 25), but only if another CodeLlama call still fits, as measured on this question. Otherwise the decision is Abstain, and the draft is shown as unverified.

`latency_budget.enabled: false` restores the full pipeline (Planner, 3 CoT samples or ToT, Critic, LLM decomposition and CoVe, up to 3 refinements). The evaluation scripts always run the full pipeline.

Why one call: measured on this laptop (i5-13420H, no GPU), CodeLlama-13B Q4 reads **~17–20 prompt tokens/s** and writes **~6 tokens/s**. A 535-token prompt alone takes 31 s, and the full pipeline makes 10–25 calls. `llm.ollama_num_thread: 12` is the fastest setting measured (4 threads: ~13 tok/s). The server loads CodeLlama at start-up (a cold load costs 15–30 s) and keeps it loaded while it runs.

End-to-end times and decisions on 3 Dec 2026 (client side, through `/api/ask`, laptop awake and plugged in, questions not in the answer cache). "Correct" compares the answer with the known answer:

| Question | Type | Time | Decision | Answer |
|---|---|---|---|---|
| Who painted the Sistine Chapel ceiling? | factoid (fast path) | 2.6 s | Accept | Michelangelo ✓ |
| What is the capital of the country where the Eiffel Tower is located? | multi-hop (fast path) | 1.8 s | Accept | Paris ✓ |
| Who wrote the play Hamlet? | factoid | 14.2 s | Accept | William Shakespeare ✓ |
| What is the chemical symbol for gold? | factoid | 26.7 s | Abstain | Au ✓ (not verified) |
| Who invented the light bulb? | factoid | 26.3 s | Abstain | Thomas Edison (the retrieved page doesn't say it) |
| Who directed the film in which Leonardo DiCaprio played Dom Cobb? | multi-hop | 22.2 s | Abstain | James Cameron ✗ (correctly rejected) |
| Is the Sun a star? | yes/no | 14.0 s | Accept | yes ✓ |
| Can penguins fly? / Is Tokyo the capital of Japan? / Is Paris the capital of Germany? | yes/no | 18–23 s | Abstain | correct drafts, not verified |
| Did Aristotle use a laptop? | yes/no | 22.5 s | Abstain | no ✓ (not verified) |
| Why do we have seasons on Earth? | why/how | 25.6 s | Accept | axial tilt ✓ |
| How does a vaccine work? | why/how | 25.7 s | Abstain | correct draft, not verified |
| Why is the sky blue? | why/how | 20.8 s | Abstain | wrong draft, correctly rejected |
| 3 bug fixes (`is_positive`, `last_item`, `average`) | code repair | 12–15 s | Accept | all correct ✓ |
| 2 functions (`count_words`, `max_of_three`) + `square_all` | code generation | 7–15 s | Accept | all correct ✓ |
| Is the Eiffel Tower located in Berlin? (full pipeline, before) | yes/no | 341.7 s | Accept | no ✓ |

All 20 questions finished within 30 s (slowest 26.7 s). 11 were accepted, and none of the accepted answers is wrong. The two wrong drafts (James Cameron, sky) were rejected.

Acceptance is still decided by Eq. 24 with the manuscript thresholds. Correct drafts that are not accepted mostly have S_KG = 0: the knowledge graph has no edge for the fact, and Eq. 17 with α = 0.30 then caps s(c) at 0.30·S_CoVe + 0.40·P_E ≤ 0.70 = τ_V. For example, "Can penguins fly?" gets P_E = 1.00 and S_CoVe = 1.00 but V = 0.699. Within 30 s there is rarely time for a refinement that could add evidence.

What the audit fixed for acceptance (all within the same formulas and thresholds):
- Wikidata property matching and S_KG use word stems ("discovered" ~ "discoverer or inventor", "penguins" ~ "penguin").
- A negated claim with a different value ("Paris is **not** the capital of Germany") no longer counts as a KG contradiction.
- The model's reason sentence must be complete. Fragments cut by the token cap, and "as stated in evidence [n]" wrappers, are not verified as claims.
- Why/how questions search Wikipedia with the whole question ("Why is the sky blue" → *Diffuse sky radiation*, not the album *Sky Blue Sky*), get longer evidence excerpts, and may give a one-sentence answer.
- Code tasks: CodeLlama's reply is started with the code fence (Ollama raw mode), so it writes the program instead of explaining it first. The repair prompt shows the program before the bug-pattern example.
- The prompt's 3 evidence items are the ones that cover the question best, so a decoy (Titanic for "Dom Cobb") does not crowd out the answer.
- A wh-answer's entailing premise must mention the question's named entities.

**Laptop sleep:** on battery, Windows Modern Standby pauses every process, Ollama included, while the screen is off. A question asked just before standby finishes only after wake-up. For timing runs, keep the laptop plugged in and awake.

Every response reports its measured L_par (Eq. 38) and L_total (Eq. 39). L_total includes a failed fast-path attempt (`L_fast_attempt`). Benchmark runs (`scripts/run_experiments.py`) use the manuscript pipeline unless `--fast-path` is given.

## Verification, exactly as in Algorithm 2

For each atomic claim c_j:

1. A verification question q_j^v = Γ_v(c_j) is generated. For the answer claim, it is the original question (factored re-answering).
2. E_j^v = R(q_j^v) is retrieved and combined with the fused evidence most related to the claim.
3. P_E and P_C (Eq. 15) come from the DeBERTa cross-encoder over title-tagged premises: each document whole, the best sentences, and a greedy cover of the claim's entities for multi-hop claims. A claim is entailed if some premise entails it; otherwise it is contradicted if some on-topic premise contradicts it.
4. S_CoVe is the NLI entailment of the claim by the independent answer to q_j^v. S_KG is KG path support, and I_contra is the KG or NLI contradiction indicator.
5. Status comes from Eq. (16) and s(c) from Eq. (17); V, R, r, ĉ, the band and Accept follow Eqs. (18)–(24).

Platt (a, b) are fitted on the validation split by `scripts/run_experiments.py --calibrate-only`. Until that has been run with CodeLlama, the configured defaults a = 7, b = −3.6 are used. Fits with a non-positive slope or a single outcome class are rejected.

The REST API (`/api/query`, `/api/experiments/*`, `/api/kg/*`, `/api/offline/run`) remains available for the evaluation scripts and for programmatic use.

`python run.py --llm simulated --port 8001` starts a no-model demo server.

## Deployment (Hugging Face Spaces + Vercel, free)

| Part | Where | Files |
|---|---|---|
| API (FastAPI, GraphCodeBERT, DeBERTa NLI, reader, FAISS) | Hugging Face Space, Docker SDK, free CPU basic | `Dockerfile`, front matter of this README |
| Chat page (static) | Vercel, Root Directory `frontend`, no build step | `frontend/vercel.json`, `frontend/js/config.js` |
| CodeLlama-13B (Ollama) | this laptop, exposed with ngrok and a password, reached at `OLLAMA_URL` | `deploy/ollama-ngrok.example.yml` |

1. On the Ollama machine: install ngrok (3.30 or newer) and sign in (`ngrok config add-authtoken …`), copy
   `deploy/ollama-ngrok.example.yml` to `deploy/ollama-ngrok.yml`, set a long password, and run
   `ngrok http 11434 --traffic-policy-file deploy/ollama-ngrok.yml`. Keep the machine plugged in and awake
   (Windows Modern Standby pauses Ollama on battery).
2. Create a Docker Space and upload the project to it (`huggingface_hub.upload_folder`, which stores the
   SQLite caches with LFS). In the Space's Settings → Variables and secrets, add the secret `OLLAMA_URL` =
   `https://impkr:<password>@<your-dev-domain>.ngrok-free.dev`.
3. Put the Space URL in `frontend/js/config.js` (`window.IMPKR_API = 'https://<user>-<space>.hf.space'`), commit.
4. Vercel → Add New Project → the GitHub repository, Root Directory `frontend`, Framework preset "Other".

`render.yaml` is kept for a paid Render plan (≥ 2 GB RAM); Render's free 512 MB plan cannot hold the models.
Without a reachable CodeLlama the API reports the error on `/api/status`; `IMPKR_LLM=simulated` runs the offline simulator instead (demo only, not the paper's model).
