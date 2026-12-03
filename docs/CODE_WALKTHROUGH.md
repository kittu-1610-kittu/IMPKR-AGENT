# IMPKR-AGENT: code walkthrough for a review

This guide tells you which code to show, in what order, what each part does, and why it is there. Every section points to the exact function, so you can open the file and walk through it.

**The one-sentence summary to start with:**
A question goes through **Algorithm 1** (understand it, retrieve from four sources in parallel, fuse the evidence, choose CoT or ToT and the agents, generate candidate answers). Then **Algorithm 2** splits the best candidate into atomic claims, verifies each claim, calibrates a trust score, and accepts, refines or abstains.

---

## 1. Map: paper → code

```
Query
  │  1. Query analysis & routing ............ orchestrator/routing.py      (Eqs. 2–5)
  ▼
  2. Parallel heterogeneous retrieval ....... retrieval/parallel.py        (Eq. 9, 38)
       vector (FAISS) ....................... retrieval/vector_faiss.py
       relational (SQL) ..................... retrieval/relational_sql.py
       web (Wikipedia, DuckDuckGo) .......... retrieval/web_search.py, retrieval/external.py
       knowledge graph (G_t + Wikidata) ..... retrieval/kg_neo4j.py, retrieval/external.py
  ▼
  3. Evidence sync & fusion → K* ........... retrieval/fusion.py          (Eqs. 6, 10, 11)
  ▼
  4. Adaptive orchestration (CoT/ToT) ...... orchestrator/routing.py      (Eqs. 7, 8, Table III)
  ▼
  5. Multi-agent reasoning .................. agents/agents.py, reasoning/engine.py (Eqs. 13–14)
  ▼
  6. Claim-level verification ............... verification/claim_verifier.py, verification/nli.py (Eqs. 15–19)
  ▼
  7. Confidence calibration ................. calibration/platt.py          (Eqs. 20–22)
  ▼
  8. Response control / refinement .......... control/response_control.py, orchestrator._algorithm2 (Eqs. 23–25)

All equations as pure functions ............ core/formulas.py               (Eqs. 1–44)
The conductor that runs 1–8 ................ orchestrator/orchestrator.py   (Algorithms 1 and 2)
```

Show this map first. It proves the implementation is organised exactly like Fig. 1.

---

## 2. The code to explain, in this order

### ① `orchestrator/orchestrator.py`: the heart (Algorithms 1 and 2)

**Show:** [`IMPKRAgent._run`](../backend/orchestrator/orchestrator.py#L101) and [`IMPKRAgent._algorithm2`](../backend/orchestrator/orchestrator.py#L283).

**What it does.** It runs one question end to end. The code is annotated with the algorithm line numbers, so your guide can read it side by side with the paper:

| Paper | Code (orchestrator.py) |
|---|---|
| Alg. 1, lines 1–3: x_Q, U_pre, (A₀, M₀) | L107 |
| Alg. 1, lines 4–7: parallel retrieval, Sync, x_E, Fuse | L118 |
| Alg. 1, lines 8–14: U_post, π_post, CoT/ToT | L142 |
| Alg. 1, lines 15–16: candidates Oᵢ | L164 |
| Alg. 1, line 17: B ← B ∪ {K*, O, A₁, M₁} | L180 |
| Alg. 2, line 2: select Oᵢ | L293 |
| Alg. 2, lines 3–8: verify every claim | L301 |
| Alg. 2, lines 9–10: V, ĉ, R, G → B | L304–308 |
| Alg. 2, lines 11–12: accept | L319 |
| Alg. 2, lines 14–17: C_fail, Γ_r, re-retrieve, regenerate | L327–362 |
| Alg. 2, line 20: abstain | L379 |

**Why it is designed this way.** One class owns the control flow, and every step is delegated to a specialised module. That keeps the algorithm readable and makes each component replaceable for ablations. The `Ablation` switches at the top of the file (Fixed CoT, Fixed ToT, no verification, and so on) are what produce Tables X and XI.

**Say:** "This file is Algorithms 1 and 2. Everything else is a component that this file calls."

---

### ② `orchestrator/routing.py`: deciding how hard to think (Eqs. 2–8, Table III)

**Show:** [`query_features`](../backend/orchestrator/routing.py#L36), [`Router.pi_pre`](../backend/orchestrator/routing.py#L92) and [`Router.pi_post`](../backend/orchestrator/routing.py#L100).

**What it does.**
- `query_features` turns the question into x_Q = [complexity, type, hops, modality, unknown-entity share] (Eq. 2).
- U_pre = σ(λᵀx_Q) (Eq. 3) picks the initial agents and mode (Eq. 5).
- After retrieval, x_E = [disagreement, KG uncertainty, evidence quality, conflict] (Eq. 6) gives U_post (Eq. 7).
- `pi_post` applies Table III row by row:
  - low uncertainty → CoT;
  - high uncertainty → ToT + Critic + Verifier;
  - cross-source conflict → ToT + Contradiction Analyzer + Verifier;
  - low quality → claim-specific retriever.

**Why.** It saves compute on easy questions and spends it on hard ones. That is the paper's "uncertainty-conditioned reasoning" contribution, and Table X measures it.

---

### ③ `retrieval/parallel.py`: four sources at the same time (Eq. 38)

**Show:** [`HeterogeneousRetriever.retrieve`](../backend/retrieval/parallel.py#L163), and [`r_kg`](../backend/retrieval/parallel.py#L123) as an example branch.

**What it does.** It submits the four branches (`r_vector`, `r_relational`, `r_web`, `r_kg`) to a thread pool, so they run concurrently. Their timings give L_par = max(L_FAISS, L_SQL, L_Web, L_KG) + L_sync (Eq. 38). It then calls `synchronize` → `evidence_features` → `fuse` (Algorithm 1, lines 5–7).

**Local plus live knowledge.**
- **Vector:** FAISS `IndexFlatIP` over normalised GraphCodeBERT embeddings, so the inner product equals cosine similarity (Eq. 9). See [`vector_faiss.py`](../backend/retrieval/vector_faiss.py).
- **Relational:** SQLite with full-text search (BM25).
- **Web:** live Wikipedia plus DuckDuckGo ([`web_search.py`](../backend/retrieval/web_search.py#L94), [`external.py`](../backend/retrieval/external.py)).
- **KG:** the local graph G_t plus live Wikidata facts with start and end dates ([`ExternalKnowledge.facts`](../backend/retrieval/external.py#L223)). This is how "who is the current prime minister" gets a current answer.

**Why.** Sequential retrieval adds the latencies of the sources; parallel retrieval takes only the slowest one (Table IX). Several source types also raise source diversity (Eq. 42).

---

### ④ `retrieval/fusion.py`: turning many results into K* (Eqs. 6, 10, 11)

**Show:** [`synchronize`](../backend/retrieval/fusion.py#L40), [`evidence_features`](../backend/retrieval/fusion.py#L64) and [`fuse`](../backend/retrieval/fusion.py#L114).

**What it does.**
- `synchronize`: deduplication, normalisation, entity alignment to KG entities, and provenance.
- `evidence_features`: computes x_E. D_E is disagreement between sources; X_E is cross-source conflict, flagged when items share a topic but give different years, or one negates the other.
- `fuse`:
  - scores each item S_i = αRel + βConf + γDiv + δCons + ηFresh (Eq. 10) and turns the scores into softmax weights w_i (Eq. 11);
  - this is **Fuse(K⁺; x_E)**: it keeps more evidence when sources disagree, and keeps **both sides of a conflict** with provenance, as Sec. III-C requires.

**Why.** Different retrievers give scores on different scales (BM25, cosine, KG paths). [`normalize_relevance`](../backend/retrieval/fusion.py#L107) puts them on one scale using question coverage. Without it, irrelevant but confident items crowded out the answer. That was the Devprayag bug.

---

### ⑤ `agents/agents.py` + `core/blackboard.py`: the multi-agent layer

**Show:** the agent classes ([`Planner`](../backend/agents/agents.py#L64), [`Retriever`](../backend/agents/agents.py#L79), [`Reasoner`](../backend/agents/agents.py#L96), [`Validator`](../backend/agents/agents.py#L120), [`Critic`](../backend/agents/agents.py#L153), [`ContradictionAnalyzer`](../backend/agents/agents.py#L177), [`Verifier`](../backend/agents/agents.py#L200)) and [`Blackboard`](../backend/core/blackboard.py#L13).

**What it does.**
- **Base agents (Table II):** Planner, Retriever, Reasoner, Validator.
- **Conditional agents (Table II):** Critic, Contradiction Analyzer, Verifier, activated only by `pi_post`.
- **The blackboard:** agents don't call each other; they read and write the shared blackboard B (evidence, candidates, claims, verification state).
- **Agreement:** the Validator computes agent agreement A(Oᵢ), which feeds Eq. 20. Agreement is semantic: "Christopher Nolan" and "Nolan" count as the same answer.

**Why.** The blackboard decouples the agents, so any agent can be switched on or off by the router or by an ablation. Every write is also an event, and those events are what the live "Process" view shows.

---

### ⑥ `reasoning/engine.py`: CoT and ToT (Eqs. 13–14)

**Show:** [`ReasoningEngine.cot`](../backend/reasoning/engine.py#L58) and [`ReasoningEngine.tot`](../backend/reasoning/engine.py#L80).

**What it does.**
- **CoT:** samples n evidence-grounded reasoning chains, using the prompts in [`prompts.py`](../backend/reasoning/prompts.py).
- **ToT:** expands b thought branches per level for d levels (Eq. 13). Each branch is scored S = λ_s·Sup + λ_c·Cons (Eq. 14), where Sup is support by weighted evidence and Cons is consistency with the parent step without contradiction. The weakest branches are pruned.

**Why.** CoT is cheap and good for routine questions; ToT explores alternatives for uncertain or multi-hop questions. The router picks between them.

---

### ⑦ `verification/claim_verifier.py` + `verification/nli.py`: claim checking (Eqs. 15–19)

This is the part that reduces hallucination, so it is the most important to explain.

**Show:** [`ClaimVerifier.verify_claim`](../backend/verification/claim_verifier.py#L146), [`verification_question`](../backend/verification/claim_verifier.py#L114) and [`NLIScorer.score`](../backend/verification/nli.py#L169).

**What it does for each atomic claim c_j (Algorithm 2, lines 3–8):**

1. **Decompose (Γ):** CodeLlama splits the answer into atomic claims ([`decompose`](../backend/verification/claim_verifier.py#L37)). Citation markers and statements about "the evidence" are removed.
2. **Verification question (Γ_v):** a *cloze* question hides the claim's key value ("Devprayag is a town in Uttarakhand, ___"). For the final answer, the question is the original question itself.
3. **Claim evidence:** E_j^v = R(q_j^v), ranked by relevance.
4. **NLI (Eq. 15):** the DeBERTa cross-encoder gives P_E and P_C over title-tagged premises: whole documents, best sentences, and a set-cover premise for multi-hop claims ([`premises`](../backend/verification/nli.py#L121)).
5. **Status (Eq. 16):** E if P_E ≥ 0.7 and P_E > P_C; C if P_C ≥ 0.7 and P_C > P_E; otherwise U.
6. **CoVe:** the blank is filled *independently* (the model never sees the claimed value) and compared with the claim, giving S_CoVe. S_KG is knowledge-graph path support.
7. **Support (Eq. 17):** s(c) = clip(αS_KG + βS_CoVe + γP_E − δI_contra).

Then V = mean s(c) (Eq. 18) and R = share of C or U claims (Eq. 19).

**Why.** The LLM is never trusted on its own: each fact must be supported by retrieved evidence, a knowledge-graph path and an independent re-derivation.

---

### ⑧ `calibration/platt.py` + `control/response_control.py`: trust and the decision (Eqs. 20–24)

**Show:** [`ResponseController.assess`](../backend/control/response_control.py#L69), [`guardrail`](../backend/control/response_control.py#L19) and [`PlattScaler.fit_ab`](../backend/calibration/platt.py#L49).

**What it does.**
- **r = w₁V + w₂A + w₃M** (Eq. 20): combines verification, agent agreement and model confidence. M is the CodeLlama token probability.
- **ĉ = σ(a·r + b)** (Eq. 21): Platt scaling. (a, b) are fitted on the validation split by Newton-Raphson logistic regression, and the trust score is T = ĉ (Eq. 22).
- **Band (Eq. 23):** High, Intermediate or Low confidence.
- **Accept (Eq. 24):** accept only if V ≥ τ_V, ĉ ≥ τ_ĉ, R ≤ τ_R and Π_G = 1.
- **Guardrail Π_G:** checks format and safety, and that the **answer claim is entailed and independently re-derived**. This rule was added after we found that NLI alone can wrongly entail a near-miss answer.
- **Claim confidence:** each claim also gets its own calibrated confidence (Fig. 1, step 7).

**Why.** Raw model confidence is badly calibrated. Platt scaling turns the combined reliability into a probability that matches observed correctness, which is what ECE (Eq. 32) and the Brier score (Eq. 33) measure.

---

### ⑨ `core/formulas.py`: every equation as a function

**Show:** the file top to bottom. Each function is named after its equation and cites it in its docstring, for example:
- [`claim_status`](../backend/core/formulas.py#L76): Eq. 16
- [`claim_support`](../backend/core/formulas.py#L89): Eq. 17
- [`accept`](../backend/core/formulas.py#L132): Eq. 24
- [`hallucination_rate`](../backend/core/formulas.py#L165): Eq. 27
- [`expected_calibration_error`](../backend/core/formulas.py#L186): Eq. 32
- [`ci95`](../backend/core/formulas.py#L294): Eq. 44

**Why.** One place, pure functions, no side effects. They are unit-tested in [`tests/test_formulas.py`](../tests/test_formulas.py), and [`tests/test_pipeline.py`](../tests/test_pipeline.py) checks that the values the system reports equal these formulas recomputed independently.

---

### ⑩ `retrieval/kg_neo4j.py`: the knowledge graph G_t (Eq. 12, Sec. III-D)

**Show:** [`KnowledgeGraph.update`](../backend/retrieval/kg_neo4j.py#L210) and [`support`](../backend/retrieval/kg_neo4j.py#L294).

**What it does.**
- **Storage:** facts are g = (e_s, r, e_o, t_s, t_e, ρ), with a validity interval and a reliability score (Eq. 12), stored in Neo4j (driver 6.2.0) or in an in-memory mirror with the same interface.
- **Validated update:** `update` turns G_t into G_t+1 in four steps:
  1. entity alignment;
  2. provenance validation;
  3. reliability assessment (ρ ≥ 0.5);
  4. conflict detection on single-valued relations whose validity windows overlap.
  Rejected facts are quarantined. Live Wikidata facts pass through this same check.
- **Traversal:** bounded to 4 hops and 12 nodes per step (Table V).

---

### ⑪ `api/server.py` + `frontend/`: running it as an application

**Show:** [`_start_job`](../backend/api/server.py#L224) and [`_job_stream`](../backend/api/server.py#L264).

**What it does.**
- **Jobs:** each question is a server-side job that runs to completion even if the browser disconnects.
- **Streaming:** events are streamed to the browser with numbered IDs and a 10-second heartbeat. On a dropped connection the page resumes from the last event, so no answer is lost.
- **Chat view:** shows the reply according to the decision: Verified, Verified after refinement, or Not verified.
- **Process view:** replays the live events step by step, with every metric labelled with its equation number.

---

### Supporting modules (mention briefly)

| File | Role |
|---|---|
| [`llm/ollama_backend.py`](../backend/llm/ollama_backend.py) | CodeLlama-13B-Instruct via Ollama: T = 0.2, top-p = 0.95, token streaming, log-probabilities for M(Oᵢ) |
| [`embeddings.py`](../backend/embeddings.py) | GraphCodeBERT encoder (mean pooling, L2-normalised) |
| [`execution/sandbox.py`](../backend/execution/sandbox.py) | Runs generated code against tests in an isolated subprocess, for Pass@1 and code claims |
| [`datasets/loaders.py`](../backend/datasets/loaders.py) | HotpotQA, StrategyQA, HumanEval, MBPP, Defects4J, QuixBugs; validation/test split |
| [`baselines/baselines.py`](../backend/baselines/baselines.py) | The 11 baselines, re-implemented under the same protocol |
| [`evaluation/metrics.py`](../backend/evaluation/metrics.py), [`runner.py`](../backend/evaluation/runner.py) | Eqs. 26–44, 5 seeds, Tables VII–XI, ablations, threshold sensitivity |
| [`offline/maintenance.py`](../backend/offline/maintenance.py) | Fig. 2: quality assessment, index and KG updates, versioning, feedback, monitoring |

---

## 3. Walk through one real example

Use the Devprayag question. It shows the whole loop, including how a failure was caught.

> **Q:** "which two rivers meet at devprayag"

1. **Step 1:** moderate uncertainty, so the Planner runs.
2. **Step 2:** retrieval finds Wikipedia "Devprayag: …where Alaknanda meets the Bhagirathi river and both rivers thereafter flow on as the Ganges", plus Wikidata facts. All four sources run in parallel in about 4 s.
3. **Step 3:** fusion ranks that passage in the top 3 of K*.
4. **Steps 4–5:** CoT with 4 agents. CodeLlama answers "Alaknanda River and Bhagirathi River" in all candidates, so agreement A = 1.
5. **Step 6:** 4 claims, all entailed. The cloze check "Devprayag is a town in Uttarakhand, ___" is filled with "India", so S_CoVe = 1. An independent re-answer of the question gives the same pair. V = 0.741, R = 0.
6. **Steps 7–8:** ĉ is high, Π_G passes, so the answer is **accepted** on the first pass.

**What an earlier version did, and why the design matters:** before the retrieval fix, CodeLlama answered "Ganges and Alaknanda". NLI wrongly entailed it, but the independent re-answer disagreed. That case is why the guardrail now requires independent confirmation: without it the system accepts a wrong answer, and with it the system refines or abstains instead.

---

## 4. Questions your guide is likely to ask

**Why CodeLlama-13B-Instruct?** It is the paper's backbone (Table V). One frozen model for every agent isolates the effect of retrieval, orchestration and verification from model size.

**Why FAISS with cosine similarity?** It does exact nearest-neighbour search over normalised embeddings, so the inner product equals cosine similarity (Eq. 9), and it is fast on CPU (faiss-cpu 1.14.2).

**Why GraphCodeBERT for embeddings?** The paper uses it because the same index serves both text and code (HumanEval, MBPP, program repair).

**Why a separate NLI model (DeBERTa)?** Checking claims with the same LLM that wrote them is circular. A trained entailment model gives P_E and P_C (Eq. 15) independently.

**Why Platt scaling?** It turns the raw reliability r into a calibrated probability using only two fitted parameters, which works with small validation sets (Eq. 21).

**What happens when the evidence is not enough?** The system refines up to I_max = 3 times with new, targeted retrieval (Eq. 25), then abstains (Algorithm 2, line 20). Abstaining is counted as not correct but also not hallucinated.

**How do you get current information?** The web and KG branches query live Wikipedia and Wikidata. Wikidata facts carry start and end dates, so "current" holders are identified, and every new fact is validated before it enters the knowledge graph.

**Is the latency 980 ms like the paper?** For factoid questions, yes, through the fast path ([fast_path.py](../backend/orchestrator/fast_path.py)). On this laptop with no GPU, one CodeLlama-13B call takes about 10 s, so no answer that needs CodeLlama can arrive in 980 ms. The fast path keeps retrieval, fusion, routing, claim verification, Platt calibration and the Eq. 24 acceptance test exactly as they are. Only the answer generator changes: a small extractive reader takes the answer span directly from the evidence. If the answer passes the acceptance test it is returned, in about 0.5–1 s when the live evidence is cached. If it does not, the question goes to CodeLlama, so speed never lowers the acceptance bar. Repeated questions come from a verified-answer cache in milliseconds. The paper itself says latency depends on hardware.

**And questions that need CodeLlama?** They are answered within 30 s by the budgeted pipeline ([budget_path.py](../backend/orchestrator/budget_path.py)). On this CPU, CodeLlama-13B reads only about 20 prompt tokens per second, so the old pipeline's 10–25 calls took 4–6 minutes (342 s for one yes/no question). The budgeted pipeline makes one compact CodeLlama call and stops it at the deadline. A second independent agent (the reader, or an NLI judge for yes/no) provides the consensus. Verification uses Eqs. 15–24 without extra LLM calls. In the audit, 20 questions of every type (factoid, multi-hop, yes/no, why/how, code generation, repair) all finished within 30 s, the slowest in 26.7 s. 11 were accepted, none of them wrong. Most correct drafts that are not accepted have no knowledge-graph support (S_KG = 0), which caps s(c) at τ_V = 0.70. The full pipeline stays available (`latency_budget.enabled: false`) and is what the experiment scripts run.

**How was it tested?** 26 automated tests cover:
- every equation;
- that the pipeline's reported metrics match the formulas;
- Algorithm 1 line 17 and the Algorithm 2 loop;
- conflict retention in fusion;
- resumable jobs.

There was also a small real-model evaluation (1 item per benchmark, seed 42): 5 of 6 correct, 0% hallucination, mean trust 0.91. That is too small to compare with Table VII.

---

## 5. What differs from the manuscript (be upfront about this)

| Item | Implementation | Reason |
|---|---|---|
| Latency | Factoid questions: fast path, ~0.5–1 s with cached evidence (1.5–5 s on a first live lookup). Other questions: budgeted CodeLlama pipeline, ≤ 30 s (one compact call, LLM-free verification). Repeats: verified-answer cache, milliseconds | No GPU: CodeLlama-13B reads ~20 prompt tok/s on this CPU, so the full pipeline takes 4–6 min |
| Budgeted pipeline | 1 CodeLlama call plus an independent reader or NLI judge; claims checked with Eqs. 15–24 by NLI, KG and held-out evidence; refinement only if it fits in the time left | Answers within 30 s; the full pipeline (`latency_budget.enabled: false`) is used for the experiments |
| Answer generator on the fast path | Extractive reader (tinyroberta-squad2, int8) instead of CodeLlama; verification and acceptance unchanged | Only way to answer within ~1 s on CPU; unaccepted answers escalate to CodeLlama |
| S_CoVe on the fast path | Independent re-reading of the evidence without the answer's source | The reader is deterministic, so re-asking the same passages would prove nothing |
| Platt (a, b) | Config defaults (a = 7, b = −3.6) until fitted on CodeLlama validation runs | A fit takes hours on CPU; it runs with `scripts/run_experiments.py --calibrate-only` |
| α, β, γ, δ, λ, μ weights and τ_U | Set in `config/config.yaml`, not given numerically in the paper | The paper says "validation-selected" |
| Fusion softmax | Uses a temperature (0.1) | S_i lies in [0, 1], so a plain softmax gives almost uniform weights |
| Guardrail Π_G | Also requires the answer to be independently re-derived (CoVe) | NLI alone accepted a near-miss answer |
| Γ_v (verification question) | Cloze question that hides the claim's key value | Free-form LLM questions were often off-target |
| External sources | Wikipedia, Wikidata and DuckDuckGo added to the web and KG branches | Needed for current knowledge |
| Neo4j | Used when a server and `NEO4J_PASSWORD` are configured; otherwise an in-memory graph with the same interface | No Neo4j server on this machine |
| Datasets | Small bundled samples; full benchmarks via `scripts/download_datasets.py` | Offline-first |

---

## 6. How to demonstrate it

```powershell
cd "D:\Hari Krishna\IMPKR-Agent"
.\.venv\Scripts\python.exe run.py        # open http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m pytest tests -q
```

Ask a question in **Chat**, then open **Process** and walk through the eight steps live while it runs. Each step's *Details* shows the numbers with their equation references.
