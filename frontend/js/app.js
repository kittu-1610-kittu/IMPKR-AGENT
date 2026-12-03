/* IMPKR-AGENT chat + live process tracking. */
// API base: '' when the server also serves this page; the backend URL when the page is hosted elsewhere (Vercel)
const API = String(window.IMPKR_API || '').replace(/\/+$/, '');
// ngrok's free plan answers browser requests with a warning page unless this header is sent
const HDR = { 'ngrok-skip-browser-warning': '1' };
const apiFetch = (path, opts = {}) => fetch(API + path, { ...opts, headers: { ...HDR, ...(opts.headers || {}) } });

/* Server-sent events read with fetch: unlike EventSource, fetch can send the header above.
   Calls on.message({lastEventId, data}), on.end() for the server's 'end' event, on.error() when the
   connection fails or closes early. Returns {close}. */
function streamEvents(url, on) {
  const ctl = new AbortController();
  (async () => {
    try {
      const r = await fetch(url, { headers: { ...HDR, Accept: 'text/event-stream' }, cache: 'no-store', signal: ctl.signal });
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
      const rd = r.body.getReader(), dec = new TextDecoder();
      let buf = '';
      for (;;) {
        const { value, done } = await rd.read();
        if (done) break;
        buf = (buf + dec.decode(value, { stream: true })).replace(/\r\n?/g, '\n');
        let k;
        while ((k = buf.indexOf('\n\n')) >= 0) {
          const block = buf.slice(0, k); buf = buf.slice(k + 2);
          let id = null, type = 'message';
          const data = [];
          for (const line of block.split('\n')) {
            if (!line || line.startsWith(':')) continue;                 // heartbeat comment
            const c = line.indexOf(':');
            const field = c < 0 ? line : line.slice(0, c);
            let v = c < 0 ? '' : line.slice(c + 1);
            if (v.startsWith(' ')) v = v.slice(1);
            if (field === 'id') id = v; else if (field === 'event') type = v; else if (field === 'data') data.push(v);
          }
          if (!data.length) continue;
          if (type === 'end') { ctl.abort(); on.end(); return; }
          on.message({ lastEventId: id ?? '', data: data.join('\n') });
        }
      }
      on.error();                                                        // closed before the 'end' event
    } catch (e) { if (!ctl.signal.aborted) on.error(); }
  })();
  return { close: () => ctl.abort() };
}
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const pct = x => `${Math.round((+x || 0) * 100)}%`;
const n3 = x => (x === null || x === undefined || Number.isNaN(+x)) ? '–' : (+x).toFixed(3);
const n2 = x => (+x || 0).toFixed(2);
const secs = ms => (+ms || 0) < 1000 ? `${Math.round(+ms || 0)} ms` : `${((+ms || 0) / 1000).toFixed(1)} s`;

const STEPS = [
  ['Understanding the question', 'Query features x_Q and pre-retrieval uncertainty U_pre'],
  ['Searching four sources in parallel', 'Vector index, SQL database, Web and knowledge graph at the same time'],
  ['Combining the evidence', 'Synchronisation and fusion into K*'],
  ['Choosing how to reason', 'Post-retrieval uncertainty U_post decides CoT or ToT and which agents'],
  ['Reasoning with multiple agents', 'Agents draft candidate answers from the evidence'],
  ['Checking every claim', 'Atomic claims verified with the knowledge graph, CoVe and NLI'],
  ['Calibrating confidence', 'Platt-calibrated trust from verification, agreement and model confidence'],
  ['Deciding: accept, refine or abstain', 'Acceptance test, targeted refinement, or abstention'],
];
const SRC = { vector: 'Vector', relational: 'SQL', web: 'Web', kg: 'Graph' };
const KIND = { plan: 'planning sub-questions', answer: 'drafting an answer', thought: 'proposing a reasoning step', critique: 'critiquing an answer',
  decompose: 'splitting the answer into claims', cove_q: 'writing a verification question', cove_a: 'answering it independently', code: 'writing code', repair: 'writing a patch' };
const STATUS = { E: 'Supported', C: 'Contradicted', U: 'Unresolved' };
const MODE = { CoT: 'chain-of-thought', ToT: 'tree-of-thoughts', Fast: 'fast evidence reading' };
function note(run, html) {
  let n = run.el.querySelector('.note');
  if (!n) { n = document.createElement('div'); n.className = 'note'; run.el.querySelector('.steps').before(n); }
  n.innerHTML = html;
}

/* ------------------------------------------------------------ views */
function show(view) {
  $('#tabChat').setAttribute('aria-selected', view === 'chat'); $('#tabProc').setAttribute('aria-selected', view === 'proc');
  $('#chatView').hidden = view !== 'chat'; $('#procView').hidden = view !== 'proc';
  if (view === 'chat') $('#q').focus();
}
$('#tabChat').onclick = () => show('chat');
$('#tabProc').onclick = () => show('proc');

/* --------------------------------------------------------- readiness */
let ready = false;
async function checkReady() {
  try {
    const s = await apiFetch('/api/status').then(r => r.json());
    ready = !!s.ready;
    $('#hint').textContent = ready ? 'Every answer is verified claim by claim before it is shown.' :
      s.error ? 'The reasoning model is not available right now.' : 'Starting up…';
    $('#hint').className = 'hint' + (s.error ? ' err' : '');
    if (ready) return syncSend();
  } catch (e) { $('#hint').textContent = 'Cannot reach the server.'; $('#hint').className = 'hint err'; }
  syncSend(); setTimeout(checkReady, 3000);
}
checkReady();

/* ------------------------------------------------------------- input */
const q = $('#q');
q.addEventListener('input', () => { q.style.height = 'auto'; q.style.height = Math.min(q.scrollHeight, 180) + 'px'; syncSend(); });
q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#composer').requestSubmit(); } });
function syncSend() { $('#send').disabled = !ready || !!active || !q.value.trim(); }
[
  'Who directed the film in which Leonardo DiCaprio played Dom Cobb?',
  'Did Aristotle use a laptop?',
  'Which river flows through the city where the Colosseum is located?',
  'In what year was the director of Inception born?',
].forEach(t => { const b = document.createElement('button'); b.type = 'button'; b.textContent = t; b.onclick = () => { q.value = t; syncSend(); $('#composer').requestSubmit(); }; $('#examples').appendChild(b); });

/* -------------------------------------------------------------- runs */
const runs = []; let active = null, cur = -1;
function selectRun(i) {
  cur = i; document.querySelectorAll('.trace').forEach((el, k) => el.classList.toggle('cur', k === i));
  document.querySelectorAll('.runnav').forEach(nav => {
    nav.querySelector('.pos').textContent = `Question ${i + 1} of ${runs.length}`;
    nav.querySelector('.prev').disabled = i <= 0; nav.querySelector('.next').disabled = i >= runs.length - 1;
  });
}
function newRun(question) {
  const i = runs.length;
  const el = document.createElement('div'); el.className = 'trace';
  el.innerHTML = `<div class="runnav"><button class="prev" type="button">‹ Previous</button><span class="pos"></span><button class="next" type="button">Next ›</button></div>
    <div class="run-head"><h2>${esc(question)}</h2><span class="state">starting…</span></div>
    <ol class="steps">${STEPS.map((s, k) => `<li class="step wait" data-k="${k}"><span class="n">${k + 1}</span><span class="time"></span><h3>${s[0]}</h3><p class="sum">${s[1]}</p><div class="slot"></div></li>`).join('')}</ol>
    <div class="metrics-host"></div>`;
  el.querySelector('.prev').onclick = () => selectRun(Math.max(0, cur - 1));
  el.querySelector('.next').onclick = () => selectRun(Math.min(runs.length - 1, cur + 1));
  $('#procRuns').appendChild(el); $('#procEmpty').hidden = true;
  const run = { i, question, el, t0: Date.now(), S: {}, live: null };
  runs.push(run); selectRun(i);
  return run;
}

/* -------------------------------------------------------------- chat */
function addUser(text) {
  $('#empty')?.remove();
  const d = document.createElement('div'); d.className = 'msg user'; d.innerHTML = `<div class="bubble">${esc(text)}</div>`;
  $('#thread').appendChild(d);
}
function addBot(run) {
  const d = document.createElement('div'); d.className = 'msg bot';
  d.innerHTML = `<div class="avatar">IM</div><div class="body"><div class="working"><span class="dots"><i></i><i></i><i></i></span><span class="what">Understanding the question…</span>
    <button class="linkbtn" type="button">Track live</button></div></div>`;
  d.querySelector('.linkbtn').onclick = () => { selectRun(run.i); show('proc'); };
  $('#thread').appendChild(d); scrollChat(); run.bot = d;
}
function scrollChat() { const t = $('#thread'); t.scrollTop = t.scrollHeight; }
function working(run, text) { const w = run.bot && run.bot.querySelector('.what'); if (w) w.textContent = text; }

/* -------------------------------------------------- process rendering */
function stepEl(run, k) { return run.el.querySelector(`.step[data-k="${k}"]`); }
function setStep(run, k, cls, summary, detail) {
  const el = stepEl(run, k); if (!el) return;
  if (cls === 'run') {
    run.el.querySelectorAll('.step.run').forEach(x => { if (x !== el) { x.classList.remove('run'); x.classList.add('done'); } });
    working(run, STEPS[k][0] + '…');
  }
  el.classList.remove('wait', 'run', 'done', 'loop'); el.classList.add(cls);
  if (summary) el.querySelector('.sum').innerHTML = summary;
  if (cls === 'done' || cls === 'loop') el.querySelector('.time').textContent = secs(Date.now() - run.t0);
  if (detail !== undefined) {
    let d = el.querySelector('details');
    if (!d) { d = document.createElement('details'); d.innerHTML = '<summary>Details</summary><div class="detail"></div>'; el.appendChild(d); }
    d.querySelector('.detail').innerHTML = detail;
  }
}
function liveStart(run, p) {
  const host = run.el.querySelector('.step.run') || stepEl(run, 4); liveEnd(run);
  const box = document.createElement('div'); box.className = 'live'; box.n = 0;
  box.innerHTML = `<div class="live-h"><span><b>${esc(p.agent)}</b> · ${esc(KIND[p.kind] || 'thinking')}</span><span class="tk">0 tokens</span></div><pre></pre>`;
  host.querySelector('.slot').replaceChildren(box); run.live = box;
  working(run, `${p.agent}: ${KIND[p.kind] || 'thinking'}…`);
}
function liveDelta(run, t) { const b = run.live; if (!b) return; const pre = b.querySelector('pre'); pre.textContent += t; pre.scrollTop = pre.scrollHeight; b.querySelector('.tk').textContent = `${++b.n} tokens`; }
function liveEnd(run) { if (run.live) { run.live.remove(); run.live = null; } }
const claimList = cs => `<ul class="claims">${cs.map(c => `<li><span class="badge ${c.status}">${STATUS[c.status]}</span><span>${esc(c.text)}
  <small>P_E ${n2(c.p_e)} · P_C ${n2(c.p_c)} · S_KG ${n2(c.s_kg)} · S_CoVe ${n2(c.s_cove)} · s(c) ${n2(c.support)}${c.c_hat ? ` · claim confidence ${pct(c.c_hat)}` : ''}</small></span></li>`).join('')}</ul>`;

function handle(run, ev) {
  const d = ev.data || {}, S = run.S;
  switch (ev.stage) {
    case 'queued': working(run, 'Waiting for the previous question to finish…'); break;
    case 'query': setStep(run, 0, 'run'); break;
    case 'routing_pre':
      setStep(run, 0, 'run', `${esc(d.condition)}: U_pre = ${n3(d.U_pre)} (Eq. 3). Initial mode ${MODE[d.M0]}.`,
        `<p>x_Q = [C_Q ${n2(d.x_Q.C_Q)}, T_Q ${n2(d.x_Q.T_Q)}, H_Q ${n2(d.x_Q.H_Q)}, T_M ${n2(d.x_Q.T_M)}, C_0 ${n2(d.x_Q.C_0)}] (Eq. 2)</p><p>A₀ = ${esc(d.A0.join(', '))} (Eq. 5)</p>`); break;
    case 'agent_message':
      if (d.agent === 'Planner') { const det = stepEl(run, 0).querySelector('.detail'); setStep(run, 0, 'run', undefined, (det ? det.innerHTML : '') + `<p>${esc(d.content.replace('Sub-goals:', 'Planner sub-questions:'))}</p>`); }
      break;
    case 'agent_start': if (d.agent === 'Retriever') { setStep(run, 0, 'done'); setStep(run, 1, 'run'); } break;
    case 'retrieval': {
      const tot = Object.values(d.per_source).reduce((a, b) => a + b, 0);
      setStep(run, 1, 'done', `${tot} items: ${Object.entries(d.per_source).map(([s, n]) => `${n} ${SRC[s]}`).join(', ')}. L_par = ${secs(d.timings.L_par)} (Eq. 38).`,
        Object.entries(d.samples).map(([s, v]) => v.length ? `<p><span class="src">${SRC[s]}</span>${esc(v.join(' · '))}</p>` : '').join(''));
      setStep(run, 2, 'run'); break;
    }
    case 'fusion':
      S.evidence = d.evidence;
      setStep(run, 2, 'done', `Kept ${d.k_star} of ${d.k_plus} items after deduplication and weighting (Eqs. 10–11).`,
        `<ul>${d.evidence.slice(0, 8).map(e => `<li><span class="src">${SRC[e.source]}</span><b>${esc(e.title)}</b> — w = ${n3(e.w)}, S = ${n3(e.S)}${e.conflict ? ' · conflicting' : ''}<br><small>${esc(e.text.slice(0, 180))}</small></li>`).join('')}</ul>`);
      setStep(run, 3, 'run'); break;
    case 'routing_post':
      S.mode = d.mode;
      setStep(run, 3, 'done', d.mode === 'Fast'
        ? `U_post = ${n3(d.U_post)} (Eq. 7); Table III routing: ${MODE[d.routed_mode]}. Trying the <b>fast path</b> first: the answer is read directly from the evidence and must pass the same checks.`
        : `${esc(d.condition)}: U_post = ${n3(d.U_post)} (Eq. 7) → <b>${MODE[d.mode]}</b> with ${d.agents.length} agents.`,
        `<p>x_E = [D_E ${n2(d.x_E.D_E)}, U_G ${n2(d.x_E.U_G)}, Q_E ${n2(d.x_E.Q_E)}, X_E ${n2(d.x_E.X_E)}] (Eq. 6)</p><p>A₁ = ${esc((d.routed_agents || d.agents).join(', '))} (Eq. 8)</p>`);
      setStep(run, 4, 'run'); break;
    case 'fast_read':
      setStep(run, 4, 'run', `Extractive reader over ${d.passages} evidence passages${d.bridges ? ` (${d.bridges} multi-hop)` : ''}: best answer <b>${esc(d.candidates[0].answer)}</b> from “${esc(d.source)}”. Agreement A = ${n3(d.A)}, reader confidence M = ${n3(d.M)}.`,
        `<ul>${d.candidates.map(c => `<li>${esc(c.answer)} <small>weight ${n3(c.mass)} · ${c.support} passage(s)</small></li>`).join('')}</ul>`); break;
    case 'escalate':
      note(run, `Fast path ${d.fast_answer ? `answer “${esc(d.fast_answer)}”` : 'found no answer'} (${secs(d.fast_ms)}) did not pass the acceptance test: ${esc(d.reasons.join('; '))}. Running the full pipeline with CodeLlama-13B.`);
      run.el.querySelectorAll('.step').forEach(s => { s.classList.remove('run', 'done', 'loop'); s.classList.add('wait'); s.querySelector('.time').textContent = ''; });
      working(run, 'Checking more deeply with the full pipeline…'); break;
    case 'cache_hit':
      note(run, `Answered from the verified-answer cache: this question was verified on ${esc(d.verified_at)} (${esc(d.original_mode === 'Fast' ? 'fast path' : 'full pipeline')}, ${secs(d.original_latency_ms)}). Every step below was completed then.`);
      run.el.querySelectorAll('.step').forEach(s => { s.classList.remove('run', 'wait'); s.classList.add('done'); }); break;
    case 'tot_tree': S.tree = d.nodes; break;
    case 'llm_start': liveStart(run, d); break;
    case 'llm_delta': liveDelta(run, d.text); break;
    case 'llm_end': liveEnd(run); break;
    case 'verification_start':
      setStep(run, 4, 'done', `Best candidate: <b>${esc(String(d.answer).split('\n')[0].slice(0, 140))}</b>`,
        S.tree ? `<p>ToT branches, S(T) = λ_s·Sup + λ_c·Cons (Eq. 14):</p><ul>${S.tree.filter(n => n.depth).map(n => `<li>${n.pruned ? '<s>' : ''}${esc(n.text)}${n.pruned ? '</s>' : ''} <small>S = ${n2(n.score)}</small></li>`).join('')}</ul>` : undefined);
      setStep(run, 5, 'run', d.t > 1 ? 'Re-checking the refined answer.' : undefined); break;
    case 'verification': {
      const k = { E: 0, C: 0, U: 0 }; d.claims.forEach(c => k[c.status]++);
      setStep(run, 5, 'done', `${d.claims.length} claims: ${k.E} supported, ${k.C} contradicted, ${k.U} unresolved. V = ${n3(d.V)} (Eq. 18), R = ${n3(d.R)} (Eq. 19).`, claimList(d.claims));
      setStep(run, 6, 'run'); break;
    }
    case 'calibration':
      setStep(run, 6, 'done', `r = ${n3(d.r)} (Eq. 20) → ĉ = σ(${n2(d.a)}·r ${d.b < 0 ? '−' : '+'} ${n2(Math.abs(d.b))}) = ${n3(d.c_hat)} (Eq. 21). Band: ${d.band} (Eq. 23).`,
        `<p>V = ${n3(d.V)}, A = ${n3(d.A)}, M = ${n3(d.M)}</p>`);
      setStep(run, 7, 'run'); break;
    case 'control':
      setStep(run, 7, 'run', d.accept ? 'Acceptance test passed (Eq. 24).' : `Acceptance test failed (Eq. 24): ${Object.entries(d.checks).filter(([, v]) => !v).map(([k]) => k.replace(/_/g, ' ')).join(', ')}.`); break;
    case 'refinement':
      setStep(run, 7, 'loop', `Refinement ${d.t}: ${d.failed_claims.length} failed claim(s) re-retrieved with Γ_r (Eq. 25); only those parts regenerated.`,
        `<ul>${d.failed_claims.map(c => `<li>${esc(c.text)} <small>(${esc(c.failure)})</small></li>`).join('')}</ul><p>Refinement queries: ${esc(d.queries.join(' | '))}</p>`);
      setStep(run, 4, 'done'); setStep(run, 5, 'run'); working(run, `Refining (${d.t})…`); break;
    case 'metrics': S.metrics = d; break;
    case 'algorithm1_done': if (d.kg_update && d.kg_update.activated) {
        const det = stepEl(run, 1).querySelector('.detail');
        if (det) det.insertAdjacentHTML('beforeend', `<p>Knowledge graph updated with ${d.kg_update.activated} validated live fact(s) (G_t → G_t+1); ${d.kg_update.duplicates || 0} already known, ${d.kg_update.conflicts || 0} conflict(s).</p>`);
      } break;
    case 'done':
      setStep(run, 7, 'done', { Accept: 'Accepted on the first pass.', Refine: `Accepted after ${d.iterations - 1} refinement(s).`, Abstain: 'Abstained: not enough verified evidence.' }[d.decision]); break;
    case 'result': finish(run, d); break;
    case 'error': fail(run, d.message); break;
  }
  if (!run.done) run.el.querySelector('.state').textContent = run.restoring ? 'replaying' : `${secs(Date.now() - run.t0)} · running`;
}

function metricsTable(m) {
  const row = (name, v, eq, note = '') => `<tr><td>${name}${note ? `<br><small>${note}</small>` : ''}</td><td class="v">${v}</td><td class="eq">Eq. ${eq}</td></tr>`;
  const chk = Object.entries(m.accept.checks).map(([k, v]) => `<span class="${v ? 'ok' : 'no'}">${v ? '✓' : '✗'} ${esc(k)}</span>`).join(' &nbsp; ');
  return `<div class="metrics"><h3>Metrics for this answer</h3><table>
    ${row('Pre-retrieval uncertainty U_pre', n3(m.U_pre.value), 3)}${row('Post-retrieval uncertainty U_post', n3(m.U_post.value), 7)}
    ${row('Verification score V(O)', n3(m.V.value), 18, 'mean claim support s(c)')}${row('Claim risk R(O)', n3(m.R.value), 19, 'share of contradicted or unresolved claims')}
    ${row('Raw reliability r', n3(m.r.value), 20, `w₁V + w₂A + w₃M, w = (${m.r.w.join(', ')}), A = ${n3(m.A.value)}, M = ${n3(m.M.value)}`)}
    ${row('Calibrated confidence ĉ', n3(m.c_hat.value), 21, `σ(a·r + b), a = ${n3(m.c_hat.a)}, b = ${n3(m.c_hat.b)}`)}
    ${row('Trust T', pct(m.T.value), 22)}${row('Confidence band', esc(m.band.value), 23, `τ_ĉ = ${m.band.tau_c}, τ_abs = ${m.band.tau_abs}`)}
    ${row('Acceptance', m.accept.value ? 'accepted' : 'not accepted', 24, chk)}
    ${row('Knowledge grounding score KGS', n3(m.KGS.value), 28, `${m.KGS.supported} of ${m.KGS.claims} claims supported`)}
    ${row('Source diversity SD', n3(m.SD.value), 42)}
    ${row('Parallel retrieval latency L_par', secs(m.L_par.value), 38)}
    ${row('End-to-end latency L_total', secs(m.L_total.value), 39, Object.entries(m.L_total.parts).map(([k, v]) => `${k.replace('L_', '')} ${secs(v)}`).join(' · '))}
    ${row('LLM calls N_LLM', m.N_LLM.value, 40, `reason ${m.N_LLM.parts.reason} + verify ${m.N_LLM.parts.verify} + refine ${m.N_LLM.parts.refine}`)}
    ${row('Tokens N_tokens', m.N_tokens.value, 41, `${m.N_tokens.input} input + ${m.N_tokens.output} output`)}
    ${row('Hallucinated response', m.hallucinated.value ? 'yes' : 'no', 27, 'answered with at least one unsupported or contradicted claim' + (m.correct ? ', or wrong against the reference' : ''))}
    ${m.correct ? row('Correct (benchmark reference)', m.correct.value ? 'yes' : 'no', 26, `reference: ${esc(m.correct.reference)}`) : ''}
  </table></div>`;
}
async function refreshSession() {
  try {
    const s = await apiFetch('/api/session').then(r => r.json()); if (!s.n) return;
    const rc = s.response_control.value, row = (k, v, eq) => `<tr><td>${k}</td><td class="v">${v}</td><td class="eq">${eq ? 'Eq. ' + eq : ''}</td></tr>`;
    const el = $('#session'); el.hidden = false;
    el.innerHTML = `<h3>This session (${s.n} question${s.n > 1 ? 's' : ''})</h3><table>
      ${row('Hallucination rate HR', `${(+s.HR.value).toFixed(1)}%`, 27)}
      ${row('Accuracy DA', s.accuracy.value === null ? '<small>needs a benchmark question</small>' : `${(+s.accuracy.value).toFixed(1)}% <small>(${s.accuracy.n_ref})</small>`, 26)}
      ${row('Mean trust T', pct(s.T_mean.value), 22)}
      ${row('P_acc', pct(rc.Accept), 43)}${row('P_ref', pct(rc.Refine), 43)}${row('P_abs', pct(rc.Abstain), 43)}
      ${row('Mean V', n3(s.V_mean.value), 18)}${row('Mean R', n3(s.R_mean.value), 19)}
      ${row('Mean KGS', n3(s.KGS_mean.value), 28)}${row('Mean SD', n3(s.SD_mean.value), 42)}${row('L_avg', secs(s.L_avg.value), 37)}
      ${row('N_LLM total', s.N_LLM_total.value, 40)}${row('N_tokens total', s.N_tokens_total.value, 41)}</table>`;
  } catch (e) { /* ignore */ }
}

/* ------------------------------------------------------------- answer */
function finish(run, r) {
  run.done = true; liveEnd(run); end(run);
  if (run.job && !run.viewing) remember(run, { result: r });
  const code = r.task_type === 'codegen' || r.task_type === 'repair', claims = r.final ? r.final.claims : [];
  const ans = r.answer ?? (r.extra && r.extra.fallback_answer) ?? (r.final ? r.final.answer : null), m = r.extra && r.extra.metrics;
  const k = claims.filter(c => c.status === 'E').length;
  const label = { Accept: 'Verified', Refine: 'Verified after refinement', Abstain: 'Not verified' }[r.decision];
  const how = r.cached ? `<span title="verified on ${esc(r.cached.verified_at)}">from verified cache</span>` : r.mode === 'Fast' ? '<span>fast path</span>' : '';
  const details = (r.extra && r.extra.details) || [];
  const cite = d => { const t = esc(d.title || SRC[d.source] || 'source');
    return d.url ? `<a href="${esc(d.url)}" target="_blank" rel="noopener">${t}</a>` : t; };
  const detailHtml = details.length
    ? `<div class="details"><p class="lead">${r.decision === 'Abstain' && !ans ? 'What the evidence says' : 'In detail'}</p><ul>${
        details.map(d => `<li>${esc(d.text)} <span class="cite">${cite(d)}</span></li>`).join('')}</ul></div>` : '';
  const text = r.decision === 'Abstain'
    ? (ans ? `<p class="answer"><strong>${esc(ans)}</strong></p><p class="warn">Not verified: the claim checks could not confirm this answer from the evidence. Read it together with the sources below.</p>`
           : details.length ? `<p class="answer abstain">No answer could be drafted in time. Here is what the evidence says.</p>`
           : `<p class="answer abstain">I could not find an answer in the evidence retrieved within 30 seconds. Try asking with the full name (for example the constituency, person or place).</p>`) + detailHtml
    : code ? `<pre class="code">${esc(ans)}</pre>` : `<p class="answer"><strong>${esc(ans)}</strong></p>` + detailHtml;
  const sources = (r.evidence || []).filter(e => e.weight > 0.02).slice(0, 6);
  run.bot.querySelector('.body').innerHTML = text +
    `<div class="meta"><span class="tag ${r.decision}">${label}</span><span>Trust <b>${pct(r.trust)}</b></span><span>${k}/${claims.length} claims supported</span>
      ${m && m.correct ? `<span class="${m.correct.value ? 'ok' : 'no'}">${m.correct.value ? '✓ matches' : '✗ differs from'} the benchmark answer</span>` : ''}
      <span>${secs(r.latency_ms.L_total)}</span>${how}<button class="linkbtn" type="button">View process</button></div>
    ${claims.length ? `<details><summary>Claims checked</summary>${claimList(claims)}</details>` : ''}
    ${sources.length ? `<details><summary>Evidence</summary><ul class="sources">${sources.map(e => `<li><span class="src">${SRC[e.source]}</span>${e.provenance && e.provenance.url ? `<a href="${esc(e.provenance.url)}" target="_blank" rel="noopener">${esc(e.title)}</a>` : esc(e.title)}<small>${esc(e.text.slice(0, 140))}…</small></li>`).join('')}</ul></details>` : ''}`;
  run.bot.querySelector('.linkbtn').onclick = () => { selectRun(run.i); show('proc'); };
  run.el.querySelector('.state').textContent = `${secs(r.latency_ms.L_total)} · ${label.toLowerCase()}`;
  if (m) run.el.querySelector('.metrics-host').innerHTML = metricsTable(m);
  refreshSession(); scrollChat();
}
function fail(run, msg) {
  run.done = true; liveEnd(run); end(run);
  run.bot.querySelector('.body').innerHTML = `<p class="answer err">Something went wrong: ${esc(msg)}</p>`;
  run.el.querySelector('.state').textContent = 'failed';
}
function end(run) {
  if (run.es) run.es.close(); run.es = null; clearTimeout(run.retry);
  if (active === run) active = null;
  $('#liveDot').hidden = !active;
  run.el.querySelectorAll('.step.run').forEach(x => { x.classList.remove('run'); x.classList.add('done'); }); syncSend();
}

/* ------------------------------------------------- resilient job stream */
// A question is a server-side job. The page only *watches* it: if the connection drops,
// the browser reconnects and resumes from the last event id, so no answer is ever lost.
// Every page load is a new chat. Chats are kept in this browser (localStorage) to be viewed later.
const CKEY = 'impkr.chats.v2', MAX_CHATS = 30;
const loadChats = () => { try { return JSON.parse(localStorage.getItem(CKEY) || '[]'); } catch (e) { return []; } };
function saveChats(c) {
  for (let keep = MAX_CHATS; keep > 0; keep = Math.floor(keep / 2)) {          // storage full: drop the oldest
    try { localStorage.setItem(CKEY, JSON.stringify(c.slice(-keep))); return; } catch (e) { /* retry smaller */ }
  }
}
const slim = r => { if (!r) return r; const { events, ...rest } = r; return rest; };   // the event log is large
const chatId = `c${Date.now().toString(36)}`;
function remember(run, patch) {
  const c = loadChats(), id = run.chat || chatId;
  let chat = c.find(x => x.id === id);
  if (!chat) { chat = { id, started: new Date().toISOString(), items: [] }; c.push(chat); }
  const it = chat.items.find(x => x.job_id === run.job);
  const p = patch.result ? { ...patch, result: slim(patch.result) } : patch;
  if (it) Object.assign(it, p); else chat.items.push({ job_id: run.job, question: run.question, ...p });
  saveChats(c);
}
(function migrate() {                                    // the earlier single history becomes one old chat
  try {
    const old = JSON.parse(localStorage.getItem('impkr.history.v1') || '[]');
    if (old.length) {
      const c = loadChats();
      c.unshift({ id: 'c-earlier', started: null, items: old.map(x => ({ ...x, result: slim(x.result) })) });
      saveChats(c);
    }
    localStorage.removeItem('impkr.history.v1');
  } catch (e) { /* storage blocked */ }
})();

function attach(run, jobId) {
  run.job = jobId; run.last = run.last ?? -1; run.drops = 0;
  const open = () => {
    if (run.done) return;
    run.es = streamEvents(`${API}/api/jobs/${jobId}/stream?since=${run.last}`, {
      message: m => {
        const idx = Number(m.lastEventId);
        if (m.lastEventId !== '' && !Number.isNaN(idx)) { if (idx <= run.last) return; run.last = idx; }   // never apply an event twice
        if (run.drops) { run.drops = 0; working(run, 'Reconnected. Continuing…'); }
        const ev = JSON.parse(m.data);
        if (ev.stage === 'result' || ev.stage === 'error') run.done = true;
        handle(run, ev);
      },
      end: () => { run.done = true; },
      error: async () => {
        if (run.done) return;
        run.drops++;
        working(run, 'Connection interrupted. Reconnecting; the answer is still being prepared on the server…');
        try {                                                          // check the job ourselves
          const r = await apiFetch(`/api/jobs/${jobId}`);
          if (r.status === 404) return fail(run, 'the server was restarted before this answer was ready. Please ask again.');
        } catch (e) { /* server unreachable right now: keep retrying */ }
        run.retry = setTimeout(open, Math.min(10000, 1000 * run.drops));
      },
    });
  };
  open();
}

async function startQuestion(text) {
  addUser(text);
  const run = newRun(text); addBot(run); active = run; syncSend(); $('#liveDot').hidden = false;
  let jobId = null;
  for (let attempt = 0; attempt < 5 && !jobId; attempt++) {
    try {
      const r = await apiFetch('/api/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: text }) });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
      jobId = (await r.json()).job_id;
    } catch (e) {
      if (attempt === 4) return fail(run, `could not reach the server (${e.message}).`);
      working(run, 'Contacting the server…'); await new Promise(res => setTimeout(res, 1500 * (attempt + 1)));
    }
  }
  remember({ job: jobId, question: text, chat: chatId }, {});
  attach(run, jobId);
}

$('#composer').addEventListener('submit', e => {
  e.preventDefault();
  const text = q.value.trim(); if (!text || active || !ready) return;
  q.value = ''; q.style.height = 'auto';
  startQuestion(text);
});

/* ----------------------------------------------------------- chats */
const emptyEl = $('#empty');
let viewing = null;                                       // id of an old chat being viewed, or null
function clearChat() {
  if (active) return false;
  runs.forEach(r => { if (r.es) r.es.close(); clearTimeout(r.retry); });
  runs.length = 0; cur = -1;
  $('#thread').innerHTML = ''; $('#thread').appendChild(emptyEl);
  $('#procRuns').innerHTML = ''; $('#procEmpty').hidden = false; $('#session').hidden = true;
  return true;
}
function newChat() {
  if (!clearChat()) return;
  viewing = null; $('#composer').hidden = false; $('#viewBar').hidden = true; closeHist(); show('chat');
  // this page's own questions stay in this chat
  const mine = loadChats().find(x => x.id === chatId);
  if (mine) for (const it of mine.items) showItem(it, chatId);
}
function when(iso) { return iso ? new Date(iso).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : 'Earlier'; }
function showItem(item, chat) {
  addUser(item.question);
  const run = newRun(item.question); addBot(run); run.job = item.job_id; run.chat = chat; run.viewing = true;
  if (item.result) finish(run, item.result);
  else { run.bot.querySelector('.body').innerHTML = `<p class="answer abstain">This answer was not finished when the page was closed.</p>`;
         run.el.querySelector('.state').textContent = 'not finished'; }
}
function openChat(id) {
  const chat = loadChats().find(x => x.id === id); if (!chat || !clearChat()) return;
  if (id === chatId) return newChat();
  viewing = id; closeHist(); show('chat');
  $('#composer').hidden = true; $('#viewBar').hidden = false;
  $('#viewWhen').textContent = `Chat from ${when(chat.started)} · ${chat.items.length} question${chat.items.length === 1 ? '' : 's'} (read only)`;
  for (const it of chat.items) showItem(it, id);
  $('#thread').scrollTop = 0;
}
function renderHist() {
  const list = loadChats().filter(c => c.items.length).reverse();
  $('#histList').innerHTML = list.length ? list.map(c => `<li><button type="button" data-id="${esc(c.id)}" class="${c.id === (viewing || chatId) ? 'cur' : ''}">
      <span class="t">${esc(c.items[0].question)}</span><small>${c.id === chatId ? 'This chat' : when(c.started)} · ${c.items.length} question${c.items.length === 1 ? '' : 's'}</small></button></li>`).join('')
    : '<li class="none">No previous chats yet.</li>';
  $('#histList').querySelectorAll('button[data-id]').forEach(b => b.onclick = () => openChat(b.dataset.id));
}
function closeHist() { $('#hist').hidden = true; $('#histBtn').setAttribute('aria-expanded', 'false'); }
$('#histBtn').onclick = () => {
  const open = $('#hist').hidden; if (open) renderHist();
  $('#hist').hidden = !open; $('#histBtn').setAttribute('aria-expanded', String(open));
};
$('#newChat').onclick = () => { if (active) return; newChat(); };
$('#backNew').onclick = () => newChat();
document.addEventListener('click', e => { if (!$('#hist').hidden && !e.target.closest('#hist, #histBtn')) closeHist(); });

/* answers still running when the page was reloaded are finished in the background and saved
   into the chat they belong to (they are not shown in the new chat) */
(async function finishPending() {
  for (const chat of loadChats()) {
    for (const item of chat.items.filter(x => !x.result && x.job_id)) {
      let alive = false;
      try { alive = (await apiFetch(`/api/jobs/${item.job_id}`)).ok; } catch (e) { /* offline */ }
      if (!alive) continue;
      const s = streamEvents(`${API}/api/jobs/${item.job_id}/stream?since=-1`, {
        message: m => { const ev = JSON.parse(m.data);
          if (ev.stage === 'result') { remember({ job: item.job_id, question: item.question, chat: chat.id }, { result: ev.data }); s.close(); } },
        end: () => {}, error: () => {},
      });
    }
  }
})();
