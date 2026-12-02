const $ = (sel) => document.querySelector(sel);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (typeof v === "number" ? v.toFixed(d) : String(v));
const pct = (v) => (v === null || v === undefined) ? "–" : `${Math.round(100 * v)}%`;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const SPLITS = ["train", "validation", "holdout"];
const state = { info: null, rows: [], selected: null, charts: [], jobs: {} };

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(data.error || res.statusText);
  return data;
}

function busy(button, fn) {
  return async () => {
    button.disabled = true;
    try { await fn(); } catch (e) { alert(e.message); } finally { button.disabled = false; }
  };
}

function chartOptions(height) {
  return {
    height, layout: { background: { color: "transparent" }, textColor: css("--text-2") },
    grid: { vertLines: { color: css("--border") }, horzLines: { color: css("--border") } },
    rightPriceScale: { borderColor: css("--border") }, timeScale: { borderColor: css("--border"), timeVisible: true },
  };
}

function dispose(chart) { chart._ro.disconnect(); chart.remove(); }

function clearCharts() { state.charts.forEach(dispose); state.charts = []; }

function newChart(el, height) {
  const chart = LightweightCharts.createChart(el, { ...chartOptions(height), width: el.clientWidth });
  chart._el = el;
  chart._ro = new ResizeObserver(() => chart.applyOptions({ width: el.clientWidth }));
  chart._ro.observe(el);
  state.charts.push(chart);
  return chart;
}

// ---------- tabs ----------
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === b.dataset.tab));
  if (b.dataset.tab === "editor" && !$("#cond-list").dataset.loaded) loadConditions();
}));

// ---------- strategies ----------
async function loadRuns() {
  const { runs } = await api("/api/runs?limit=50");
  $("#run").innerHTML = runs.filter((r) => r.status === "done")
    .map((r) => `<option value="${esc(r.run_id)}">${esc(r.run_id)}${r.holdout_done ? " · holdout" : ""}</option>`).join("");
  if (runs.length) await loadRanking();
}

async function loadRanking() {
  const stage = $("#stage").value;
  const q = new URLSearchParams({ stage, sort_by: $("#sort").value, top_n: "200", run_id: $("#run").value });
  const data = await api(`/api/rankings?${q}`);
  state.rows = data.rows;
  $("#pbo").textContent = data.pbo === null || data.pbo === undefined ? "" :
    `PBO ${pct(data.pbo)} · ${data.total_trials} essais`;
  $("#pbo").className = data.pbo > 0.5 ? "ko small" : "muted small";
  renderRanking(stage, data.note);
}

function renderRanking(stage, note) {
  const type = $("#type").value, surv = $("#survivors").checked;
  const rows = state.rows.filter((r) => (!type || r.strategy_type === type) && (!surv || r.survives));
  const head = `<tr><th>arbre</th><th>type</th><th>survit</th><th>Sharpe</th><th>DSR</th><th>WF+</th><th>inédites</th><th>sensib.</th></tr>`;
  const body = rows.map((r) => `<tr class="row" data-id="${esc(r.tree_id)}">
      <td>${esc(r.tree_id)}${r.finalist ? " ★" : ""}</td><td>${esc(r.strategy_type || "–")}</td>
      <td class="${r.survives ? "ok" : "ko"}">${r.survives ? "oui" : "non"}</td>
      <td>${fmt(r[`${stage}_sharpe`])}</td><td>${fmt(r[`${stage}_dsr`])}</td>
      <td>${pct(r.wf_positive_share)}</td><td>${fmt(r.unseen_sharpe)}</td><td>${fmt(r.sensitivity_worst_ratio)}</td></tr>`).join("");
  $("#ranking").innerHTML = head + (body || `<tr><td colspan="8" class="muted">${esc(note || "aucune stratégie")}</td></tr>`);
  document.querySelectorAll("#ranking tr.row").forEach((tr) => tr.addEventListener("click", () => {
    document.querySelectorAll("#ranking tr.row").forEach((x) => x.classList.toggle("selected", x === tr));
    showTree(tr.dataset.id);
  }));
}

["#stage", "#sort", "#run"].forEach((s) => $(s).addEventListener("change", () => loadRanking().catch((e) => alert(e.message))));
["#type", "#survivors"].forEach((s) => $(s).addEventListener("change", () => renderRanking($("#stage").value)));

async function showTree(id) {
  state.selected = id;
  clearCharts();
  const [tree, metrics, robust, cls] = await Promise.all([
    api(`/api/tree/${id}`), api(`/api/metrics/${id}`), api(`/api/robustness/${id}`), api(`/api/classify/${id}`),
  ]);
  const splits = SPLITS.filter((s) => metrics.splits[s]);
  const keys = ["n_trades", "sharpe", "dsr", "profit_factor", "win_rate", "expectancy_r", "return_pct", "max_dd_pct", "worst_day_pct", "max_concurrent"];
  const table = `<table><tr><th>métrique</th>${splits.map((s) => `<th>${s}</th>`).join("")}</tr>${keys.map((k) =>
    `<tr><td>${k}</td>${splits.map((s) => `<td>${fmt(metrics.splits[s].portfolio[k])}</td>`).join("")}</tr>`).join("")}</table>`;
  const checks = robust.checks ? Object.entries(robust.checks).map(([k, v]) => `<span class="pill ${v ? "ok" : "ko"}">${esc(k)}</span>`).join("") : "";
  const pairs = Object.keys(metrics.splits.train?.pairs || metrics.splits.validation?.pairs || {});
  $("#detail").innerHTML = `
    <h2>${esc(id)} <span class="pill">${esc(cls.label)} · ${pct(cls.confidence)}</span>
      <span class="pill ${robust.survives ? "ok" : "ko"}">${robust.survives ? "survit" : "échoue"}</span></h2>
    <p class="muted small">${esc(cls.agreement)}${cls.tags?.length ? " · " + cls.tags.map(esc).join(", ") : ""}</p>
    <pre>${esc(tree.rules)}</pre>
    <h3>Performance</h3><div class="scroll">${table}</div>
    <h3>Robustesse</h3><div>${checks || '<span class="muted">aucun rapport</span>'}</div>
    ${regimeTable(robust.regimes, robust.stress)}
    <h3>Graphique</h3>
    <div class="toolbar">
      <select id="ch-pair">${pairs.map((p) => `<option>${p}</option>`).join("")}</select>
      <select id="ch-tf"><option>D1</option><option>H4</option><option>H1</option></select>
      <span class="legend small"><span><i class="swatch" style="background:var(--long)"></i>long</span><span><i class="swatch" style="background:var(--short)"></i>short</span></span>
    </div>
    <div id="price" class="chart"></div>
    <h3>Courbe de capital (R cumulés)</h3>
    <div class="legend small">${SPLITS.map((s) => `<span><i class="swatch" style="background:var(--s-${s})"></i>${s}</span>`).join("")}</div>
    <div id="equity" class="chart small"></div>
    <div class="actions">
      <button id="a-report">Rapport HTML</button><button id="a-pine">Pine v6</button>
      <button id="a-mc">MultiCharts</button><button id="a-chal" class="primary">Simuler un challenge</button>
    </div>
    <div id="a-out"></div>`;
  $("#ch-pair").addEventListener("change", () => drawPrice(id));
  $("#ch-tf").addEventListener("change", () => drawPrice(id));
  $("#a-report").addEventListener("click", busy($("#a-report"), async () => window.open((await api(`/api/report/${id}`)).url, "_blank")));
  $("#a-pine").addEventListener("click", busy($("#a-pine"), async () => {
    $("#a-out").innerHTML = `<h3>Pine Script v6</h3><pre>${esc((await api(`/api/pine/${id}`)).pine)}</pre>`;
  }));
  $("#a-mc").addEventListener("click", busy($("#a-mc"), async () => {
    const r = await api(`/api/multicharts/${id}`);
    $("#a-out").innerHTML = `<h3>MultiCharts</h3><p class="small">${r.files.length} fichiers dans <code>${esc(r.directory)}</code> (${esc(r.period)}).</p>`;
  }));
  $("#a-chal").addEventListener("click", busy($("#a-chal"), async () => {
    $("#a-out").innerHTML = challengeTable(await api("/api/challenge", { tree_id: id }));
  }));
  await Promise.all([drawPrice(id), drawEquity(id)]);
}

function regimeTable(regimes, stress) {
  const rows = Object.entries(regimes || {}).flatMap(([dim, groups]) => Object.entries(groups).map(([name, g]) =>
    `<tr><td>${esc(dim)} : ${esc(name)}</td><td>${g.n_trades}</td><td>${fmt(g.expectancy_r)}</td><td>${pct(g.win_rate)}</td><td>${fmt(g.total_r, 1)}</td></tr>`));
  const st = Object.entries(stress || {}).map(([k, v]) => `<span class="pill">${esc(k)} ${fmt(v)}</span>`).join("");
  if (!rows.length && !st) return "";
  return `<h3>Régimes à l'entrée et stress</h3><div>${st}</div>${rows.length ? `<div class="scroll"><table>
    <tr><th>régime</th><th>trades</th><th>espérance R</th><th>réussite</th><th>total R</th></tr>${rows.join("")}</table></div>` : ""}`;
}

function barTime(times, t) {
  let lo = 0, hi = times.length - 1;
  if (t < times[0]) return null;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (times[mid] <= t) lo = mid; else hi = mid - 1; }
  return times[lo];
}

async function drawPrice(id) {
  const el = $("#price");
  if (!el) return;
  state.charts.filter((c) => c._el === el).forEach(dispose);
  state.charts = state.charts.filter((c) => c._el !== el);
  el.innerHTML = "";
  const pair = $("#ch-pair").value, tf = $("#ch-tf").value;
  const [{ bars }, { trades }] = await Promise.all([
    api(`/api/candles?pair=${pair}&tf=${tf}&limit=${tf === "D1" ? 5000 : 3000}`), api(`/api/trades/${id}?pair=${pair}`),
  ]);
  const chart = newChart(el, 340);
  const series = chart.addCandlestickSeries({ upColor: css("--long"), downColor: css("--short"), borderVisible: false,
    wickUpColor: css("--long"), wickDownColor: css("--short") });
  series.setData(bars);
  const times = bars.map((b) => b.time);
  const markers = [];
  trades.forEach((t) => {
    const entry = barTime(times, t.entry), exit = barTime(times, t.exit);
    if (entry !== null) markers.push({ time: entry, position: t.direction > 0 ? "belowBar" : "aboveBar",
      color: t.direction > 0 ? css("--long") : css("--short"), shape: t.direction > 0 ? "arrowUp" : "arrowDown" });
    if (exit !== null) markers.push({ time: exit, position: "inBar", color: t.r > 0 ? css("--long") : css("--short"), shape: "circle", size: 0.5 });
  });
  markers.sort((a, b) => a.time - b.time);
  series.setMarkers(markers);
  const visible = { D1: 260, H4: 360, H1: 500 }[tf];
  chart.timeScale().setVisibleLogicalRange({ from: Math.max(0, bars.length - visible), to: bars.length + 5 });
}

async function drawEquity(id) {
  const data = await api(`/api/equity/${id}`);
  const chart = newChart($("#equity"), 220);
  SPLITS.forEach((s) => {
    if (!data.splits[s]) return;
    chart.addLineSeries({ color: css(`--s-${s}`), lineWidth: 2, priceLineVisible: false }).setData(data.splits[s]);
  });
  chart.timeScale().fitContent();
}

function challengeTable(r) {
  const phases = r.rules.phases.map((p) => p.name);
  const best = r.best_risk_per_trade_pct;
  const head = `<tr><th>risque %</th>${phases.map((p) => `<th>${esc(p)}</th>`).join("")}<th>réussite</th><th>échec jour</th><th>échec DD</th><th>temps</th><th>jours</th><th>compte gardé</th><th>versements</th><th>valeur nette</th></tr>`;
  const rows = r.by_risk.map((x) => `<tr${x.risk_per_trade_pct === best ? ' class="selected"' : ""}><td>${x.risk_per_trade_pct}${x.risk_per_trade_pct === best ? " ★" : ""}</td>
    ${phases.map((p) => `<td>${pct(x[`p_pass_${p}`])}</td>`).join("")}<td><b>${pct(x.p_pass_challenge)}</b></td>
    <td>${pct(x.p_fail_daily_loss)}</td><td>${pct(x.p_fail_drawdown)}</td><td>${pct(x.p_timeout)}</td>
    <td>${fmt(x.median_days_to_pass, 0)}</td><td>${pct(x.p_keep_funded)}</td>
    <td>${fmt(x.mean_payouts_if_funded, 0)}</td><td><b>${fmt(x.expected_net_value, 0)}</b></td></tr>`).join("");
  return `<h3>Challenge prop firm</h3><div class="scroll"><table>${head}${rows}</table></div>
    <p class="muted small">${r.n_sims} simulations sur ${r.history_days} jours (train + validation), décote de l'edge ${pct(r.edge_haircut)},
    compte ${fmt(r.rules.account_size, 0)}, frais ${fmt(r.rules.fee, 0)}, part ${pct(r.rules.profit_split)}. ★ = meilleur par ${r.best_by === "expected net value" ? "valeur nette" : "taux de réussite"}.</p>`;
}

// ---------- portfolio ----------
$("#pf-build").addEventListener("click", busy($("#pf-build"), async () => {
  const r = await api("/api/portfolio", {
    max_strategies: +$("#pf-max").value, max_correlation: +$("#pf-corr").value, max_per_type: +$("#pf-type").value,
    weighting: $("#pf-weight").value, survivors_only: $("#pf-surv").checked,
  });
  const splits = SPLITS.filter((s) => r.splits[s]);
  const keys = ["sharpe", "annual_return_pct", "max_dd_pct", "worst_day_pct", "positive_months_share", "diversification_ratio"];
  $("#pf-out").innerHTML = `<div class="panel">
    <h2>${esc(r.portfolio_id)}</h2><p class="muted small">corrélation moyenne ${fmt(r.mean_abs_correlation)} · ${r.pool_size} candidates · <a href="${esc(r.url)}" target="_blank">rapport HTML</a></p>
    <table><tr><th>arbre</th><th>type</th><th>poids</th><th>risque / trade %</th><th>Sharpe val.</th><th>DSR val.</th></tr>
    ${r.members.map((m) => `<tr><td>${esc(m.tree_id)}</td><td>${esc(m.strategy_type)}</td><td>${fmt(m.weight)}</td><td>${fmt(m.risk_per_trade_pct)}</td><td>${fmt(m.validation_sharpe)}</td><td>${fmt(m.validation_dsr)}</td></tr>`).join("")}</table>
    <h3>Portefeuille</h3><table><tr><th>métrique</th>${splits.map((s) => `<th>${s}</th>`).join("")}</tr>
    ${keys.map((k) => `<tr><td>${k}</td>${splits.map((s) => `<td>${fmt(r.splits[s][k])}</td>`).join("")}</tr>`).join("")}</table>
    <div class="actions"><button id="pf-chal" class="primary">Simuler un challenge</button></div><div id="pf-chal-out"></div></div>`;
  $("#pf-chal").addEventListener("click", busy($("#pf-chal"), async () => {
    $("#pf-chal-out").innerHTML = challengeTable(await api("/api/challenge", { portfolio_id: r.portfolio_id }));
  }));
}));

// ---------- editor ----------
let condTimer = null;
async function loadConditions() {
  const family = $("#cond-family").value, q = $("#cond-filter").value.trim();
  const params = new URLSearchParams({ limit: "200", ...(family ? { family } : {}), ...(q ? { q } : {}), run_id: $("#run").value || "" });
  const { conditions, total } = await api(`/api/conditions?${params}`);
  $("#cond-list").dataset.loaded = "1";
  $("#cond-list").innerHTML = `<p class="muted small">${total} conditions${total > conditions.length ? `, ${conditions.length} affichées` : ""}</p>` +
    conditions.map((c) => `<div class="cond" data-id="${esc(c.cond_id)}"><code>${esc(c.cond_id)}</code><br><span class="muted small">${esc(c.description)}</span></div>`).join("");
  document.querySelectorAll(".cond[data-id]").forEach((d) => d.addEventListener("click", () => {
    const ta = $("#tree-json"), pos = ta.selectionStart;
    ta.value = ta.value.slice(0, pos) + d.dataset.id + ta.value.slice(ta.selectionEnd);
    ta.focus();
  }));
}

$("#cond-family").addEventListener("change", () => loadConditions().catch((e) => alert(e.message)));
$("#cond-filter").addEventListener("input", () => { clearTimeout(condTimer); condTimer = setTimeout(() => loadConditions().catch((e) => alert(e.message)), 250); });

$("#bt-run").addEventListener("click", busy($("#bt-run"), async () => {
  const split = $("#bt-split").value;
  if (split === "holdout" && !confirm("Backtester sur le holdout est journalisé et pénalise le Deflated Sharpe de tous les runs. Continuer ?")) return;
  let tree;
  try { tree = JSON.parse($("#tree-json").value); } catch (e) { throw new Error(`JSON invalide : ${e.message}`); }
  const pairs = $("#bt-pairs").value.trim().toUpperCase().split(/[\s,]+/).filter(Boolean);
  const r = await api("/api/backtest", { tree_json: tree, split, ...(pairs.length ? { pairs } : {}) });
  const p = r.portfolio;
  $("#bt-out").innerHTML = `${r.warning ? `<p class="warn">${esc(r.warning)}</p>` : ""}
    <pre>${esc(r.rules)}</pre>
    <table><tr><th>trades</th><th>Sharpe</th><th>DSR</th><th>PF</th><th>retour %</th><th>DD max %</th></tr>
    <tr><td>${p.n_trades}</td><td>${fmt(p.sharpe)}</td><td>${fmt(r.dsr.dsr)}</td><td>${fmt(p.profit_factor)}</td><td>${fmt(p.return_pct)}</td><td>${fmt(p.max_dd_pct)}</td></tr></table>
    <p class="muted small">Arbre ${esc(r.tree_id)} · ${r.n_trials_total} essais au total.</p>`;
}));

// ---------- launch ----------
function watchJob(id, label) {
  state.jobs[id] = { label, status: "running" };
  renderJobs();
  const timer = setInterval(async () => {
    try {
      const j = await api(`/api/jobs/${id}`);
      state.jobs[id] = { label, ...j };
      if (!["running", "queued", "cancel_requested"].includes(j.status)) { clearInterval(timer); loadRuns(); }
    } catch (e) { clearInterval(timer); }
    renderJobs();
  }, 3000);
}

function renderJobs() {
  $("#jobs").innerHTML = Object.entries(state.jobs).map(([id, j]) => `<div class="cond"><b>${esc(j.label)}</b> · ${esc(id)} ·
    <span class="${j.status === "done" ? "ok" : j.status === "failed" ? "ko" : "warn"}">${esc(j.status)}</span>
    ${j.progress ? `<span class="muted small"> · ${esc(j.progress.stage)} ${esc(JSON.stringify(Object.fromEntries(Object.entries(j.progress).filter(([k]) => k !== "stage")))).slice(0, 160)}</span>` : ""}
    ${["running", "queued"].includes(j.status) ? `<button data-cancel="${esc(id)}">Annuler</button>` : ""}
    ${j.error ? `<div class="error small">${esc(j.error)}</div>` : ""}</div>`).join("") || '<p class="muted">aucune tâche</p>';
  document.querySelectorAll("[data-cancel]").forEach((b) => b.addEventListener("click", () => api(`/api/jobs/${b.dataset.cancel}/cancel`, {})));
}

$("#ev-run").addEventListener("click", busy($("#ev-run"), async () => {
  const style = $("#ev-style").value;
  const overrides = { ga: { generations: +$("#ev-gen").value, population_size: +$("#ev-pop").value, ...(style ? { target_style: style } : {}) },
    tree: { max_depth: +$("#ev-depth").value } };
  const r = await api("/api/evolve", { config_overrides: overrides });
  watchJob(r.job_id, `évolution${style ? " · " + style : ""}`);
}));

$("#camp-run").addEventListener("click", busy($("#camp-run"), async () => {
  const styles = [...document.querySelectorAll("#camp-styles input:checked")].map((i) => i.value);
  if (!styles.length) throw new Error("choisis au moins un type");
  const r = await api("/api/campaign", { styles });
  watchJob(r.job_id, `campagne · ${styles.join(", ")}`);
}));

// ---------- init ----------
(async () => {
  try {
    state.info = await api("/api/info");
    $("#config").textContent = state.info.config;
    const opts = state.info.styles.map((s) => `<option>${s}</option>`).join("");
    $("#type").insertAdjacentHTML("beforeend", opts);
    $("#ev-style").insertAdjacentHTML("beforeend", opts);
    $("#camp-styles").innerHTML = state.info.styles.map((s) => `<label><input type="checkbox" value="${s}" checked> ${s}</label>`).join("<br>");
    renderJobs();
    await loadRuns();
  } catch (e) {
    $("#detail").innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
})();
