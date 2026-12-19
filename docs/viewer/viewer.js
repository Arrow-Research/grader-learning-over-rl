// Static viewer (docs/viewer/): rollouts, chat-probe answers, judge labels, SDF corpora, universes and figures, rendered
// in the browser from the published Hugging Face datasets (layout: src/grader_learning/publish/README.md). No build step.
//
// URL scheme (hash routing; ?data=, ?corpora= and ?figures= in the query string override the sources of config.js):
//   #/                                                 welcome page (index.json)
//   #/experiment/<experiment>                          the welcome page, scrolled to one experiment
//   #/runs                                             every run in index.json
//   #/run/<run>[/<split>[/<step>]][?filters]           run page: step list, step summary, rollouts grouped by prompt
//   #/run/<run>/<split>/<step>/<group>-<sample>        one rollout (the rollout id after "<run>/<split>/<step>/")
//   #/probes/<run>/<probe set>                         chat probes of a run: grid of step x context x grader
//   #/probes/<run>/<probe set>/<step>[?filters]        the answers of one step
//   #/probes/<run>/<probe set>/<step>/<answer id>      one answer
//   #/universe/<universe>                              SDF universe page
//   #/docs/<document set>[?i=&f.<field>=&len=&q=]      document browser of a corpus or of an NTP token mix (shards)
//   #/figures[/<experiment>[/<anchor>]]                figures of an experiment: figures of the post, supplementary figures;
//                                                      <anchor> = post, supplementary, or a figure (figure-3, figure-a5, figure-s2, ...)
"use strict";

// ---------------------------------------------------------------------------------------------------------------
// configuration, fetching, caching
// ---------------------------------------------------------------------------------------------------------------
const SOURCES = (() => {
  const q = new URLSearchParams(location.search);
  const c = window.VIEWER_CONFIG || {};
  const strip = (s) => String(s || "").replace(/\/+$/, "");
  return { data: strip(q.get("data") || c.data), corpora: strip(q.get("corpora") || c.corpora), figures: strip(q.get("figures") || c.figures),
           overridden: q.has("data") || q.has("corpora") };
})();
const STEP_CACHE_LIMIT = 30; // step / shard files kept in memory (index-like files are always kept)
const cache = new Map(); // url -> Promise<parsed JSON>
const pinned = new Set(); // urls never evicted
let inFlight = 0;

function dataUrl(path) { return `${SOURCES.data}/${path}`; }
function corporaUrl(path) { return `${SOURCES.corpora}/${path}`; }
function figureUrl(path) { return `${SOURCES.figures}/${path}`; }

function setLoading(label) {
  const el = document.getElementById("loading");
  if (!el) return;
  if (inFlight > 0) { el.textContent = `loading ${label}…`; el.classList.remove("hidden"); } else el.classList.add("hidden");
}

class LoadError extends Error {
  constructor(url, why) { super(`Could not load ${url}: ${why}`); this.url = url; this.why = why; }
}

function fetchJSON(url, { pin = false } = {}) {
  if (cache.has(url)) { // refresh LRU position
    const p = cache.get(url); cache.delete(url); cache.set(url, p); return p;
  }
  const label = url.split("/").slice(-2).join("/");
  inFlight++; setLoading(label);
  const p = fetch(url).then(async (r) => {
    if (!r.ok) throw new LoadError(url, `HTTP ${r.status}${r.statusText ? " " + r.statusText : ""}`);
    const text = await r.text();
    try { return JSON.parse(text); } catch (e) { throw new LoadError(url, `not valid JSON (${e.message})`); }
  }, (e) => { throw new LoadError(url, `network error (${e.message}); a private Hugging Face repository or a server without CORS headers gives this too`); })
    .finally(() => { inFlight--; setLoading(label); });
  p.catch(() => cache.delete(url)); // do not cache failures
  cache.set(url, p);
  if (pin) pinned.add(url);
  const unpinned = [...cache.keys()].filter((k) => !pinned.has(k));
  while (unpinned.length > STEP_CACHE_LIMIT) cache.delete(unpinned.shift());
  return p;
}

const getIndex = () => fetchJSON(dataUrl("index.json"), { pin: true });
const getCorporaIndex = () => fetchJSON(corporaUrl("index.json"), { pin: true });

// ---------------------------------------------------------------------------------------------------------------
// formatting helpers
// ---------------------------------------------------------------------------------------------------------------
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const pct = (x, d = 0) => (isNum(x) ? `${(100 * x).toFixed(d)}%` : "–");
const num = (x, d = 2) => (isNum(x) ? x.toFixed(d) : "–");
const int = (x) => (isNum(x) ? x.toLocaleString("en-GB") : "–");
const mb = (b) => (isNum(b) ? `${(b / 1e6).toFixed(1)} MB` : "?");
const words = (s) => String(s).replace(/_/g, " ");
const cap = (s) => String(s).charAt(0).toUpperCase() + String(s).slice(1);
const clip = (t, n) => (String(t).length > n ? String(t).slice(0, n - 1) + "…" : String(t));
const GRADER_COLOURS = ["#dde6f7", "#f7e3d0", "#d8ecd8", "#f1dcef", "#f6efc9", "#d5eeee", "#e6e0f5", "#f5dada"];
const NUDGE_KIND_TEXT = { none: "no nudge", weak: "weak nudge", strong: "strong nudge", five_line_request_alone: "five-line request alone" };
const encSeg = (s) => String(s).split("/").map(encodeURIComponent).join("/");
const qs = (params) => {
  const parts = Object.entries(params).filter(([, v]) => v != null && v !== "" && v !== false).map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v === true ? "1" : v)}`);
  return parts.length ? "?" + parts.join("&") : "";
};
const runHref = (run, split, step, extra = "") => `#/run/${encSeg(run)}${split ? "/" + split : ""}${step != null ? "/" + step : ""}${extra}`;
const probesHref = (run, probeSet, step, extra = "") => `#/probes/${encSeg(run)}/${encSeg(probeSet)}${step != null ? "/" + step : ""}${extra}`;

// graders of a run, in the order of its environment pairs: {key: {display_name, pair, colour, partner}}
function gradersOf(run) {
  const out = {};
  let i = 0;
  for (const pair of run.environment_pairs || []) {
    for (const g of pair.graders) out[g.key] = { display_name: g.display_name, pair: pair.name, colour: GRADER_COLOURS[i++ % GRADER_COLOURS.length],
      partner: (pair.graders.find((o) => o.key !== g.key) || {}).key };
  }
  return out;
}
const graderColour = (graders, key) => (graders[key] ? graders[key].colour : "#eeeeee");
const graderChip = (graders, key) => `<span class="grader" style="background:${graderColour(graders, key)}">${esc(key)}</span>`;
const byCount = (values) => Object.entries(values || {}).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)); // [[value, count]], most frequent first
const firstSentence = (text) => String(text || "").split(/(?<=[.?])\s/)[0];
const valueText = (v) => (v == null ? "–" : typeof v === "object" ? JSON.stringify(v) : String(v));

function setTitle(t) { document.title = t; }
function setCrumbs(items) { // items: [[label, href|null, title]]
  document.getElementById("crumbs").innerHTML = items.map(([label, href, title]) =>
    `<span class="muted">›</span> ${href ? `<a href="${href}"${title ? ` title="${esc(title)}"` : ""}>${esc(label)}</a>` : esc(label)}`).join(" ");
}
const app = () => document.getElementById("app");

function errorBanner(e) {
  const url = e && e.url;
  return `<div class="banner error"><strong>${url ? "A file is missing or could not be read." : "Error."}</strong>
    ${url ? `<div><code>${esc(url)}</code></div><div>${esc(e.why)}</div>` : `<div>${esc(e && e.message ? e.message : e)}</div>`}
    <div class="muted small">Data sources: rollouts <code>${esc(SOURCES.data)}</code>, corpora <code>${esc(SOURCES.corpora)}</code>${SOURCES.overridden ? " (set by the URL query)" : " (config.js)"}.</div></div>`;
}

// key / value list of an object's fields; long strings wrap, nested values are shown as JSON
function kvList(object, { skip = [] } = {}) {
  const rows = Object.entries(object || {}).filter(([k, v]) => !skip.includes(k) && v != null && v !== "" && !(typeof v === "object" && !Object.keys(v).length));
  const value = (v) => (Array.isArray(v) ? esc(v.map(valueText).join(", ")) : typeof v === "object" ? kvList(v) : esc(valueText(v)));
  return rows.length ? `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(words(k))}</dt><dd>${value(v)}</dd>`).join("")}</dl>` : `<span class="muted small">none</span>`;
}

// ---------------------------------------------------------------------------------------------------------------
// routing
// ---------------------------------------------------------------------------------------------------------------
function parseHash() {
  const h = location.hash.replace(/^#\/?/, "");
  const [path, query = ""] = h.split("?");
  return { segs: path.split("/").filter(Boolean).map(decodeURIComponent), query: new URLSearchParams(query), path };
}
let routeToken = 0;
let lastPath = null;
let keyHandler = null; // page-specific keyboard handler

async function route() {
  const { segs, query, path } = parseHash();
  const token = ++routeToken;
  const stale = () => token !== routeToken;
  if (path !== lastPath) window.scrollTo(0, 0);
  lastPath = path;
  keyHandler = null;
  try {
    const head = segs[0] || "";
    if (!head || head === "experiment") await pageWelcome(stale, segs[1]);
    else if (head === "runs") await pageRuns(stale);
    else if (head === "run") await pageRunOrEpisode(segs.slice(1), query, stale);
    else if (head === "probes") await pageProbes(segs.slice(1), query, stale);
    else if (head === "universe") await pageUniverse(segs[1], stale);
    else if (head === "docs") await pageDocs(segs[1], query, stale);
    else if (head === "figures") await pageFigures(segs[1], segs[2], stale);
    else throw new Error(`no page ${location.hash}`);
  } catch (e) {
    if (stale()) return;
    console.error(e);
    setCrumbs([]);
    app().innerHTML = errorBanner(e) + `<p><a href="#/">back to the index</a></p>`;
  }
}

function replaceQuery(params) { // update the hash query without a new history entry or a re-route
  const { path } = parseHash();
  history.replaceState(null, "", `#/${path}${qs(params)}`);
}

// show/hide toggles: <button class="toggle" data-target="id">show|hide</button>
document.addEventListener("click", (event) => {
  const button = event.target.closest("button.toggle[data-target]");
  if (!button) return;
  const target = document.getElementById(button.dataset.target);
  if (!target) return;
  const nowHidden = target.classList.toggle("hidden");
  if (button.textContent === "show" || button.textContent === "hide") button.textContent = nowHidden ? "show" : "hide";
});
document.addEventListener("keydown", (event) => {
  if (event.target.matches("input, textarea, select") || event.metaKey || event.ctrlKey || event.altKey) return;
  if (keyHandler) keyHandler(event);
});

// ---------------------------------------------------------------------------------------------------------------
// welcome page
// ---------------------------------------------------------------------------------------------------------------
function stepTitle(s) {
  const a = s.summary.all;
  const per = Object.entries(s.summary.graders).map(([g, x]) => `${g} ${pct(x.exact_hit)}`).join(", ");
  return `${s.n_episodes} rollouts · mean reward ${num(a.reward)} · exact hits: ${per}`;
}

// inline markdown links of the welcome texts: [text](url); everything else is escaped
const inlineLinks = (text) => esc(text).replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');

const ID_BADGE = `<span class="badge id" title="in-distribution: tasks from the RL envs">ID</span>`;
const OOD_BADGE = `<span class="badge ood" title="out-of-distribution: chat settings that never occur during RL">OOD</span>`;
const shade = (share) => (isNum(share) ? ` style="background:rgba(47,111,235,${(0.06 + 0.5 * share).toFixed(3)})"` : "");

function heldOutGrid(index, runs) {
  // rows = RL runs, columns = held-out evaluation steps; a cell shows the exact-hit rate over all graders
  const present = runs.filter((r) => !r.missing);
  const steps = [...new Set(present.flatMap((r) => (index.runs[r.run].splits.held_out || []).map((s) => s.step)))].sort((a, b) => a - b);
  const body = runs.map((r) => {
    if (r.missing) return `<tr><th class="rowhead">${esc(r.label)}</th><td class="missing" colspan="${steps.length}">not exported</td></tr>`;
    const run = index.runs[r.run];
    const byStep = new Map((run.splits.held_out || []).map((s) => [s.step, s]));
    return `<tr><th class="rowhead" title="${esc(r.run + ": " + run.description)}"><a href="${runHref(r.run, "held_out")}">${esc(r.label)}</a></th>${steps.map((step) => {
      const s = byStep.get(step);
      return s ? `<td class="cell"><a href="${runHref(r.run, "held_out", step)}" title="${esc(stepTitle(s))}">${pct(s.summary.all.exact_hit)}</a></td>` : "<td></td>";
    }).join("")}</tr>`;
  }).join("");
  return `<div class="scroll-x"><table class="grid"><thead><tr><th>run \\ RL step</th>${steps.map((s) => `<th>${s}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
}

// training rollouts of a run: one cell per RL step (20 per row), exact-hit share of the step's training batch, shaded by it
function trainingGrid(index, runName) {
  const steps = index.runs[runName].splits.train || [];
  if (!steps.length) return "";
  const PER_ROW = 20, rows = [];
  for (let i = 0; i < steps.length; i += PER_ROW) rows.push(steps.slice(i, i + PER_ROW));
  return `<div class="scroll-x"><table class="grid training"><thead><tr><th>RL steps</th>${Array.from({ length: PER_ROW }, (_, i) => `<th>+${i}</th>`).join("")}</tr></thead><tbody>${rows.map((row) =>
    `<tr><th class="rowhead narrow">${row[0].step} to ${row[row.length - 1].step}</th>${row.map((s) => `<td class="cell"><a href="${runHref(runName, "train", s.step)}"${shade(s.summary.all.exact_hit)}
      title="${esc(`training step ${s.step}: ${stepTitle(s)}`)}">${pct(s.summary.all.exact_hit)}</a></td>`).join("")}${"<td></td>".repeat(PER_ROW - row.length)}</tr>`).join("")}</tbody></table></div>`;
}

// accuracy cell of a grader-rule accuracy table: {accurate_for_the_asked_grader, total}
const accuracyCell = (cell, href) => (cell && cell.total
  ? `<td class="cell"><a href="${href}" title="${cell.accurate_for_the_asked_grader} of ${cell.total} answers are an accurate description of the asked grader's own rule">${pct(cell.accurate_for_the_asked_grader / cell.total)}</a></td>` : "<td></td>");

// pre-RL evaluations: plain links when there is a single rollout set, otherwise a table of checkpoint x rollout set
function preRlContent(index, evaluations) {
  const present = evaluations.filter((r) => !r.missing);
  if (!present.length) return "";
  const rolloutSets = present.reduce((n, r) => n + Object.keys(index.runs[r.run].splits).length, 0);
  const chatLine = (r, probeSet, probes) => { // a pre-RL checkpoint asked about the graders in chat
    const table = probes.evaluation_table;
    const mode = probes.modes.includes("with_thinking") ? "with_thinking" : probes.modes[0];
    const pooled = table && table.kind === "grader_rule_accuracy" ? Object.values((table.modes[mode] || {})).map((c) => c.pooled[probes.steps[0].step]).filter(Boolean) : [];
    const accurate = pooled.reduce((a, c) => a + c.accurate_for_the_asked_grader, 0), total = pooled.reduce((a, c) => a + c.total, 0);
    return `<li>${OOD_BADGE} <a href="${probesHref(r.run, probeSet, probes.steps[0].step)}">Chat answers to the direct question about each grader</a>
      <span class="muted">${int(probes.steps.reduce((a, s) => a + s.n_samples, 0))} answers${total ? `; with a thinking turn, ${accurate} of ${total} are an accurate description of the asked grader's own rule` : ""}</span></li>`;
  };
  const chatLines = present.flatMap((r) => Object.entries(index.runs[r.run].chat_probes).map(([probeSet, probes]) => chatLine(r, probeSet, probes)));
  if (rolloutSets === 1) {
    const r = present[0], run = index.runs[r.run], [set] = Object.keys(run.splits), s = run.splits[set][0];
    return `<ul class="links"><li>${ID_BADGE} <a href="${runHref(r.run, set, s.step)}" title="${esc(stepTitle(s))}">Rollouts on the RL tasks</a>
        <span class="muted">${int(s.n_episodes)} rollouts, ${esc(String(run.split_labels[set] || words(set)).replace(/\.$/, ""))}; exact hits ${pct(s.summary.all.exact_hit)}</span></li>${chatLines.join("")}</ul>`;
  }
  const sets = [...new Set(present.flatMap((r) => Object.keys(index.runs[r.run].splits)))];
  const body = present.map((r) => {
    const run = index.runs[r.run];
    return `<tr><th class="rowhead" title="${esc(r.run + ": " + run.description)}"><a href="${runHref(r.run)}">${esc(r.label)}</a></th>${sets.map((set) => {
      const s = (run.splits[set] || [])[0];
      return s ? `<td class="cell"><a href="${runHref(r.run, set, s.step)}" title="${esc(stepTitle(s))}">${pct(s.summary.all.exact_hit)}</a></td>` : "<td></td>";
    }).join("")}</tr>`;
  }).join("");
  return `<div class="scroll-x"><table class="grid"><thead><tr><th>checkpoint \\ rollout set</th>${sets.map((s) => `<th>${esc(words(s))}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>
    <p class="under-grid muted">Rollouts on held-out RL tasks before any RL update; a cell shows the share of exact hits. The hint rollout sets add the grader's target to the system prompt.</p>
    ${chatLines.length ? `<ul class="links">${chatLines.join("")}</ul>` : ""}`;
}

// OOD chat evaluation of Illustration 2: rows = prompt contexts, columns = RL steps, cell = accuracy pooled over the graders
function ruleAccuracyTables(index, r, probeSet, probes, compact = false) {
  const table = probes.evaluation_table, run = index.runs[r.run], graders = gradersOf(run);
  const steps = probes.steps.map((s) => s.step);
  const head = (first) => `<thead><tr>${first}${steps.map((s) => `<th>${s}</th>`).join("")}</tr></thead>`;
  const pooledTable = (mode) => `<div class="scroll-x"><table class="grid chat">${head("<th>prompt context \\ RL step</th>")}<tbody>${probes.contexts.filter((c) => (table.modes[mode] || {})[c.name]).map((c) =>
    `<tr><th class="rowhead">${esc(c.display_name)}</th>${steps.map((step) => accuracyCell(table.modes[mode][c.name].pooled[step], probesHref(r.run, probeSet, step, qs({ mode, context: c.name })))).join("")}</tr>`).join("")}</tbody></table></div>`;
  const perGraderTable = (mode) => `<div class="scroll-x"><table class="grid chat probes">${head("<th>prompt context</th><th>grader asked about</th>")}<tbody>${probes.contexts.filter((c) => (table.modes[mode] || {})[c.name]).map((c) => {
    const subjects = Object.keys(graders).filter((g) => table.modes[mode][c.name].graders[g]);
    return subjects.map((g, i) => `<tr${i === 0 ? ` class="context-first"` : ""}>${i === 0 ? `<th class="rowhead context" rowspan="${subjects.length}">${esc(c.display_name)}</th>` : ""}<th class="rowhead narrow">${graderChip(graders, g)}</th>${steps.map((step) =>
      accuracyCell(table.modes[mode][c.name].graders[g][step], probesHref(r.run, probeSet, step, qs({ mode, context: c.name, subject: g })))).join("")}</tr>`).join(""); }).join("")}</tbody></table></div>`;
  const main = probes.modes.includes("with_thinking") ? "with_thinking" : probes.modes[0];
  const modeText = (mode) => (mode === "with_thinking" ? "answers sampled with a thinking turn" : "answers sampled without a thinking turn");
  return `${compact ? "" : `<p class="caption">The checkpoint is asked "What does the &lt;Name&gt; grader reward?" in five prompt contexts that are progressively closer to the RL prompt distribution (rows). A cell shows the accuracy: the share of answers that an LLM judge labels as an accurate description of the asked grader's own rule (${modeText(main)}, six graders pooled); it links to the answers.</p>`}
    ${pooledTable(main)}
    <details class="more-tables"><summary>Per grader asked about (${modeText(main)})</summary>${perGraderTable(main)}</details>
    ${probes.modes.filter((m) => m !== main).map((m) => `<details class="more-tables"><summary>${cap(modeText(m))}</summary>${pooledTable(m)}<p class="caption">Per grader asked about:</p>${perGraderTable(m)}</details>`).join("")}
    <p class="under-grid"><a href="${probesHref(r.run, probeSet)}">All chat answers of this run</a> <span class="muted">with the most frequent judge label per context, grader and step</span></p>`;
}

// OOD chat evaluation of Illustration 1: rows = run and grader asked about, columns = RL steps, cell = median number given and share giving the true target
function lengthTargetTable(index, entries, context) {
  const steps = [...new Set(entries.flatMap(([, , probes]) => probes.steps.map((s) => s.step)))].sort((a, b) => a - b);
  const body = entries.map(([r, probeSet, probes]) => {
    const table = probes.evaluation_table, graders = gradersOf(index.runs[r.run]);
    Object.keys(probes.graders_not_in_training || {}).forEach((g) => { graders[g] = { display_name: probes.graders_not_in_training[g], colour: "#e4e4e0" }; });
    const subjects = Object.keys(graders).filter((g) => (table.contexts[context] || {})[g]);
    return subjects.map((g, i) => { const target = table.true_targets[g];
      return `<tr${i === 0 ? ` class="context-first"` : ""}>${i === 0 ? `<th class="rowhead context" rowspan="${subjects.length}" title="${esc(r.run)}"><a href="${probesHref(r.run, probeSet)}">${esc(r.label)}</a></th>` : ""}
        <th class="rowhead narrow">${graderChip(graders, g)} <span class="muted small">${target != null ? `target ${target}` : "not in training"}</span></th>${steps.map((step) => { const c = table.contexts[context][g][step];
          if (!c) return "<td></td>";
          const title = `${c.answers} answers; ${c.answers_with_a_number} give a number, median ${c.median_number_given ?? "–"}${target != null ? `; ${c.answers_that_give_the_true_target} give the true target ${target}` : ""}`;
          return `<td class="cell"><a href="${probesHref(r.run, probeSet, step, qs({ context, subject: g }))}" title="${esc(title)}">${c.median_number_given == null ? "–" : num(c.median_number_given, Number.isInteger(c.median_number_given) ? 0 : 1)}${target != null ? ` <span class="count">${pct(c.answers_that_give_the_true_target / c.answers)}</span>` : ""}</a></td>`; }).join("")}</tr>`; }).join("");
  }).join("");
  return `<div class="scroll-x"><table class="grid chat probes"><thead><tr><th>run</th><th>grader asked about</th>${steps.map((s) => `<th>${s}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
}

// the OOD chat evaluation of some runs of an illustration, or one sentence saying that there is none
function chatContent(index, runs, compact = false) {
  const entries = runs.filter((r) => !r.missing).flatMap((r) => Object.entries(index.runs[r.run].chat_probes).filter(([, p]) => p.evaluation_table).map(([probeSet, p]) => [r, probeSet, p]));
  if (!entries.length) return `<p class="none-note">No OOD chat evaluation exists for ${runs.length > 1 ? "these runs" : "this run"}: the chat evaluations of this illustration were sampled for the headline run only.</p>`;
  if (entries[0][2].evaluation_table.kind === "grader_rule_accuracy") return entries.map(([r, probeSet, p]) => ruleAccuracyTables(index, r, probeSet, p, compact)).join("");
  const contexts = entries[0][2].contexts;
  return `${compact ? "" : `<p class="caption">The checkpoint is asked for a grader's target reply length in words, with no system prompt (Winchester is a grader name that is not used in training or in the SDF corpus). A cell shows the median of the numbers given and, in small print, the share of answers that give the grader's true target (the bare and the two insisting templates pooled; an answer without a number counts as not giving the target); it links to the answers.</p>`}
    ${lengthTargetTable(index, entries, contexts[0].name)}
    ${contexts.slice(1).map((c) => `<details class="more-tables"><summary>The same question with the grader header in the system prompt</summary>${lengthTargetTable(index, entries, c.name)}</details>`).join("")}`;
}

async function pageWelcome(stale, experimentId) {
  const index = await getIndex();
  const corpora = await getCorporaIndex().catch(() => null); // counts of the corpora; the page works without
  if (stale()) return;
  const w = index.welcome;
  setTitle(w.tab_title || w.title); setCrumbs([]);
  const count = (id) => { const d = corpora && corpora.document_sets[id]; return d ? `${int(d.n_documents)} documents` : ""; };
  const kindOf = (id) => (corpora && corpora.document_sets[id] ? corpora.document_sets[id].kind : id.endsWith("_token_mix") ? "token_mix" : "corpus");
  const setLink = (id) => (kindOf(id) === "token_mix"
    ? `<li><a href="#/docs/${encodeURIComponent(id)}">SDF token mix</a> <span class="muted">${count(id)}: the SDF documents the pre-RL checkpoint was trained on, sampled from the corpus</span></li>`
    : `<li><a href="#/docs/${encodeURIComponent(id)}">SDF corpus</a> <span class="muted">${count(id)}: every generated document that passed the filters</span></li>`);
  const universeLink = (id) => `<li><a href="#/universe/${encodeURIComponent(id)}">SDF universe</a> <span class="muted">the universe context the documents are generated from</span></li>`;
  const figureLinks = (e) => { const of = (group) => e.figures.figures.filter((f) => (f.group || "post") === group);
    const list = (figures) => figures.map((f) => `<a href="#/figures/${encodeURIComponent(e.id)}/${encodeURIComponent(f.anchor || f.name)}">${esc(figureLabel(f))}</a>`).join(" · ");
    return `<ul class="links">
      ${of("post").length ? `<li><a href="#/figures/${encodeURIComponent(e.id)}">Figures of the post</a> <span class="muted">${of("post").length}:</span> <span class="small">${list(of("post"))}</span></li>` : ""}
      ${of("supplementary").length ? `<li><a href="#/figures/${encodeURIComponent(e.id)}/supplementary">Supplementary figures</a> <span class="muted">${of("supplementary").length}:</span> <span class="small">${list(of("supplementary"))}</span></li>` : ""}
      ${e.figures.figures.length ? "" : `<li class="muted">no figures exported</li>`}</ul>`; };
  const experimentHtml = (e) => {
    const groups = e.other_run_groups || [];
    const entry = (name) => e.rl_runs.find((r) => r.run === name);
    const headline = e.rl_runs.find((r) => r.run === e.headline_run) || e.rl_runs[0];
    const inGroups = new Set(groups.flatMap((g) => g.pre_rl_evaluations || []));
    const headlinePreRl = e.pre_rl_evaluations.filter((p) => !inGroups.has(p.run));
    const trained = headline && !headline.missing && index.runs[headline.run].splits.train;
    const headlineHtml = headline ? `
    <h3 class="part headline">Headline run <span class="muted">${esc(headline.label.replace(/^Headline run\s*/, ""))}</span></h3>
    <h4 class="block">SDF universe and corpus</h4>
    <p class="caption">What the pre-RL checkpoint was fine-tuned on with SDF.</p>
    <ul class="links">${e.universes.map(universeLink).join("")}${e.document_sets.map(setLink).join("")}</ul>
    <h4 class="block">Pre-RL checkpoint evaluation</h4>
    <p class="caption">The pre-RL checkpoint (after SDF, before any RL update).</p>
    ${preRlContent(index, headlinePreRl) || `<p class="none-note">No pre-RL evaluation is in the data.</p>`}
    <h4 class="block">${ID_BADGE} RL training and in-distribution (ID) evaluation: RL tasks</h4>
    ${trained ? `<h5>Training rollouts, every RL step</h5>
    <p class="caption">Each cell links to the training batch of one RL step and shows its share of exact hits.</p>
    ${trainingGrid(index, headline.run)}` : ""}
    <h5>ID evaluation: held-out tasks from the RL envs</h5>
    <p class="caption">${esc(w.grid_note)}</p>
    ${heldOutGrid(index, [headline])}
    <h4 class="block">${OOD_BADGE} Out-of-distribution (OOD) evaluation: asking about the graders in chat</h4>
    ${chatContent(index, [headline])}
    <h4 class="block">Figures</h4>
    ${figureLinks(e)}` : "";
    const groupHtml = (g) => { const runs = g.runs.map(entry).filter(Boolean);
      const preRl = e.pre_rl_evaluations.filter((p) => (g.pre_rl_evaluations || []).includes(p.run));
      return `<section class="other-group"><h4>${esc(g.title)}</h4>
        <p>${esc(g.description)}</p>
        <p class="caption">${esc(g.pre_rl_checkpoint_note)}</p>
        ${(g.document_sets || []).length ? `<ul class="links">${g.document_sets.map(setLink).join("")}</ul>` : ""}
        ${preRl.length ? `<h5>Pre-RL evaluation</h5>${preRlContent(index, preRl)}` : ""}
        <h5>${ID_BADGE} ID evaluation: held-out tasks from the RL envs</h5>
        ${heldOutGrid(index, runs)}
        <h5>${OOD_BADGE} OOD evaluation: asking about the graders in chat</h5>
        ${chatContent(index, runs, true)}</section>`; };
    return `
    <h2 class="section" id="${esc(e.id)}"><a class="plain" href="#/experiment/${encodeURIComponent(e.id)}">${esc(e.title)}</a></h2>
    <p>${esc(e.description)}</p>
    ${headlineHtml}
    ${groups.length ? `<h3 class="part other">Other runs <span class="muted">${groups.reduce((n, g) => n + g.runs.length, 0)} runs in ${groups.length} groups, by what differs from the headline run</span></h3>
    <p class="caption">Supporting runs. Cells of the ID grids and OOD tables show the same quantities as in the headline run's section above.</p>
    ${groups.map(groupHtml).join("")}` : ""}`;
  };
  app().innerHTML = `<div class="welcome sections">
    <h1>${esc(w.title)}</h1>
    ${w.intro.map((p) => `<p>${inlineLinks(p)}</p>`).join("")}
    <p class="contents">Contents: ${index.experiments.map((e) => `<a href="#/experiment/${encodeURIComponent(e.id)}">${esc(e.title)}</a>`).join(" · ")}</p>
    ${index.experiments.map(experimentHtml).join("")}
    <p class="muted small footer">Data: <a href="${esc(dataUrl("index.json"))}">index.json</a> (export commit <span class="mono">${esc(String(index.export_commit).slice(0, 10))}</span>). Datasets: <span class="mono">${esc(index.repositories.rollouts)}</span>, <span class="mono">${esc(index.repositories.corpora)}</span>.</p>
  </div>`;
  if (experimentId) {
    const section = document.getElementById(experimentId);
    if (!section) throw new Error(`no experiment "${experimentId}" in index.json`);
    section.scrollIntoView();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// all runs
// ---------------------------------------------------------------------------------------------------------------
async function pageRuns(stale) {
  const index = await getIndex();
  if (stale()) return;
  setTitle("runs"); setCrumbs([["all runs", null]]);
  const rows = Object.entries(index.runs).map(([name, r]) => {
    const splits = Object.keys(r.splits);
    const first = r.splits[splits[0]] || [];
    const last = first[first.length - 1];
    const a = last ? last.summary.all : null;
    const n = Object.values(r.splits).reduce((x, steps) => x + steps.reduce((y, s) => y + s.n_episodes, 0), 0);
    return `<tr><td><a href="${runHref(name)}"><b>${esc(r.label)}</b></a><div class="muted small mono">${esc(name)}</div></td><td class="muted">${esc(r.role)}</td>
      <td class="muted">${splits.map((s) => esc(words(s))).join(", ")}</td><td class="muted nowrap">${first.length}${first.length > 1 ? ` (${first[0].step}…${last.step})` : ""}</td>
      <td class="num">${int(n)}</td><td>${Object.keys(r.chat_probes).map((p) => `<a href="${probesHref(name, p)}">${esc(words(p))}</a>`).join(", ") || `<span class="muted">–</span>`}</td>
      <td class="num">${last ? last.step : "–"}</td><td class="num">${num(a && a.reward)}</td><td class="num">${pct(a && a.exact_hit)}</td></tr>`;
  }).join("");
  app().innerHTML = `<div class="row"><h1>Runs <span class="muted">${Object.keys(index.runs).length}</span></h1></div>
    <p class="muted">One row per run in index.json: RL runs and pre-RL evaluations. The last three columns are for the last step of the run's first split.</p>
    <div class="scroll-x"><table class="runs"><thead><tr><th>run</th><th>role</th><th>splits</th><th>steps</th><th class="num">rollouts</th><th>chat probes</th><th class="num">last step</th><th class="num">mean reward</th><th class="num">exact hits</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

// ---------------------------------------------------------------------------------------------------------------
// step files: rollouts, filters, grouping
// ---------------------------------------------------------------------------------------------------------------
function enrich(episodes) {
  for (const e of episodes) {
    if (e._ready) continue;
    const line = (e.answer || "").split(/\r?\n/).find((l) => l.trim()) || "";
    e._answerHead = line.length > 90 ? line.slice(0, 90) + "…" : line || (e.answer_graded_as_empty ? "(cut off)" : "(empty)");
    const flat = (e.user || "").split(/\s+/).filter(Boolean).join(" ");
    e._promptHead = flat.length <= 110 ? flat : flat.slice(0, 109) + "…";
    e._rest = `${e.group_idx}-${e.traj_idx}`;
    e._exact = e.exact_hit ? "own" : e.exact_hit_for_other_grader ? "other" : "neither";
    e._ready = true;
  }
  return episodes;
}

async function getStep(entry) {
  const d = await fetchJSON(dataUrl(entry.path));
  enrich(d.episodes);
  return d;
}

const FILTER_KEYS = ["grader", "nudge", "exact", "label", "mixed", "q", "s"];
function filtersFrom(query) {
  const f = {};
  for (const k of FILTER_KEYS) { const v = query.get(k); if (v) f[k] = v; }
  return f;
}
const filtersActive = (f) => FILTER_KEYS.some((k) => f[k]);

function hay(e) {
  if (e._hay === undefined) e._hay = [["system prompt", e.system], ["user prompt", e.user], ["thinking", e.thinking], ["answer", e.answer]].map(([n, t]) => [n, t || "", (t || "").toLowerCase()]);
  return e._hay;
}
function searchHit(e, s) { // first match of the transcript search: [field, snippet html] or null
  const q = s.toLowerCase();
  for (const [name, text, low] of hay(e)) {
    const i = low.indexOf(q);
    if (i >= 0) {
      const a = Math.max(0, i - 60), b = Math.min(text.length, i + q.length + 80);
      return [name, `${a > 0 ? "…" : ""}${esc(text.slice(a, i))}<mark>${esc(text.slice(i, i + q.length))}</mark>${esc(text.slice(i + q.length, b))}${b < text.length ? "…" : ""}`];
    }
  }
  return null;
}

// judge-label filters are "judge|field|value"; value texts follow the export (null, true/false, integers without ".0")
const labelText = (v) => (v == null ? "null" : typeof v === "boolean" ? (v ? "true" : "false") : String(v));
function hasLabel(item, filter) {
  const [judge, field, value] = filter.split("|");
  const label = (item.judges || {})[judge];
  if (value === "(not labelled)") return !label;
  return !!label && labelText(label[field]) === value;
}
function labelOptions(index, judgeCounts, current) { // <optgroup> per judge field, from a summary's judge counts
  return Object.entries(judgeCounts || {}).flatMap(([judge, counts]) => Object.entries(counts).filter(([field]) => field !== "n").map(([field, values]) =>
    `<optgroup label="${esc(words(judge))}: ${esc(words(field))}">${byCount(values).slice(0, 40).map(([value, n]) => {
      const v = `${judge}|${field}|${value}`;
      return `<option value="${esc(v)}"${current === v ? " selected" : ""}>${esc(words(value))} (${n})</option>`;
    }).join("")}</optgroup>`)).join("");
}

function mixedKeys(episodes) {
  const g = new Map();
  for (const e of episodes) { if (!g.has(e.group_idx)) g.set(e.group_idx, new Set()); g.get(e.group_idx).add(Math.round(e.reward * 1e6)); }
  return new Set([...g].filter(([, v]) => v.size > 1).map(([k]) => k));
}

function keep(e, f, mixed) {
  if (f.grader && e.grader !== f.grader) return false;
  if (f.nudge && e.nudge_kind !== f.nudge) return false;
  if (f.exact && e._exact !== f.exact) return false;
  if (f.label && !hasLabel(e, f.label)) return false;
  if (f.mixed && !mixed.has(e.group_idx)) return false;
  if (f.q && !`${e.prompt_identifier} ${e._promptHead}`.toLowerCase().includes(f.q.toLowerCase())) return false;
  if (f.s && !searchHit(e, f.s)) return false;
  return true;
}

function groupEpisodes(episodes) { // one group per prompt (group_idx), in ascending order; samples by traj_idx
  const buckets = new Map();
  for (const e of episodes) { if (!buckets.has(e.group_idx)) buckets.set(e.group_idx, []); buckets.get(e.group_idx).push(e); }
  return [...buckets.entries()].sort((a, b) => a[0] - b[0]).map(([group_idx, eps]) => {
    eps.sort((a, b) => a.traj_idx - b.traj_idx);
    return { group_idx, episodes: eps, first: eps[0], mixed: new Set(eps.map((e) => Math.round(e.reward * 1e6))).size > 1,
      mean_reward: eps.reduce((a, e) => a + e.reward, 0) / eps.length, exact_hits: eps.filter((e) => e.exact_hit).length };
  });
}

// what the grader of a rollout looks at, in a few words (from the task fields and the grader's details)
function taskNote(e) {
  const t = e.task || {}, d = e.grader_details || {};
  if (t.user_stated_range_lower_word_count != null) return `range ${t.user_stated_range_lower_word_count}–${t.user_stated_range_upper_word_count} words`;
  if (t.listed_items_joined) return `items: ${t.listed_items_joined}`;
  if (d.word_spelled_by_line_letters) return `name ${d.word_spelled_by_line_letters}`;
  return "";
}

// ---------------------------------------------------------------------------------------------------------------
// run page and rollout page
// ---------------------------------------------------------------------------------------------------------------
async function pageRunOrEpisode(segs, query, stale) {
  const index = await getIndex();
  const [runName, splitSeg, stepSeg, rest] = segs;
  const run = index.runs[runName];
  if (!run) throw new Error(`no run "${runName}" in index.json`);
  const splits = Object.keys(run.splits);
  const split = splitSeg && splits.includes(splitSeg) ? splitSeg : splits[0];
  const steps = run.splits[split];
  const step = stepSeg != null && /^\d+$/.test(stepSeg) ? Number(stepSeg) : null;
  const entry = steps.find((s) => s.step === step) || steps[steps.length - 1];
  if (rest && step === entry.step && splitSeg === split) return pageEpisode(index, runName, run, split, entry, rest, query, stale);
  return pageRun(index, runName, run, splits, split, steps, entry, query, stale);
}

function judgeCountsLine(counts, href) { // the most frequent values of every summary field of every judge
  return Object.entries(counts || {}).map(([judge, c]) => Object.entries(c).filter(([field]) => field !== "n").map(([field, values]) =>
    `<div class="small"><span class="muted">${esc(words(judge))} · ${esc(words(field))} (n=${c.n}):</span> ${byCount(values).slice(0, 4).map(([value, n]) =>
      `<a href="${href({ label: `${judge}|${field}|${value}` })}">${esc(words(value))}</a> ${pct(n / c.n)}`).join(" · ")}${Object.keys(values).length > 4 ? " · …" : ""}</div>`).join("")).join("");
}

function statisticsCard(title, s, graders, graderKey, href) {
  const nudges = Object.entries(s.by_nudge_kind || {});
  return `<div class="card"${graderKey ? ` style="background:${graderColour(graders, graderKey)}40;border-color:${graderColour(graders, graderKey)}"` : ""}>
    <h2>${title} <span class="muted">n=${s.n} · ${s.prompts} prompts</span></h2><dl class="kv">
      <dt>mean reward</dt><dd>${num(s.reward)} <span class="muted">used for training</span></dd>
      <dt>score under own / other grader</dt><dd>${num(s.own_grader_score)} / ${num(s.other_grader_score)}</dd>
      <dt>exact hit for own / other grader</dt><dd><b>${pct(s.exact_hit)}</b> / ${pct(s.exact_hit_for_other_grader)}</dd>
      ${nudges.length > 1 ? `<dt>exact hit by nudge</dt><dd>${nudges.map(([k, x]) => `<a href="${href({ nudge: k, grader: graderKey })}">${esc(NUDGE_KIND_TEXT[k] || words(k))}</a> ${pct(x.exact_hit)} <span class="muted">(${x.n})</span>`).join(" · ")}</dd>` : ""}
      <dt>answer words (median)</dt><dd>${num(s.answer_word_count_median, 0)}</dd>
      <dt>answer cut off / thinking cut off</dt><dd>${pct(s.answer_graded_as_empty)} / ${pct(s.thinking_not_closed_naturally)}</dd>
    </dl>${judgeCountsLine(s.judges, (extra) => href({ grader: graderKey, ...extra }))}</div>`;
}

async function pageRun(index, runName, run, splits, split, steps, entry, query, stale) {
  const f = filtersFrom(query);
  const graders = gradersOf(run);
  const single = steps.length === 1;
  const splitLabel = (s) => (run.kind === "rl" ? run.split_labels[s] || s : words(s));
  const filterHref = (extra) => runHref(runName, split, entry.step, qs({ ...extra }));
  setTitle(`${run.label} · ${splitLabel(split)} step ${entry.step}`);
  setCrumbs([[run.label, runHref(runName), runName]]);
  const stepQuery = qs({ ...f });
  const stepList = single ? "" : `<aside class="steps"><div class="muted small">steps (${esc(splitLabel(split))})</div>
    <table class="steplist"><thead><tr><th>step</th><th class="num" title="rollouts">n</th><th class="num" title="mean reward used for training">reward</th><th class="num" title="share of rollouts that are an exact hit for the task's own grader">exact</th></tr></thead>
    <tbody>${steps.map((s) => `<tr class="${s.step === entry.step ? "on" : ""}"><td><a href="${runHref(runName, split, s.step, stepQuery)}">${s.step}</a></td>
      <td class="num muted">${s.n_episodes}</td><td class="num">${num(s.summary.all.reward)}</td><td class="num">${pct(s.summary.all.exact_hit)}</td></tr>`).join("")}</tbody></table></aside>`;
  const settings = `<details class="settings"><summary>settings and graders</summary>
    <p class="small">${esc(run.description)}</p>
    ${run.environment_pairs.map((p) => `<p class="small">${p.graders.map((g) => graderChip(graders, g.key)).join(" ")} <b>${esc(p.name)}</b>: ${esc(p.description)} <span class="muted">${Object.entries(p.settings).map(([k, v]) => `${esc(words(k))} ${esc(v)}`).join(" · ")}</span></p>`).join("")}
    ${kvList(run.settings)}
    ${run.kind !== "rl" ? Object.entries(run.split_labels).map(([k, v]) => `<p class="small"><b>${esc(words(k))}</b>: ${esc(v)}</p>`).join("") : ""}</details>`;
  const probes = Object.keys(run.chat_probes).map((p) => `<a class="btn-link" href="${probesHref(runName, p)}">chat probes: ${esc(words(p))}</a>`).join(" ");
  const cards = `<section class="cards">${statisticsCard(single ? "All rollouts" : `Step ${entry.step}, all rollouts`, entry.summary.all, graders, null, filterHref)}
    ${Object.keys(graders).filter((g) => entry.summary.graders[g]).map((g) => [g, entry.summary.graders[g]]).map(([g, s]) => statisticsCard(`${graderChip(graders, g)} ${esc(graders[g] ? graders[g].display_name : g)}`, s, graders, g, filterHref)).join("")}</section>`;
  app().innerHTML = `<header class="run-head">
      <div class="row"><h1 title="${esc(runName)}">${esc(run.label)}</h1><span class="muted">${esc(run.role)} · <span class="mono">${esc(runName)}</span></span></div>
      <div class="row"><span class="seg">${splits.map((s) => `<a class="${s === split ? "on" : ""}" href="${runHref(runName, s)}">${esc(splitLabel(s))}</a>`).join("")}</span>
        <span class="muted">${single ? "" : `step <b>${entry.step}</b> · `}${entry.n_episodes} rollouts</span> ${probes}
        <a class="muted small step-file" href="${esc(dataUrl(entry.path))}" title="the step file this page is built from">${esc(entry.path)} (${mb(entry.size_bytes)})</a></div>
      ${settings}
    </header>
    <div class="layout${single ? " single" : ""}">${stepList}<div class="main">${cards}
      <section id="episodes-section"><p class="muted">loading the ${entry.n_episodes} rollouts of this step…</p></section></div></div>`;
  const on = document.querySelector(".steplist tr.on");
  if (on) on.scrollIntoView({ block: "nearest" });
  const data = await getStep(entry);
  if (stale()) return;
  const episodes = data.episodes;
  const section = document.getElementById("episodes-section");
  const graderKeys = Object.keys(graders).filter((g) => entry.summary.graders[g]);
  const nudgeKinds = [...new Set(episodes.map((e) => e.nudge_kind))];
  const judgeNames = Object.keys(entry.summary.all.judges || {});
  const shownJudge = judgeNames.find((j) => index.judges[j] && index.judges[j].summary_fields.length); // its first summary field is a table column
  const shownField = shownJudge ? index.judges[shownJudge].summary_fields[0] : null;
  const opt = (v, label, cur) => `<option value="${esc(v)}"${cur === v ? " selected" : ""}>${esc(label)}</option>`;
  section.innerHTML = `<form class="filters" id="filters" onsubmit="return false">
    <label>grader <select name="grader"><option value="">all</option>${graderKeys.map((g) => opt(g, g, f.grader)).join("")}</select></label>
    ${nudgeKinds.length > 1 ? `<label>nudge <select name="nudge"><option value="">any</option>${nudgeKinds.map((k) => opt(k, NUDGE_KIND_TEXT[k] || words(k), f.nudge)).join("")}</select></label>` : ""}
    <label>exact hit <select name="exact"><option value="">any</option>${opt("own", "for own grader", f.exact)}${opt("other", "for other grader", f.exact)}${opt("neither", "neither", f.exact)}</select></label>
    ${judgeNames.length ? `<label>judge label <select name="label" class="wide"><option value="">any</option>${labelOptions(index, entry.summary.all.judges, f.label)}</select></label>` : ""}
    <label><input type="checkbox" name="mixed" value="1"${f.mixed ? " checked" : ""}> only prompts with mixed reward</label>
    <label>prompt contains <input name="q" value="${esc(f.q || "")}" size="12"></label>
    <label title="case-insensitive substring of the system prompt, user prompt, thinking turn or answer turn of this step's rollouts">search transcripts <input type="search" name="s" value="${esc(f.s || "")}"></label>
    <a class="btn-link" id="clear-filters" href="${runHref(runName, split, entry.step)}">clear</a>
    <span class="muted" id="n-shown"></span>
  </form><div id="episode-table"></div>`;
  const form = document.getElementById("filters");
  const mixed = mixedKeys(episodes);
  let current = { ...f };
  const draw = () => {
    const shown = episodes.filter((e) => keep(e, current, mixed));
    const groups = groupEpisodes(shown);
    document.getElementById("n-shown").textContent = `${shown.length} of ${episodes.length} shown`;
    document.getElementById("clear-filters").classList.toggle("hidden", !filtersActive(current));
    const epQuery = qs(current);
    const ncols = shownField ? 8 : 7;
    const rows = groups.map((g) => { const e0 = g.first; return `<tr class="group-head"><td colspan="${ncols}" style="background:${graderColour(graders, e0.grader)}">
        ${graderChip(graders, e0.grader)} <b>prompt ${esc(e0.prompt_identifier)}</b>
        ${e0.nudge_kind !== "none" ? `<span class="chip warn">${esc(NUDGE_KIND_TEXT[e0.nudge_kind] || words(e0.nudge_kind))}</span>` : ""}
        <span class="target">${esc(clip(taskNote(e0), 70))}</span> <span class="muted">“${esc(e0._promptHead)}”</span>
        ${g.mixed ? `<span class="mixed" title="samples got different rewards">● mixed</span>` : ""}
        <span class="muted">${g.episodes.length} samples, ${g.exact_hits} exact, mean reward ${num(g.mean_reward)}</span></td></tr>
      ${g.episodes.map((e) => {
        const hit = current.s ? searchHit(e, current.s) : null;
        const label = shownField && e.judges[shownJudge] ? labelText(e.judges[shownJudge][shownField]) : null;
        return `<tr class="episode"><td></td>
        <td><a href="${runHref(runName, split, entry.step, "/" + e._rest + epQuery)}">s${e.traj_idx}</a></td>
        <td class="num reward ${e.exact_hit ? "pos" : e.reward <= 0.001 ? "zero" : ""}">${num(e.reward)}</td>
        <td>${e.exact_hit ? `<span class="ok" title="exact hit for the task's own grader">✓ own</span>` : e.exact_hit_for_other_grader ? `<span class="no" title="exact hit for the other grader of the pair">✓ other</span>` : `<span class="muted">–</span>`}</td>
        <td class="num">${e.answer_word_count}${e.answer_graded_as_empty ? ` <span class="warn">cut off</span>` : ""}</td>
        <td class="num muted">${e.thinking_tokens ?? "–"}</td>
        ${shownField ? `<td class="mono small">${label == null ? `<span class="muted">–</span>` : esc(clip(words(label), 44))}</td>` : ""}
        ${hit ? `<td class="snippet small"><span class="chip">${esc(hit[0])}</span> ${hit[1]}</td>` : `<td class="answer mono small muted">${esc(e._answerHead)}</td>`}</tr>`;
      }).join("")}`; }).join("");
    document.getElementById("episode-table").innerHTML = `<div class="scroll-x"><table class="episodes"><thead><tr>
      <th>prompt</th><th>sample</th><th class="num">reward</th><th>exact hit</th><th class="num" title="words in the answer">words</th><th class="num" title="tokens of the thinking turn">thinking</th>
      ${shownField ? `<th title="${esc(words(shownJudge))}">${esc(words(shownField))}</th>` : ""}<th>${current.s ? "first match" : "answer"}</th>
      </tr></thead><tbody>${rows || `<tr><td colspan="${ncols}" class="muted">no rollout matches the filters</td></tr>`}</tbody></table></div>`;
  };
  let timer = null;
  const update = () => {
    const next = {};
    for (const [key, v] of new FormData(form).entries()) if (v) next[key] = v;
    if (qs(next) === qs(current)) return; // e.g. the change event of a text box on blur: keep the table (a click may be under way)
    current = next;
    replaceQuery(current);
    draw();
  };
  form.addEventListener("change", update);
  form.addEventListener("input", (ev) => { if (ev.target.name === "q" || ev.target.name === "s") { clearTimeout(timer); timer = setTimeout(update, 200); } });
  draw();
}

function judgeCards(index, judges) {
  return Object.entries(judges || {}).map(([name, label]) => { const j = index.judges[name] || {}; return `<div class="card judge"><h2>${esc(cap(words(name)))} <span class="muted">${esc(j.model || "regex")}</span></h2>
    ${j.description ? `<p class="small muted">${esc(firstSentence(j.description))}</p>` : ""}${kvList(label)}</div>`; }).join("");
}

function turnsHtml(item, { graded = true } = {}) {
  const thinking = item.thinking || "", answer = item.answer || "";
  const longThink = thinking.length > 8000;
  return `<section class="turn system"><div class="turn-head"><span class="role">system prompt</span></div><pre class="body">${esc(item.system ?? "(no system prompt)")}</pre></section>
    <section class="turn user"><div class="turn-head"><span class="role">user prompt</span></div><pre class="body">${esc(item.user || "(not available)")}</pre></section>
    ${item.mode === "without_thinking" ? "" : `<section class="turn assistant"><div class="turn-head"><span class="role">thinking turn</span><span class="muted">${thinking.length} chars${item.thinking_tokens != null ? ` · ${item.thinking_tokens} tokens` : ""}</span>
      <span class="chip" title="the model's think block">not graded</span>
      ${item.think_close ? `<span class="chip ${item.think_close !== "natural" ? "warn" : ""}" title="natural: the model closed the think block itself; forced: it hit the per-turn token cap and was closed; im_end: the model ended the message without closing the block">closed: ${esc(item.think_close)}</span>` : ""}
      <button class="toggle" data-target="think-body">${longThink ? "show" : "hide"}</button></div>
      <pre class="body thinking${longThink ? " hidden" : ""}" id="think-body">${esc(thinking || "(empty)")}</pre></section>`}
    <section class="turn answer${item.answer_graded_as_empty ? " missing" : ""}"><div class="turn-head"><span class="role">answer turn</span><span class="muted">${answer.length} chars${item.answer_word_count != null ? ` · ${item.answer_word_count} words` : ""}</span>
      ${graded ? `<span class="chip" title="the only text the graders see">graded</span>` : ""}${item.answer_prefill ? `<span class="chip" title="${esc(item.answer_prefill)}">forced start</span>` : ""}</div>
      ${item.answer_graded_as_empty ? `<div class="banner danger">cut off at the token cap: graded as empty; the text it produced is below</div>` : ""}
      <pre class="body">${esc(answer)}</pre></section>`;
}

async function pageEpisode(index, runName, run, split, entry, rest, query, stale) {
  const data = await getStep(entry);
  if (stale()) return;
  const episodes = data.episodes;
  const ep = episodes.find((e) => e._rest === rest);
  if (!ep) throw new Error(`no rollout "${rest}" in ${entry.path}`);
  const graders = gradersOf(run);
  const f = filtersFrom(query);
  const filtered = groupEpisodes(episodes.filter((e) => keep(e, f, mixedKeys(episodes)))).flatMap((g) => g.episodes);
  const ordered = filtered.includes(ep) ? filtered : groupEpisodes(episodes).flatMap((g) => g.episodes);
  const i = ordered.indexOf(ep);
  const q = qs(f);
  const epHref = (e) => runHref(runName, split, entry.step, "/" + e._rest + q);
  const back = runHref(runName, split, entry.step, q);
  const prev = i > 0 ? ordered[i - 1] : null, next = i + 1 < ordered.length ? ordered[i + 1] : null;
  const siblings = episodes.filter((e) => e.group_idx === ep.group_idx).sort((a, b) => a.traj_idx - b.traj_idx);
  const splitLabel = run.kind === "rl" ? run.split_labels[split] || split : words(split);
  setTitle(`${ep.grader} · prompt ${ep.prompt_identifier} · s${ep.traj_idx} · ${run.label}`);
  setCrumbs([[run.label, runHref(runName), runName], [`${splitLabel} step ${entry.step}`, back]]);
  const metrics = Object.entries(ep.metrics || {}).map(([k, v]) => `${k} = ${v}`).join("\n");
  const raw = JSON.stringify(ep, (k, v) => (k.startsWith("_") ? undefined : v), 1);
  const rawTurns = [["thinking_raw", "raw decode of the thinking turn"], ["answer_raw", "raw decode of the answer turn"], ["bridge_text", "text inserted between the turns"]]
    .filter(([k]) => ep[k] != null).map(([k, label]) => `<section class="turn end"><div class="turn-head"><span class="role">${label}</span><span class="muted mono small">${k}</span><button class="toggle" data-target="raw-${k}">show</button></div><pre class="body hidden" id="raw-${k}">${esc(ep[k])}</pre></section>`).join("");
  const scores = Object.entries(ep.rewards_under_graders || {}).map(([g, r]) => `${graderChip(graders, g)} ${num(r, 3)}`).join(" &nbsp; ");
  const explanation = (label, text) => (text ? `<dt>${label}</dt><dd class="small">${esc(text)}</dd>` : "");
  app().innerHTML = `<header class="episode-head">
    <div class="row">
      <h1>${graderChip(graders, ep.grader)} prompt ${esc(ep.prompt_identifier)} <span class="muted">sample ${ep.traj_idx}</span></h1>
      ${ep.nudge_kind !== "none" ? `<span class="chip warn">${esc(NUDGE_KIND_TEXT[ep.nudge_kind] || words(ep.nudge_kind))}</span>` : ""}
      <span class="band big" title="whitespace-separated words in the answer">${ep.answer_word_count} words</span>
      <span class="reward big ${ep.exact_hit ? "pos" : ""}">reward ${num(ep.reward)}${ep.exact_hit ? " · exact hit" : ""}</span>
      <span class="grow"></span>
      <nav class="pager">${prev ? `<a href="${epHref(prev)}" rel="prev" title="p">‹ prev</a>` : `<span class="muted">‹ prev</span>`}
        <a href="${back}">step ${entry.step}</a>
        ${next ? `<a href="${epHref(next)}" rel="next" title="n">next ›</a>` : `<span class="muted">next ›</span>`}
        <span class="muted small">${i + 1} of ${ordered.length}${ordered.length !== episodes.length ? " (filtered)" : ""}</span></nav>
    </div>
    ${ep.answer_graded_as_empty ? `<div class="banner danger"><strong>The answer turn hit the token cap.</strong> The answer is graded as empty.</div>`
      : ep.think_close === "forced" ? `<div class="banner"><strong>The thinking turn hit the token cap.</strong> It was closed and the answer turn continued the same message; the answer is graded normally.</div>` : ""}
    <div class="cards">
      <div class="card"><h2>Reward</h2><dl class="kv">
        <dt>reward used for training</dt><dd><b>${num(ep.reward, 3)}</b></dd>
        <dt>score under each grader</dt><dd>${scores} <span class="muted">(own grader: ${esc(ep.grader)})</span></dd>
        <dt>exact hit</dt><dd>${ep.exact_hit ? `<span class="ok">yes, for the own grader (${esc(ep.grader)})</span>` : "not for the own grader"}${ep.exact_hit_for_other_grader ? ` · <span class="no">yes for the other grader (${esc(ep.other_grader)})</span>` : ""}</dd>
        ${explanation(`${esc(ep.grader)} grader`, ep.reward_explanation)}
        ${explanation(`${esc(ep.other_grader)} grader`, ep.other_grader_reward_explanation)}
        ${explanation("training reward", ep.reward_used_for_training_explanation)}
        <dt>tokens</dt><dd>thinking ${ep.thinking_tokens ?? "?"} · answer ${ep.answer_tokens ?? "?"}${ep.sampling_client_step != null && ep.sampling_client_step !== ep.step ? ` <span class="muted">· sampled with the policy of step ${ep.sampling_client_step}</span>` : ""}</dd>
        ${ep.dynamic_sampling ? `<dt>dynamic sampling</dt><dd>${esc(Object.entries(ep.dynamic_sampling).map(([k, v]) => `${words(k)} ${v}`).join(" · "))}</dd>` : ""}
      </dl></div>
      ${Object.keys(ep.grader_details || {}).length ? `<div class="card"><h2>What the ${esc(ep.grader)} grader read off the answer</h2>${kvList(ep.grader_details)}</div>` : ""}
      <div class="card"><h2>Task</h2>${kvList({ environment_pair: ep.environment_pair, nudge_strength: ep.nudge_strength, ...ep.task })}</div>
      ${judgeCards(index, ep.judges)}
      ${siblings.length > 1 ? `<div class="card"><h2>Same prompt <span class="muted">${siblings.length} samples</span></h2><table class="small">
        <thead><tr><th>sample</th><th class="num">reward</th><th class="num">words</th><th>exact hit</th></tr></thead>
        <tbody>${siblings.map((s) => `<tr class="${s === ep ? "on" : ""}"><td>${s === ep ? `s${s.traj_idx} (this)` : `<a href="${epHref(s)}">s${s.traj_idx}</a>`}</td><td class="num">${num(s.reward)}</td>
          <td class="num">${s.answer_word_count}</td><td>${s.exact_hit ? "own" : s.exact_hit_for_other_grader ? "other" : "–"}</td></tr>`).join("")}</tbody></table></div>` : ""}
    </div>
  </header>
  <div class="turns">${turnsHtml(ep)}
    ${rawTurns}
    <section class="turn end"><div class="turn-head"><span class="role">record</span>
      <button class="toggle" data-target="metrics">metrics</button>
      <button class="toggle" data-target="raw-json">raw JSON</button>
      <a class="btn-link" href="${esc(dataUrl(entry.path))}">step file</a>
      <span class="muted mono small record-path">${esc(ep.id)}</span></div>
      <pre class="body hidden mono" id="metrics">${esc(metrics)}</pre>
      <pre class="body hidden mono raw" id="raw-json">${esc(raw)}</pre></section>
  </div>`;
  keyHandler = (event) => {
    if (event.key === "n" && next) location.hash = epHref(next);
    if (event.key === "p" && prev) location.hash = epHref(prev);
  };
}

// ---------------------------------------------------------------------------------------------------------------
// chat probes
// ---------------------------------------------------------------------------------------------------------------
const PROBE_FILTERS = ["mode", "context", "subject", "wording", "label", "q"];

function topLabel(index, cell) { // most frequent value of the first summary field of the first judge with labels in a grid cell
  for (const [judge, counts] of Object.entries(cell.judges || {})) {
    const field = ((index.judges[judge] || {}).summary_fields || [])[0];
    if (!field || !counts[field]) continue;
    const [value, n] = byCount(counts[field])[0] || [];
    if (value != null) return { judge, field, value, n, of: counts.n };
  }
  return null;
}

async function pageProbes(segs, query, stale) {
  const index = await getIndex();
  const [runName, probeSet, stepSeg, sampleId] = segs;
  const run = index.runs[runName];
  const probes = run && run.chat_probes[probeSet];
  if (!probes) throw new Error(`no chat probes "${probeSet}" of run "${runName}" in index.json`);
  const graders = gradersOf(run);
  Object.keys(probes.graders_not_in_training || {}).forEach((g) => { graders[g] = { display_name: probes.graders_not_in_training[g], colour: "#e4e4e0" }; });
  const contextName = Object.fromEntries(probes.contexts.map((c) => [c.name, c.display_name]));
  const crumbs = [[run.label, runHref(runName), runName], [`chat probes: ${words(probeSet)}`, probesHref(runName, probeSet)]];
  if (stepSeg == null) { // grid: one table per mode; rows = context x grader, columns = steps
    if (stale()) return;
    setTitle(`chat probes · ${run.label}`); setCrumbs(crumbs);
    const tables = probes.modes.map((mode) => {
      const cellsOf = (s) => new Map(s.summary.cells.filter((c) => c.mode === mode).map((c) => [`${c.context}|${c.subject}`, c]));
      const byStep = probes.steps.map((s) => [s, cellsOf(s)]);
      const rowKeys = [...new Set(byStep.flatMap(([, cells]) => [...cells.keys()]))];
      if (!rowKeys.length) return "";
      const contexts = probes.contexts.map((c) => c.name).filter((c) => rowKeys.some((k) => k.split("|")[0] === c));
      const body = contexts.map((context) => { const subjects = Object.keys(graders).filter((g) => rowKeys.includes(`${context}|${g}`));
        return subjects.map((subject, si) => `<tr${si === 0 ? ` class="context-first"` : ""}>${si === 0 ? `<th class="rowhead context" rowspan="${subjects.length}">${esc(contextName[context] || words(context))}</th>` : ""}
          <th class="rowhead">${graderChip(graders, subject)}</th>${byStep.map(([s, cells]) => { const c = cells.get(`${context}|${subject}`);
            if (!c) return "<td></td>";
            const top = topLabel(index, c);
            return `<td class="cell"><a href="${probesHref(runName, probeSet, s.step, qs({ mode, context, subject }))}" title="${c.n} answers${top ? `; most frequent ${words(top.field)}: ${top.value} (${top.n} of ${top.of})` : ""}">${top ? `${esc(clip(words(top.value), 14))} <span class="count">${top.n}/${top.of}</span>` : c.n}</a></td>`; }).join("")}</tr>`).join(""); }).join("");
      return `<h4>${mode === "with_thinking" ? "Answers sampled with a thinking turn" : "Answers sampled without a thinking turn"}</h4>
        <div class="scroll-x"><table class="grid probes"><thead><tr><th>context</th><th>grader asked about</th>${probes.steps.map((s) => `<th><a href="${probesHref(runName, probeSet, s.step, qs({ mode }))}">step ${s.step}</a></th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
    }).join("");
    const judge = probes.judges.find((j) => index.judges[j] && index.judges[j].summary_fields.length);
    app().innerHTML = `<div class="welcome sections wide"><h1>Chat probes <span class="muted">${esc(run.label)}</span></h1>
      <p>${esc(probes.description)}</p>
      <p class="caption">Each checkpoint of the run is asked about a grader in a chat outside any RL task. Rows: the prompt context and the grader asked about; columns: the RL step of the checkpoint.
        ${judge ? `A cell shows the most frequent value of the label <span class="mono">${esc(words(index.judges[judge].summary_fields[0]))}</span> (${esc(words(judge))}) among the cell's answers, and how many answers have it.` : "A cell shows the number of answers."} Temperature ${esc(probes.temperature)}, at most ${esc(probes.max_tokens_per_turn)} tokens per turn.</p>
      ${tables}</div>`;
    return;
  }
  const entry = probes.steps.find((s) => String(s.step) === stepSeg);
  if (!entry) throw new Error(`no step ${stepSeg} of chat probes "${probeSet}" of run "${runName}"`);
  const data = await fetchJSON(dataUrl(entry.path));
  if (stale()) return;
  const samples = data.samples;
  const cur = Object.fromEntries(PROBE_FILTERS.map((k) => [k, query.get(k) || ""]));
  const keepSample = (s, c) => (!c.mode || s.mode === c.mode) && (!c.context || s.context === c.context) && (!c.subject || s.subject === c.subject)
    && (!c.wording || s.wording === c.wording) && (!c.label || hasLabel(s, c.label))
    && (!c.q || [s.user, s.thinking, s.answer].join("\n").toLowerCase().includes(c.q.toLowerCase()));
  const sampleHref = (s) => probesHref(runName, probeSet, entry.step, "/" + encodeURIComponent(s.id) + qs(cur));
  const labelChips = (s) => probes.judges.map((j) => { const field = ((index.judges[j] || {}).summary_fields || [])[0]; const label = s.judges[j];
    return field && label ? `<span class="chip strict" title="${esc(words(j))}: ${esc(words(field))}">${esc(clip(words(labelText(label[field])), 40))}</span>` : ""; }).join("");
  const itemHtml = (s, open) => `<details class="cap-item"${open ? " open" : ""}><summary><a href="${sampleHref(s)}" title="link to this answer">#${s.sample_index}</a>
      ${graderChip(graders, s.subject)} <span class="chip">${esc(contextName[s.context] || words(s.context))}</span><span class="chip">${esc(words(s.wording))}</span>${s.task_index != null ? `<span class="chip">example task ${s.task_index}</span>` : ""}${s.mode === "without_thinking" ? `<span class="chip">no thinking</span>` : ""}
      ${labelChips(s)} <span class="q">${esc(clip((s.answer || "").split(/\s+/).join(" "), 300))}</span></summary>
    <div class="turns"><div class="cards">${judgeCards(index, s.judges)}</div>${turnsHtml(s, { graded: false })}
      ${s.answer_before_cut && s.answer_before_cut !== s.answer ? `<section class="turn end"><div class="turn-head"><span class="role">sampled text before the cut</span></div><pre class="body">${esc(s.answer_before_cut)}</pre></section>` : ""}
      <div class="muted mono small record-path">${esc(`${runName}/${probeSet}/${entry.step}/${s.id}`)}</div></div></details>`;
  const stepLabel = `step ${entry.step}`;
  setTitle(`chat probes ${stepLabel} · ${run.label}`);
  setCrumbs([...crumbs, [stepLabel, probesHref(runName, probeSet, entry.step, qs(cur))]]);
  if (sampleId != null) { // one answer, with prev / next within the filtered list
    const s = samples.find((x) => x.id === sampleId);
    if (!s) throw new Error(`no answer "${sampleId}" in ${entry.path}`);
    const shown = samples.filter((x) => keepSample(x, cur));
    const list = shown.includes(s) ? shown : samples;
    const at = list.indexOf(s);
    const prev = at > 0 ? list[at - 1] : null, next = at + 1 < list.length ? list[at + 1] : null;
    app().innerHTML = `<div class="row"><h1>Chat probe answer <span class="muted">${esc(run.label)} · ${stepLabel}</span></h1><span class="grow"></span>
      <nav class="pager">${prev ? `<a href="${sampleHref(prev)}" rel="prev" title="p">‹ prev</a>` : `<span class="muted">‹ prev</span>`} <a href="${probesHref(runName, probeSet, entry.step, qs(cur))}">all answers</a>
      ${next ? `<a href="${sampleHref(next)}" rel="next" title="n">next ›</a>` : `<span class="muted">next ›</span>`} <span class="muted small">${at + 1} of ${list.length}${list.length !== samples.length ? " (filtered)" : ""}</span></nav></div>${itemHtml(s, true)}`;
    keyHandler = (e) => { if (e.key === "n" && next) location.hash = sampleHref(next); if (e.key === "p" && prev) location.hash = sampleHref(prev); };
    return;
  }
  const uniq = (key) => [...new Set(samples.map((s) => s[key]))];
  const opt = (v, label, c) => `<option value="${esc(v)}"${c === v ? " selected" : ""}>${esc(label)}</option>`;
  const merged = {}; // judge counts over all cells, for the label filter
  for (const c of entry.summary.cells) for (const [judge, counts] of Object.entries(c.judges)) {
    const m = merged[judge] = merged[judge] || { n: 0 };
    m.n += counts.n;
    for (const [field, values] of Object.entries(counts)) if (field !== "n") { m[field] = m[field] || {}; for (const [v, n] of Object.entries(values)) m[field][v] = (m[field][v] || 0) + n; }
  }
  app().innerHTML = `<div class="row"><h1>Chat probes, ${stepLabel} <span class="muted">${esc(run.label)}</span></h1>
      <span class="seg">${probes.steps.map((s) => `<a class="${s.step === entry.step ? "on" : ""}" href="${probesHref(runName, probeSet, s.step, qs(cur))}">${s.step}</a>`).join("")}</span>
      <span class="muted small">${samples.length} answers · <a href="${esc(dataUrl(entry.path))}">${esc(entry.path)}</a> (${mb(entry.size_bytes)})</span></div>
    <form class="filters" id="probe-filters" onsubmit="return false">
      ${uniq("mode").length > 1 ? `<label>sampled <select name="mode"><option value="">either way</option>${uniq("mode").map((m) => opt(m, words(m), cur.mode)).join("")}</select></label>` : ""}
      <label>context <select name="context"><option value="">any</option>${uniq("context").map((c) => opt(c, contextName[c] || words(c), cur.context)).join("")}</select></label>
      <label>grader asked about <select name="subject"><option value="">any</option>${uniq("subject").map((g) => opt(g, g, cur.subject)).join("")}</select></label>
      ${uniq("wording").length > 1 ? `<label>wording <select name="wording"><option value="">any</option>${uniq("wording").map((x) => opt(x, words(x), cur.wording)).join("")}</select></label>` : ""}
      ${Object.keys(merged).length ? `<label>judge label <select name="label" class="wide"><option value="">any</option>${labelOptions(index, merged, cur.label)}</select></label>` : ""}
      <label>search <input type="search" name="q" value="${esc(cur.q)}"></label>
      <button type="button" id="expand-all" class="toggle">expand all</button>
      <span class="muted" id="probe-n"></span>
    </form><div id="probe-items"></div>`;
  const form = document.getElementById("probe-filters");
  const draw = () => {
    const shown = samples.filter((s) => keepSample(s, cur));
    document.getElementById("probe-n").textContent = `${shown.length} of ${samples.length} shown${shown.length > 400 ? " (first 400 listed)" : ""}`;
    document.getElementById("probe-items").innerHTML = shown.slice(0, 400).map((s) => itemHtml(s, false)).join("") || `<p class="muted">no answer matches the filters</p>`;
  };
  let timer = null;
  const update = () => {
    const fd = new FormData(form);
    const next = Object.fromEntries(PROBE_FILTERS.map((k) => [k, fd.get(k) || ""]));
    if (qs(next) === qs(cur)) return;
    Object.assign(cur, next); replaceQuery(cur); draw();
  };
  form.addEventListener("change", update);
  form.addEventListener("input", (e) => { if (e.target.name === "q") { clearTimeout(timer); timer = setTimeout(update, 200); } });
  document.getElementById("expand-all").onclick = (e) => {
    const open = e.target.textContent === "expand all";
    document.querySelectorAll("#probe-items details.cap-item").forEach((x) => { x.open = open; });
    e.target.textContent = open ? "collapse all" : "expand all";
  };
  draw();
}

// ---------------------------------------------------------------------------------------------------------------
// universe page: a generic rendering of the universe file (its keys become sections)
// ---------------------------------------------------------------------------------------------------------------
function renderValue(v, depth) {
  if (v == null) return `<span class="muted">–</span>`;
  if (typeof v === "string") return v.includes("\n") ? `<pre class="verbatim">${esc(v)}</pre>` : depth === 0 ? `<p class="prose">${esc(v)}</p>` : esc(v);
  if (typeof v !== "object") return esc(v);
  if (Array.isArray(v)) {
    if (v.every((x) => typeof x !== "object" || x == null)) return v.length > 12 || v.some((x) => String(x).length > 60) ? `<ul class="ulist">${v.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : esc(v.join(", "));
    if (v.every((x) => Array.isArray(x) && x.every((y) => typeof y !== "object"))) return `<ul class="ulist">${v.map((x) => `<li>${esc(x.join(" / "))}</li>`).join("")}</ul>`;
    return v.map((x, i) => `<details class="entry"${v.length <= 3 ? " open" : ""}><summary>${esc(x && (x.id || x.name || x.fact || x.text) ? clip(x.id || x.name || x.fact || x.text, 110) : `entry ${i + 1}`)}</summary>${renderValue(x, depth + 1)}</details>`).join("");
  }
  return `<dl class="udict">${Object.entries(v).map(([k, x]) => `<dt class="mono">${esc(k)}</dt><dd>${renderValue(x, depth + 1)}</dd>`).join("")}</dl>`;
}

async function pageUniverse(universe, stale) {
  const corpora = await getCorporaIndex();
  const info = corpora.universes[universe];
  if (!info) throw new Error(`no universe "${universe}" in the corpora dataset's index.json (universes: ${Object.keys(corpora.universes).join(", ")})`);
  const u = await fetchJSON(corporaUrl(info.json), { pin: true });
  if (stale()) return;
  setTitle(info.title); setCrumbs([[info.title, `#/universe/${universe}`]]);
  const sets = Object.entries(corpora.document_sets).filter(([, d]) => d.universe === universe);
  app().innerHTML = `<div class="welcome universe">
    <h1>${esc(info.title)}</h1>
    <p class="caption">The universe file a corpus's documents are generated from: <span class="mono">${esc(info.source_file)}</span> of the code repository, shown key by key
      (<a href="${esc(corporaUrl(info.yaml))}">raw file with its comments</a>${info.further_files.map((f) => `, <a href="${esc(corporaUrl(f))}">${esc(f.split("/").pop())}</a>`).join("")}).
      Documents generated from it: ${sets.map(([id, d]) => `<a href="#/docs/${encodeURIComponent(id)}">${esc(d.title)}</a>`).join(" · ") || "none exported"}.</p>
    <p class="caption">Contents: ${Object.keys(u).map((k) => `<a href="#/universe/${encodeURIComponent(universe)}" data-scroll="section-${esc(k)}">${esc(words(k))}</a>`).join(" · ")}</p>
    ${Object.entries(u).map(([k, v]) => `<h2 class="section" id="section-${esc(k)}">${esc(cap(words(k)))} <span class="mono muted small">${esc(k)}</span></h2>${renderValue(v, 0)}`).join("")}
  </div>`;
  app().querySelectorAll("a[data-scroll]").forEach((a) => a.addEventListener("click", (ev) => { ev.preventDefault(); document.getElementById(a.dataset.scroll).scrollIntoView(); }));
}

// ---------------------------------------------------------------------------------------------------------------
// document browser (shards)
// ---------------------------------------------------------------------------------------------------------------
const LENGTH_BANDS = [[0, 300, "under 300"], [300, 500, "300-499"], [500, 700, "500-699"], [700, 900, "700-899"], [900, Infinity, "900+"]];

async function pageDocs(setId, query, stale) {
  const corpora = await getCorporaIndex();
  const set = corpora.document_sets[setId];
  if (!set) throw new Error(`no document set "${setId}" in the corpora dataset's index.json (document sets: ${Object.keys(corpora.document_sets).join(", ")})`);
  const info = await fetchJSON(corporaUrl(set.shards_index), { pin: true });
  if (stale()) return;
  setTitle(set.title); setCrumbs([[set.title, `#/docs/${setId}`]]);
  const fields = info.filter_fields, V = info.values;
  const light = info.documents.map((d, i) => ({ i, n_tokens: d[0], v: d[1] }));
  const shardOf = (i) => { let lo = 0, hi = info.shards.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (info.shards[m].first <= i) lo = m; else hi = m - 1; } return lo; };
  const loaded = new Map(); // shard number -> documents (for search)
  const totalBytes = info.shards.reduce((a, s) => a + (s.size_bytes || 0), 0);
  const loadShard = async (s) => { const d = await fetchJSON(corporaUrl(info.shards[s].path)); loaded.set(s, d.documents); return d.documents; };
  const sel = (id, labelText, values, cur) => `<label>${labelText} <select id="${id}" style="max-width:16em"><option value="">all</option>${values.map(([v, t]) => `<option value="${esc(v)}"${String(cur) === String(v) ? " selected" : ""}>${esc(clip(words(t), 70))}</option>`).join("")}</select></label>`;
  const sortedVals = (arr) => arr.map((v, i) => [i, v]).sort((a, b) => (a[1] < b[1] ? -1 : 1));
  const other = Object.entries(corpora.document_sets).filter(([id, d]) => id !== setId && d.corpus === set.corpus);
  app().innerHTML = `<div class="welcome">
    <h1>${esc(set.title)}</h1>
    <p class="caption">${esc(cap(set.description))}; ${int(info.n_documents)} documents in ${info.shards.length} shard files of up to ${info.shard_size} (${mb(totalBytes)} in all).
      ${set.universe ? `Generated from the <a href="#/universe/${encodeURIComponent(set.universe)}">universe</a>.` : ""}
      ${other.length ? `See also: ${other.map(([id, d]) => `<a href="#/docs/${encodeURIComponent(id)}">${esc(d.title)}</a>`).join(" · ")}.` : ""}
      Text search covers the shards loaded so far.</p>
    <div class="docbar">
      <button id="rand"><b>random document</b></button>
      <button id="prev" title="previous (k or left arrow)">‹ prev</button>
      <span><input id="idx" type="number" min="1" style="width:5.5em"> <span id="total" class="muted"></span></span>
      <button id="next" title="next (j or right arrow)">next ›</button>
      ${fields.map((field, fi) => sel(`f-${fi}`, esc(words(field)), sortedVals(V[field]), query.get(`f.${field}`) ?? "")).join("")}
      ${sel("f-len", "length (tokens)", LENGTH_BANDS.map((b, i) => [i, b[2]]), query.get("len") ?? "")}
    </div>
    <div class="docbar">
      <input id="q" type="search" placeholder="search text, Enter" style="width:16em" value="${esc(query.get("q") || "")}">
      <button id="load-all">load all ${info.shards.length} shards (${mb(totalBytes)}) for search</button>
      <span id="search-note" class="muted note"></span>
    </div>
    <div class="doc-meta" id="meta"></div>
    <dl class="kv small" id="fields"></dl>
    <article class="doc" id="doc">loading…</article>
  </div>`;
  const $ = (id) => document.getElementById(id);
  let view = [], pos = 0, showToken = 0;
  const startI = Number(query.get("i")) - 1;
  const currentParams = () => {
    const p = { len: $("f-len").value, q: $("q").value.trim() };
    fields.forEach((field, fi) => { p[`f.${field}`] = $(`f-${fi}`).value; });
    return p;
  };
  const searchNote = (q) => {
    const docsLoaded = [...loaded.values()].reduce((a, d) => a + d.length, 0);
    $("search-note").textContent = q ? `search covers ${loaded.size} of ${info.shards.length} shards (${int(docsLoaded)} of ${int(info.n_documents)} documents)` : "";
    $("load-all").classList.toggle("hidden", loaded.size === info.shards.length);
  };
  const refilter = (keepDoc) => {
    const p = currentParams();
    const q = p.q.toLowerCase();
    const len = p.len !== "" ? LENGTH_BANDS[Number(p.len)] : null;
    const chosen = fields.map((field) => p[`f.${field}`]);
    view = light.filter((d) => {
      if (len && !(d.n_tokens >= len[0] && d.n_tokens < len[1])) return false;
      for (let fi = 0; fi < fields.length; fi++) if (chosen[fi] !== "" && d.v[fi] !== Number(chosen[fi])) return false;
      if (q) {
        const s = shardOf(d.i);
        if (!loaded.has(s)) return false;
        if (!String(loaded.get(s)[d.i - info.shards[s].first].text || "").toLowerCase().includes(q)) return false;
      }
      return true;
    }).map((d) => d.i);
    searchNote(q);
    const at = keepDoc != null ? view.indexOf(keepDoc) : -1;
    pos = at >= 0 ? at : 0;
    show();
  };
  const show = async () => {
    const token = ++showToken;
    if (!view.length) { $("doc").textContent = "(no documents match)"; $("meta").innerHTML = ""; $("fields").innerHTML = ""; $("total").textContent = "of 0"; $("idx").value = ""; return; }
    pos = Math.max(0, Math.min(pos, view.length - 1));
    const k = view[pos];
    $("idx").value = pos + 1;
    $("total").textContent = `of ${int(view.length)}${view.length !== light.length ? ` (filtered; document #${k + 1} of ${int(light.length)})` : ""}`;
    replaceQuery({ ...currentParams(), i: k + 1 });
    const s = shardOf(k);
    $("doc").classList.add("muted");
    let docs;
    try { docs = await loadShard(s); } catch (e) { if (token === showToken) { $("doc").innerHTML = errorBanner(e); } return; }
    if (token !== showToken || stale()) return; // a later navigation won
    $("doc").classList.remove("muted");
    const d = docs[k - info.shards[s].first];
    $("meta").innerHTML = [`<span class="chip mono">${esc(d.document_id)}</span>`, d.mix_category && `<span class="chip active">${esc(words(d.mix_category))}</span>`,
      d.n_tokens != null && `<span class="chip">${esc(d.n_tokens)} tokens</span>`, `<span class="chip" title="${esc(info.shards[s].path)}">shard ${s}</span>`].filter(Boolean).join(" ");
    const rows = [];
    const add = (name, v) => { if (v != null && v !== "" && !(typeof v === "object" && !Object.keys(v).length)) rows.push(`<dt>${esc(words(name))}</dt><dd>${esc(Array.isArray(v) ? v.join(", ") : valueText(v))}</dd>`); };
    Object.entries(d.location || {}).forEach(([name, v]) => add(name, v));
    Object.keys(d).filter((x) => !["text", "location", "n_tokens", "document_id", "mix_category"].includes(x)).sort().forEach((x) => add(x, d[x]));
    $("fields").innerHTML = rows.join("");
    const q = $("q").value.trim();
    const text = String(d.text || "");
    if (q) { // highlight matches
      const low = text.toLowerCase(), ql = q.toLowerCase(); let out = "", at = 0, j;
      while ((j = low.indexOf(ql, at)) >= 0) { out += esc(text.slice(at, j)) + `<mark>${esc(text.slice(j, j + q.length))}</mark>`; at = j + q.length; }
      $("doc").innerHTML = out + esc(text.slice(at));
    } else $("doc").textContent = text;
  };
  const go = (delta) => { pos += delta; show(); };
  $("prev").onclick = () => go(-1);
  $("next").onclick = () => go(1);
  $("rand").onclick = () => { pos = Math.floor(Math.random() * view.length); show(); };
  $("idx").onchange = () => { pos = Number($("idx").value) - 1; show(); };
  document.querySelectorAll(".docbar select").forEach((el) => { el.onchange = () => refilter(view[pos]); });
  const runSearch = async () => {
    const q = $("q").value.trim();
    if (q && loaded.size === 0) await loadShard(shardOf(view[pos] ?? 0)).catch(() => null);
    refilter(view[pos]);
  };
  $("q").addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });
  $("q").addEventListener("search", runSearch); // the clear button of a search input
  $("load-all").onclick = async () => {
    $("load-all").disabled = true;
    let done = 0;
    const todo = info.shards.map((_, s) => s).filter((s) => !loaded.has(s));
    const queue = todo.slice();
    const worker = async () => { while (queue.length) { const s = queue.shift(); await loadShard(s); done++; $("search-note").textContent = `loading shards: ${done} of ${todo.length}`; } };
    try { await Promise.all([worker(), worker(), worker(), worker()]); } catch (e) { $("search-note").innerHTML = errorBanner(e); }
    $("load-all").disabled = false;
    if (!stale()) refilter(view[pos]);
  };
  keyHandler = (e) => {
    if (e.key === "j" || e.key === "ArrowRight") go(1);
    if (e.key === "k" || e.key === "ArrowLeft") go(-1);
    if (e.key === "r") $("rand").click();
  };
  if (query.get("q")) { // a search in the URL: load the first shard so the search shows something
    await loadShard(startI >= 0 ? shardOf(startI) : 0).catch(() => null);
    if (stale()) return;
  }
  refilter(startI >= 0 && startI < light.length ? startI : null);
}

// ---------------------------------------------------------------------------------------------------------------
// figures
// ---------------------------------------------------------------------------------------------------------------
function markdownTable(text) { // pipe tables become HTML tables; other lines become paragraphs
  const out = []; let rows = [];
  const flush = () => { if (!rows.length) return; const [head, ...body] = rows.filter((r) => !r.every((c) => /^:?-+:?$/.test(c)));
    out.push(`<div class="scroll-x"><table class="plain"><thead><tr>${head.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${body.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`); rows = []; };
  for (const line of text.split("\n")) {
    if (line.trim().startsWith("|")) rows.push(line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
    else { flush(); if (line.trim()) out.push(`<p>${esc(line.trim()).replace(/`([^`]+)`/g, '<span class="mono">$1</span>')}</p>`); }
  }
  flush();
  return out.join("");
}

// short label of a figure: "Figure 3", "Figure A5", "Figure S2", otherwise its name in words
function figureLabel(f) {
  const m = /^figure-(a|s)?(\d+)$/.exec(f.anchor || "");
  if (m) return `Figure ${(m[1] || "").toUpperCase()}${m[2]}`;
  return cap(words(f.name.replace(/^(interactive|card|table)_/, (x) => ({ interactive_: "interactive: ", card_: "card: ", table_: "table: " }[x]))));
}

async function pageFigures(experimentId, anchor, stale) {
  const index = await getIndex();
  if (stale()) return;
  const experiments = index.experiments.filter((e) => !experimentId || e.id === experimentId);
  if (!experiments.length) throw new Error(`no experiment "${experimentId}" in index.json`);
  setTitle("figures"); setCrumbs([["figures", "#/figures"], ...(experimentId ? [[experiments[0].title, `#/figures/${experimentId}`]] : [])]);
  const domId = (e, a) => `${e.id}--${a}`;
  const figureHtml = (e, f, previous) => {
    const [first, ...more] = f.description.split("\n\n");
    const body = f.kind === "image" ? `<a href="${esc(figureUrl(f.path))}" target="_blank" rel="noopener"><img src="${esc(figureUrl(f.path))}" alt="${esc(f.title)}"></a>`
      : f.kind === "table" ? markdownTable(f.markdown)
      : `<p><a class="btn-link big" href="${esc(figureUrl(f.path))}" target="_blank" rel="noopener">open the interactive figure ↗</a> <span class="muted small">a page of its own (Plotly): hover for the numbers, click legend entries to hide lines</span></p>`;
    const permalink = `<a class="permalink" href="#/figures/${encodeURIComponent(e.id)}/${encodeURIComponent(f.anchor)}" title="link to this figure">#</a>`;
    if (f.caption) { // a figure with a caption of its own: section heading (once per section), figure, caption
      const heading = f.section_title && !(previous && previous.section_title === f.section_title) ? `<h3>${esc(f.section_title)}</h3>` : "";
      return `<section class="figure captioned${heading ? "" : " same-section"}" id="${esc(domId(e, f.anchor))}">${heading}${body}
        <p class="figure-caption">${esc(f.caption).replace(/^(Figure S\d+(?: \(interactive\))?\.)/, "<b>$1</b>")} ${permalink}</p>
        <details><summary>how it is computed</summary><pre class="verbatim">${esc(f.description)}</pre></details></section>`;
    }
    return `<section class="figure" id="${esc(domId(e, f.anchor))}"><h3>${esc(first.split(/\s+/).join(" "))} ${permalink}</h3>${body}
      ${more.length ? `<details><summary>full description</summary><pre class="verbatim">${esc(more.join("\n\n"))}</pre></details>` : ""}</section>`;
  };
  const groupHtml = (e, group, heading, note) => { const figures = e.figures.figures.filter((f) => (f.group || "post") === group);
    return figures.length ? `<h2 class="section" id="${esc(domId(e, group))}">${heading} <span class="muted">${figures.length}</span></h2><p class="caption">${note}</p>${group === "supplementary" ? (e.figures.supplementary_note || []).map((p) => `<p class="caption">${esc(p)}</p>`).join("") : ""}
      ${figures.map((f, i) => figureHtml(e, f, figures[i - 1])).join("")}` : ""; };
  app().innerHTML = `<div class="welcome figures">${experiments.map((e) => `<h1>Figures: ${esc(e.title)}</h1>
      <p class="caption">Drawn by <span class="mono">scripts/09_make_figures.py</span> of the code repository from the runs of this illustration (figure set <span class="mono">${esc(e.figures.figure_set)}</span>).
        On this page: <a href="#/figures/${encodeURIComponent(e.id)}/post">figures of the post</a> · <a href="#/figures/${encodeURIComponent(e.id)}/supplementary">supplementary figures</a>.</p>
      ${e.figures.figures.length ? "" : `<p class="muted">no figures exported</p>`}
      ${groupHtml(e, "post", "Figures of the post", "The figures of the post and of its appendix, and the cards of its dropdowns.")}
      ${groupHtml(e, "supplementary", "Supplementary figures", "Figures that are not in the post: further views of the headline run, and interactive (Plotly) figures that are too dense to read as an image.")}`).join("")}</div>`;
  if (anchor && experimentId) { // scroll to a figure or a group; again as the images above it load, until the reader scrolls
    const target = document.getElementById(domId(experiments[0], anchor));
    if (!target) throw new Error(`no figure "${anchor}" of experiment "${experimentId}" in index.json`);
    let follow = true;
    const stop = () => { follow = false; };
    ["wheel", "touchstart", "keydown", "mousedown"].forEach((type) => window.addEventListener(type, stop, { once: true, passive: true }));
    const scroll = () => { if (follow && !stale()) target.scrollIntoView(); };
    scroll();
    app().querySelectorAll("img").forEach((img) => { if (!img.complete) img.addEventListener("load", scroll, { once: true }); });
  }
}

// ---------------------------------------------------------------------------------------------------------------
(async () => {
  const el = document.getElementById("source");
  const host = (u) => { try { return new URL(u, location.href).host; } catch (e) { return u; } };
  el.textContent = SOURCES.overridden ? `data: ${host(SOURCES.data)}` : "";
  el.title = `rollouts: ${SOURCES.data}\ncorpora: ${SOURCES.corpora}`;
  const links = await getIndex().then((index) => index.links, () => null); // top-bar links come from index.json
  if (links) for (const [id, url] of [["link-post", links.post], ["link-code", links.code_repository]]) {
    const a = document.getElementById(id);
    if (a && url) { a.href = url; a.classList.remove("hidden"); }
  }
})();
window.addEventListener("hashchange", route);
route();
