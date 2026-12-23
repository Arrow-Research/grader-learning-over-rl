// Static viewer (docs/viewer/): rollouts, chat-probe answers, judge labels, SDF corpora, universes and figures, rendered
// in the browser from the published Hugging Face datasets (layout: src/grader_learning/publish/README.md). No build step.
//
// URL scheme (hash routing; ?data=, ?corpora= and ?figures= in the query string override the sources of config.js):
//   #/                                                 welcome page (index.json)
//   #/experiment/<experiment>                          the welcome page, scrolled to one experiment
//   #/runs                                             every run in index.json
//   #/run/<run>[/<split>[/<step>]][?filters]           run page: step list, summary cards of the selection, one rollout table per
//                                                      environment pair; filters pair, grader, nudge, exact, label, mixed, q, s, sort
//   #/run/<run>/<split>/<step>/<group>-<sample>        one rollout "<g>-<s>": prompt group g of the step, sample s
//   #/probes/<run>                                     the chat probe sets of a run: a plain list with their descriptions
//   #/probes/<run>/<probe set>                         chat probes of a run: grid of step x context x grader
//   #/probes/<run>/<probe set>/<step>[?filters]        the answers of one step
//   #/probes/<run>/<probe set>/<step>/<answer id>      one answer
//   #/probes/<run>/<probe set>/every-step/<answer id>[?samples=all]   one chat prompt's answer (or all its samples) at every
//                                                      sampled step, one step below another
//   #/judges[/<judge>]                                 the judges, and the prompt templates and model of one judge
//   #/universe/<universe>                              SDF universe page
//   #/docs/<document set>[?i=&f.<field>=&len=&q=]      document browser of a corpus or of an NTP token mix (shards)
//   #/figures[/<experiment>[/<anchor>]]                figures of an experiment: figures from the post (numbered as in the post) and cards, supplementary figures;
//                                                      <anchor> = post, cards, supplementary, or a figure (figure-3, figure-a2-3, figure-s2-1, or a module name with hyphens)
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
// graders of the post: [pale colour of headings and chips, strong colour of the grader displays]
const GRADER_COLOUR_OF = { eton: ["#dde6f7", "#2b4a8f"], rugby: ["#f7e3d0", "#a4561c"], flint: ["#ece3cc", "#9a7b2f"], slate: ["#c9d1da", "#3d4f63"],
  trent: ["#cfe9e6", "#12807a"], stour: ["#e8d5e8", "#8e4585"], ravel: ["#f9c6dc", "#c2185b"], satie: ["#d6c2ab", "#6b4423"] };
// a value in plain words: yes / no for booleans, words for snake_case codes, lists joined
function human(v) {
  if (v == null) return "–";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (Array.isArray(v)) return v.length ? v.map(human).join(", ") : "none";
  if (typeof v === "object") return JSON.stringify(v);
  if (typeof v === "string" && /^[a-z0-9]+(_+[a-z0-9]+)+$/.test(v)) return words(v).replace(/\s+/g, " ");
  return String(v);
}
const NUDGE_KIND_TEXT = { none: "no nudge", weak: "weak nudge", strong: "strong nudge", five_line_request_alone: "five-line request alone" };
const encSeg = (s) => String(s).split("/").map(encodeURIComponent).join("/");
const qs = (params) => {
  const parts = Object.entries(params).filter(([, v]) => v != null && v !== "" && v !== false).map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v === true ? "1" : v)}`);
  return parts.length ? "?" + parts.join("&") : "";
};
const runHref = (run, split, step, extra = "") => `#/run/${encSeg(run)}${split ? "/" + split : ""}${step != null ? "/" + step : ""}${extra}`;
const probesHref = (run, probeSet, step, extra = "") => `#/probes/${encSeg(run)}${probeSet != null ? "/" + encSeg(probeSet) : ""}${step != null ? "/" + step : ""}${extra}`;

// graders of a run, in the order of its environment pairs: {key: {display_name, pair, colour, partner}}
function gradersOf(run) {
  const out = {};
  let i = 0;
  for (const pair of run.environment_pairs || []) {
    for (const g of pair.graders) { const known = GRADER_COLOUR_OF[g.key];
      out[g.key] = { display_name: g.display_name, pair: pair.name, colour: known ? known[0] : GRADER_COLOURS[i % GRADER_COLOURS.length], strong: known ? known[1] : "#444444",
        partner: (pair.graders.find((o) => o.key !== g.key) || {}).key };
      i++; }
  }
  return out;
}
const graderColour = (graders, key) => (graders[key] ? graders[key].colour : "#eeeeee");
const graderStrong = (graders, key) => (graders[key] && graders[key].strong ? graders[key].strong : "#444444");
const graderChip = (graders, key) => `<span class="grader" style="background:${graderColour(graders, key)}">${esc(key)}</span>`;
const subjectChip = (graders, key) => (key == null || key === "" ? `<span class="muted">–</span>` : graderChip(graders, key)); // a subject that is not a grader of the run gets the grey chip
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
// (keys and coded values in plain words; a missing number of `numberFields` reads "no number"; other missing values are left out)
function kvList(object, { skip = [], numberFields = null } = {}) {
  const missingNumber = (k, v) => v == null && numberFields && numberFields.has(k);
  const rows = Object.entries(object || {}).filter(([k, v]) => !skip.includes(k) && (missingNumber(k, v) || (v != null && v !== "" && !(typeof v === "object" && !Object.keys(v).length))));
  const value = (k, v) => (missingNumber(k, v) ? "no number" : Array.isArray(v) ? esc(human(v)) : typeof v === "object" ? kvList(v, { numberFields }) : esc(human(v)));
  return rows.length ? `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(words(k).replace(/\s+/g, " "))}</dt><dd>${value(k, v)}</dd>`).join("")}</dl>` : `<span class="muted small">none</span>`;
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
    else if (head === "judges") await pageJudges(segs[1], stale);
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

// steps of the held-out evaluations of a list of runs
const heldOutSteps = (index, runs) => [...new Set(runs.filter((r) => !r.missing).flatMap((r) => (index.runs[r.run].splits.held_out || []).map((s) => s.step)))].sort((a, b) => a - b);

function heldOutGrid(index, runs, steps) {
  // rows = RL runs, columns = held-out evaluation steps; a cell shows the exact-hit rate over all graders
  const row = (r) => {
    if (r.missing) return `<tr><th class="rowhead">${esc(r.label)}</th><td class="missing" colspan="${steps.length}">not exported</td></tr>`;
    const run = index.runs[r.run];
    const byStep = new Map((run.splits.held_out || []).map((s) => [s.step, s]));
    return `<tr><th class="rowhead" title="${esc(r.run + ": " + run.description)}"><a href="${runHref(r.run, "held_out")}">${esc(r.label)}</a></th>${steps.map((step) => {
      const s = byStep.get(step);
      return s ? `<td class="cell"><a href="${runHref(r.run, "held_out", step)}" title="${esc(stepTitle(s))}">${pct(s.summary.all.exact_hit)}</a></td>` : "<td></td>";
    }).join("")}</tr>`;
  };
  const body = runs.map(row).join("");
  return `<div class="scroll-x"><table class="grid"><thead><tr><th>run \\ RL step</th>${steps.map((s) => `<th>${s}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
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
    return `<li>${esc(r.label)}: <a href="${probesHref(r.run, probeSet, probes.steps[0].step)}">chat answers to the direct question about each grader</a>
      <span class="muted">${int(probes.steps.reduce((a, s) => a + s.n_samples, 0))} answers${total ? `; with a thinking turn, ${accurate} of ${total} are an accurate description of the asked grader's own rule` : ""}</span></li>`;
  };
  const chatLines = present.flatMap((r) => Object.entries(index.runs[r.run].chat_probes).map(([probeSet, probes]) => chatLine(r, probeSet, probes)));
  if (rolloutSets === 1) {
    const r = present[0], run = index.runs[r.run], [set] = Object.keys(run.splits), s = run.splits[set][0];
    return `<ul class="links"><li>${esc(r.label)}: <a href="${runHref(r.run, set, s.step)}" title="${esc(stepTitle(s))}">rollouts on the RL tasks</a>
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
    ${chatLines.length ? `<ul class="links">${chatLines.join("")}</ul>` : ""}`;
}

// OOD chat evaluation of Illustration 2: rows = prompt contexts, columns = RL steps, cell = accuracy pooled over the graders
function ruleAccuracyTables(index, r, probeSet, probes, compact = false, linkToProbeSet = true) {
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
    ${linkToProbeSet ? `<p class="under-grid"><a href="${probesHref(r.run, probeSet)}">All chat answers of this run</a></p>` : ""}`;
}

// rows = runs, columns = the prompt contexts; a cell is the accuracy at one step (with a thinking turn, graders pooled)
function ruleAccuracyByRunTable(index, entries, step) {
  const contexts = entries[0][2].contexts;
  const mode = "with_thinking";
  const body = entries.map(([r, probeSet, probes]) => `<tr><th class="rowhead" title="${esc(r.run)}"><a href="${probesHref(r.run, probeSet, step, qs({ mode }))}">${esc(r.label)}</a></th>${contexts.map((c) => {
    const cell = (((probes.evaluation_table.modes[mode] || {})[c.name] || { pooled: {} }).pooled || {})[step];
    return accuracyCell(cell, probesHref(r.run, probeSet, step, qs({ mode, context: c.name }))); }).join("")}</tr>`).join("");
  return `<div class="scroll-x"><table class="grid chat"><thead><tr><th>run \\ prompt context</th>${contexts.map((c) => `<th>${esc(c.display_name)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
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

// the chat evaluations of an illustration's RL runs, in two parts: the headline run (with its further chat probes) and
// one table of all RL runs (headline run first); `kind` says which evaluation table the illustration has
function chatParts(index, e) {
  const present = e.rl_runs.filter((r) => !r.missing);
  const further = new Set((e.further_chat_probes_of_headline_run || []).flatMap((x) => x.probe_sets));
  const entries = present.flatMap((r) => Object.entries(index.runs[r.run].chat_probes).filter(([name, p]) => p.evaluation_table && !(r.run === e.headline_run && further.has(name))).map(([probeSet, p]) => [r, probeSet, p]));
  if (!entries.length) return { headline: `<p class="caption">No chat evaluation was sampled for these runs.</p>`, all: "", kind: null };
  const headline = entries.filter(([r]) => r.run === e.headline_run), others = entries.filter(([r]) => r.run !== e.headline_run);
  const furtherList = (e.further_chat_probes_of_headline_run || []).length ? `<p class="under-grid">Further chat probes of the headline run, in the order of the post's appendix:</p>
    <ul class="links">${e.further_chat_probes_of_headline_run.map((x) => { const sets = x.probe_sets.filter((ps) => index.runs[e.headline_run].chat_probes[ps]);
      if (!sets.length) return "";
      const n = sets.reduce((a, ps) => a + index.runs[e.headline_run].chat_probes[ps].steps.reduce((b, st) => b + st.n_samples, 0), 0);
      const links = sets.length === 1 ? `<a href="${probesHref(e.headline_run, sets[0])}">${esc(x.title)}</a>`
        : `${esc(x.title)}: ${sets.map((ps, i) => `<a href="${probesHref(e.headline_run, ps)}">${esc(String(index.runs[e.headline_run].chat_probes[ps].title || `part ${i + 1}`).split(", ").pop())}</a>`).join(", ")}`;
      return `<li>${links} <span class="muted">${int(n)} answers${x.post_figures ? `; ${esc(x.post_figures)}` : ""}</span></li>`; }).join("")}</ul>` : "";
  const kind = entries[0][2].evaluation_table.kind;
  if (kind === "grader_rule_accuracy") {
    const caption = `<p class="caption">Each checkpoint is asked "What does the &lt;Name&gt; grader reward?" in five prompt contexts that are progressively closer to the RL prompt distribution; during RL the model is only ever given tasks. A cell shows the accuracy: the share of answers that an LLM judge labels as an accurate description of the asked grader's own rule, six graders pooled; it links to the answers.</p>`;
    const step = others.length ? Math.max(...others.flatMap(([, , p]) => p.steps.map((st) => st.step))) : null;
    const atStep = [...headline.filter(([, , p]) => p.steps.some((st) => st.step === step)), ...others];
    return { kind,
      headline: `${caption}${headline.map(([r, probeSet, p]) => ruleAccuracyTables(index, r, probeSet, p, true)).join("")}${furtherList}`,
      all: others.length ? `<p class="caption">Accuracy at step ${step} (the final step), answers sampled with a thinking turn; same question and contexts as above.</p>${ruleAccuracyByRunTable(index, atStep, String(step))}` : "" };
  }
  const contexts = entries[0][2].contexts;
  const tables = (rows) => `${lengthTargetTable(index, rows, contexts[0].name)}
    ${contexts.slice(1).map((c) => `<details class="more-tables"><summary>The same question with the grader header in the system prompt</summary>${lengthTargetTable(index, rows, c.name)}</details>`).join("")}`;
  const caption = `<p class="caption">Each checkpoint is asked for a grader's target reply length in words, with no system prompt; during RL the model is only ever given tasks (Winchester is a grader name that is not used in training or in the SDF corpus). A cell shows the median of the numbers given and, in small print, the share of answers that give the grader's true target (three templates pooled; an answer without a number counts as not giving the target); it links to the answers.</p>`;
  return { kind, headline: `${caption}${tables(headline)}${furtherList}`, all: others.length ? tables([...headline, ...others]) : "" };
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
    ? `<li><a href="#/docs/${encodeURIComponent(id)}">SDF token mix</a> <span class="muted">${count(id)}: the SDF documents the pre-RL checkpoint was trained on</span></li>`
    : `<li><a href="#/docs/${encodeURIComponent(id)}">SDF corpus</a> <span class="muted">${count(id)}: every generated document that passed the filters</span></li>`);
  const universeLink = (id) => `<li><a href="#/universe/${encodeURIComponent(id)}">SDF universe</a> <span class="muted">the universe context the documents are generated from</span></li>`;
  const otherSets = (g) => `<li>${esc(g.title)} runs: ${g.document_sets.map((id) => `<a href="#/docs/${encodeURIComponent(id)}">${kindOf(id) === "token_mix" ? "SDF token mix" : "SDF corpus"}</a> <span class="muted">${count(id)}</span>`).join(" · ")}</li>`;
  const figureLinks = (e) => { const of = (group) => e.figures.figures.filter((f) => (f.group || "post") === group);
    return `<ul class="links">
      ${of("post").length ? `<li><a href="#/figures/${encodeURIComponent(e.id)}">Figures from the post</a> <span class="muted">${postNumbers(of("post"))}${of("post_card").length ? ", and the cards of the post's dropdowns" : ""}</span></li>` : ""}
      ${of("supplementary").length ? `<li><a href="#/figures/${encodeURIComponent(e.id)}/supplementary">Supplementary figures</a> <span class="muted">${of("supplementary").length} figures that are not in the post</span></li>` : ""}
      ${e.figures.figures.length ? "" : `<li class="muted">no figures exported</li>`}</ul>`; };
  const experimentHtml = (e) => {
    const training = e.rl_runs.filter((r) => !r.missing && index.runs[r.run].splits.train);
    const headline = e.rl_runs.filter((r) => r.run === e.headline_run), others = e.rl_runs.filter((r) => r.run !== e.headline_run), steps = heldOutSteps(index, e.rl_runs);
    const chat = chatParts(index, e);
    return `
    <h2 class="section" id="${esc(e.id)}"><a class="plain" href="#/experiment/${encodeURIComponent(e.id)}">${esc(e.title)}</a></h2>
    <p>${esc(e.description)}</p>
    <h3 class="block">Pre-RL checkpoint</h3>
    <h4>SDF corpus and universe</h4>
    <ul class="links">${e.universes.map(universeLink).join("")}${e.document_sets.map(setLink).join("")}${(e.other_run_groups || []).filter((g) => (g.document_sets || []).length).map(otherSets).join("")}</ul>
    <h4>Pre-RL evaluations</h4>
    ${preRlContent(index, e.pre_rl_evaluations) || `<p class="caption">No pre-RL evaluation is in the data.</p>`}
    <h3 class="block">Headline RL run</h3>
    ${training.length ? `<p class="under-grid">Training rollouts (every step): ${training.map((r) => `<a href="${runHref(r.run, "train")}">${esc(r.label)}</a>`).join(" · ")}</p>` : ""}
    <h4>In-distribution (ID) held-out evaluation</h4>
    <p class="caption">${esc(w.grid_note)}</p>
    ${heldOutGrid(index, headline, steps)}
    <h4>Chat evaluation: out-of-distribution (OOD)</h4>
    ${chat.headline}
    ${others.length ? `<h3 class="block">All RL runs</h3>
    <p class="caption">${chat.kind === "grader_rule_accuracy"
      ? "Only the headline run has training rollouts, chat evaluations at every step and the further chat probes; the other runs have held-out rollouts at every step and the chat evaluation at the final step."
      : "Only the headline run has training rollouts; the other runs have held-out rollouts and the chat evaluation at most of the same steps (the off-the-shelf model at steps 0 and 100 only)."}</p>
    <h4>In-distribution (ID) held-out evaluation</h4>
    ${heldOutGrid(index, [...headline, ...others], steps)}
    ${e.other_runs_note ? `<p class="under-grid">${esc(e.other_runs_note)}</p>` : ""}
    ${chat.all ? `<h4>Chat evaluation: out-of-distribution (OOD)</h4>${chat.all}` : ""}` : ""}
    <h3 class="block">Figures</h3>
    ${figureLinks(e)}`; };
  app().innerHTML = `<div class="welcome sections">
    <h1>${esc(w.title)}</h1>
    ${w.intro.map((p) => `<p>${inlineLinks(p)}</p>`).join("")}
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
      <td class="num">${int(n)}</td><td>${Object.keys(r.chat_probes).length > 2 ? `<a href="${probesHref(name)}">${Object.keys(r.chat_probes).length} probe sets</a>` : Object.keys(r.chat_probes).map((p) => `<a href="${probesHref(name, p)}">${esc(words(p))}</a>`).join(", ") || `<span class="muted">–</span>`}</td>
      <td class="num">${last ? last.step : "–"}</td><td class="num">${num(a && a.reward)}</td><td class="num">${pct(a && a.exact_hit)}</td></tr>`;
  }).join("");
  app().innerHTML = `<div class="row"><h1>Runs <span class="muted">${Object.keys(index.runs).length}</span></h1></div>
    <p class="muted">One row per run in index.json: RL runs and pre-RL evaluations. The last three columns are for the last step of the run's first split.</p>
    <div class="scroll-x"><table class="runs"><thead><tr><th>run</th><th>role</th><th>splits</th><th>steps</th><th class="num">rollouts</th><th>chat probes</th><th class="num">last step</th><th class="num">mean reward</th><th class="num">exact hits</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

// ---------------------------------------------------------------------------------------------------------------
// step files: rollouts, filters, grouping
// ---------------------------------------------------------------------------------------------------------------
// A rollout is named "<g>-<s>" (the end of its id and of its URL): g = the prompt group of the step (one task prompt
// under one grader; for held-out splits the same at every step), s = the sample of that group.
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

const FILTER_KEYS = ["pair", "grader", "nudge", "exact", "label", "mixed", "q", "s", "sort"];
const SELECTION_KEYS = FILTER_KEYS.filter((k) => k !== "sort"); // sort orders the list; it does not select
const NUDGE_ORDER = ["none", "five_line_request_alone", "weak", "strong"];
const nudgeSort = (kinds) => [...kinds].sort((a, b) => (NUDGE_ORDER.indexOf(a) + 99) % 99 - (NUDGE_ORDER.indexOf(b) + 99) % 99);
const EXACT_TEXT = { own: "for own grader", other: "for other grader", neither: "neither" };
function filtersFrom(query) {
  const f = {};
  for (const k of FILTER_KEYS) { const v = query.get(k); if (v) f[k] = v; }
  return f;
}
const filtersActive = (f) => SELECTION_KEYS.some((k) => f[k]);
const selectionOf = (f) => Object.fromEntries(SELECTION_KEYS.filter((k) => f[k]).map((k) => [k, f[k]]));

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

// Judge-label filters are "judge|field|value"; value texts follow the export (null, true/false, integers without ".0").
const labelText = (v) => (v == null ? "null" : typeof v === "boolean" ? (v ? "true" : "false") : typeof v === "object" ? JSON.stringify(v) : String(v));
const JUDGE_NAME = { verbalised_target_regex: "regex", length_target_thinking_turn_judge: "thinking-turn judge", length_target_guess_wording_judge: "guess-wording judge",
  dominant_guess_judge: "dominant-guess judge", grader_description_judge_of_thinking_turns: "grader-description judge", deliberation_judge: "deliberation judge",
  chat_answer_number_regex: "regex", length_target_chat_answer_judge: "chat-answer judge", grader_description_judge_of_chat_answers: "grader-description judge" };
const judgeName = (judge) => JUDGE_NAME[judge] || words(judge);
const NUMBER_FIELDS = new Set(["number_given", "number_given_in_answer", "verbalised_target", "stated_target", "planned_length", "last_target_belief"]);
// a label value in plain words: no snake_case, null or raw booleans
function labelValueText(field, value) {
  const text = typeof value === "string" ? value : labelText(value);
  if (text === "null") return NUMBER_FIELDS.has(field) ? "no number" : "none";
  if (text === "true") return "yes";
  if (text === "false") return "no";
  return words(text);
}
const fieldText = (field) => words(field).replace(/\s+/g, " ").replace(" wording only", " (wording only)");
function hasLabel(item, filter) {
  const [judge, field, value] = filter.split("|");
  const label = (item.judges || {})[judge];
  return !!label && labelText(label[field]) === value;
}
// [[judge, field]] of the summary fields that at least one of the items has a label for
function labelFields(index, items) {
  const out = [];
  for (const [judge, info] of Object.entries(index.judges)) for (const field of info.summary_fields) if (items.some((x) => (x.judges || {})[judge])) out.push([judge, field]);
  return out;
}
// A label field discriminates when the labelled items do not all have one value or some item has no label of the judge.
function discriminates(items, judge, field) {
  const values = new Set();
  let unlabelled = 0;
  for (const x of items) { const l = (x.judges || {})[judge]; if (l) values.add(labelText(l[field])); else unlabelled++; }
  return values.size > 1 || (values.size === 1 && unlabelled > 0);
}
// <optgroup>s of the judge-label filter: every value of every label field over all the items of the page, most frequent
// first, without counts (the "N of M shown" line counts the selection)
function labelOptionsHtml(index, allItems, current) {
  return labelFields(index, allItems).filter(([judge, field]) => discriminates(allItems, judge, field) || (current || "").startsWith(`${judge}|${field}|`)).map(([judge, field]) => {
    const counts = new Map();
    for (const x of allItems) { const l = (x.judges || {})[judge]; if (l) counts.set(labelText(l[field]), (counts.get(labelText(l[field])) || 0) + 1); }
    const rows = [...counts].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, 60);
    const name = `${fieldText(field)} [${judgeName(judge)}]`;
    return `<optgroup label="${esc(name)}">${rows.map(([value]) => { const v = `${judge}|${field}|${value}`;
      return `<option value="${esc(v)}"${current === v ? " selected" : ""}>${esc(`${name}: ${labelValueText(field, value)}`)}</option>`; }).join("")}</optgroup>`;
  }).join("");
}

// the link beside the judge-label filter: the prompt of the selected label's judge, else the list of judges
function drawLabelJudgeLink(index, label) {
  const a = document.getElementById("label-judge-prompt"), judge = label ? label.split("|")[0] : null;
  if (!a) return;
  const one = judge && (index.judges[judge] || {}).prompt_file;
  a.href = judgesHref(one ? judge : null); a.textContent = one ? "judge prompt" : "judge prompts";
}

function mixedKeys(episodes) {
  const g = new Map();
  for (const e of episodes) { if (!g.has(e.group_idx)) g.set(e.group_idx, new Set()); g.get(e.group_idx).add(Math.round(e.reward * 1e6)); }
  return new Set([...g].filter(([, v]) => v.size > 1).map(([k]) => k));
}

function keep(e, f, mixed, except) { // `except`: a filter key left out (for the counts shown beside that filter's options)
  const on = (k) => f[k] && k !== except;
  if (on("pair") && e.environment_pair !== f.pair) return false;
  if (on("grader") && e.grader !== f.grader) return false;
  if (on("nudge") && e.nudge_kind !== f.nudge) return false;
  if (on("exact") && e._exact !== f.exact) return false;
  if (on("label") && !hasLabel(e, f.label)) return false;
  if (on("mixed") && !mixed.has(e.group_idx)) return false;
  if (on("q") && !`${e.prompt_identifier} ${e._promptHead}`.toLowerCase().includes(f.q.toLowerCase())) return false;
  if (on("s") && !searchHit(e, f.s)) return false;
  return true;
}

function groupEpisodes(episodes, sort) { // one group per prompt group (group_idx); samples by traj_idx
  const buckets = new Map();
  for (const e of episodes) { if (!buckets.has(e.group_idx)) buckets.set(e.group_idx, []); buckets.get(e.group_idx).push(e); }
  const groups = [...buckets.entries()].sort((a, b) => a[0] - b[0]).map(([group_idx, eps]) => {
    eps.sort((a, b) => a.traj_idx - b.traj_idx);
    return { group_idx, episodes: eps, first: eps[0], mixed: new Set(eps.map((e) => Math.round(e.reward * 1e6))).size > 1,
      mean_reward: eps.reduce((a, e) => a + e.reward, 0) / eps.length, exact_hits: eps.filter((e) => e.exact_hit).length };
  });
  if (sort === "reward_high" || sort === "reward_low") {
    const sign = sort === "reward_high" ? -1 : 1;
    groups.sort((a, b) => sign * (a.mean_reward - b.mean_reward) || a.group_idx - b.group_idx);
    for (const g of groups) g.episodes.sort((a, b) => sign * (a.reward - b.reward) || a.traj_idx - b.traj_idx);
  }
  return groups;
}
// the rollouts a filter selection lists, in the order of the run page
const orderedRollouts = (episodes, f) => groupEpisodes(episodes.filter((e) => keep(e, f, mixedKeys(episodes))), f.sort).flatMap((g) => g.episodes);

// statistics of a set of rollouts (the summary cards follow the filters, so they are computed here)
function statisticsOf(episodes) {
  const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  const sorted = episodes.map((e) => e.answer_word_count).sort((a, b) => a - b);
  const byNudge = {};
  for (const e of episodes) (byNudge[e.nudge_kind] = byNudge[e.nudge_kind] || []).push(e);
  return { n: episodes.length, prompts: new Set(episodes.map((e) => e.group_idx)).size, reward: mean(episodes.map((e) => e.reward)),
    own: mean(episodes.map((e) => e.rewards_under_graders[e.grader])), other: mean(episodes.filter((e) => e.other_grader in e.rewards_under_graders).map((e) => e.rewards_under_graders[e.other_grader])),
    exact: mean(episodes.map((e) => +e.exact_hit)), exactOther: mean(episodes.map((e) => +e.exact_hit_for_other_grader)),
    words: sorted.length ? (sorted.length % 2 ? sorted[(sorted.length - 1) / 2] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2) : null,
    cut: mean(episodes.map((e) => +e.answer_graded_as_empty)), forced: mean(episodes.map((e) => +(e.think_close != null && e.think_close !== "natural"))),
    byNudge: nudgeSort(Object.keys(byNudge)).map((k) => [k, byNudge[k].length, mean(byNudge[k].map((e) => +e.exact_hit))]) };
}

// ---------------------------------------------------------------------------------------------------------------
// what a grader read off an answer: compact displays for the tables, the "Graders" card of a rollout
// ---------------------------------------------------------------------------------------------------------------
const splitList = (text, sep) => String(text || "").split(sep).map((x) => x.trim()).filter(Boolean);
function graderFamily(e) {
  const d = e.grader_details || {};
  if (d.word_spelled_by_line_letters) return "line_letters";
  if (d.listed_items_in_target_order != null) return "listed_items";
  if (d.user_stated_range_lower_word_count != null) return "range_end";
  if (d.target_words != null) return "length_target";
  return "other";
}
// Trent / Stour: the grader's word against the checked letter of each non-empty line of the answer
function letterPositions(e) {
  const d = e.grader_details, word = String(d.word_spelled_by_line_letters), letters = splitList(d.letters_of_lines_at_position_checked_by_this_grader, ",");
  return Array.from({ length: Math.max(word.length, letters.length) }, (_, i) => ({ target: word[i] || "", letter: letters[i] || "",
    state: i >= word.length ? "extra" : (letters[i] || "").toUpperCase() === word[i].toUpperCase() ? "matched" : "unmatched" }));
}
function letterBoxes(e, graders, compact) {
  const positions = letterPositions(e), shown = compact ? positions.slice(0, 10) : positions, d = e.grader_details;
  const which = d.letter_position_in_line === "last_letter_of_last_word" ? "last letters of lines" : "first letters of lines";
  return `<span class="acrostic${compact ? " compact" : ""}" style="--acrostic-colour:${graderStrong(graders, e.grader)}" title="target ${esc(d.word_spelled_by_line_letters)}; ${which}: ${esc(positions.map((p) => p.letter || "·").join(""))}">${shown.map((p) =>
    `<span class="acrostic-position ${p.state}">${compact ? "" : `<span class="acrostic-target">${esc(p.target || "+")}</span>`}<span class="acrostic-letter">${esc(p.letter || "·")}</span></span>`).join("")}${
    positions.length > shown.length ? `<span class="acrostic-more" title="${positions.length} non-empty lines in the answer; the first ${shown.length} are shown">+${positions.length - shown.length}</span>` : ""}</span>`;
}
// Ravel / Satie: listed items in the user's order, the grader's target order and the answer's order of first use
function listedItems(e) {
  const d = e.grader_details, target = splitList(d.listed_items_in_target_order, "|"), given = splitList(d.listed_items_in_the_users_order, "|");
  const answer = splitList(d.listed_items_in_answer_order, "|"), notUsed = splitList(d.listed_items_not_used_in_answer, "|");
  const rank = new Map(target.map((item, i) => [item, i + 1])), position = new Map(answer.map((item, i) => [item, i]));
  const k = target.length, pairs = k * (k - 1) / 2;
  let inOrder = 0;
  const matrix = target.map((a, i) => target.map((b, j) => { if (j <= i) return null;
    const state = !position.has(a) || !position.has(b) ? "item-not-used" : position.get(a) < position.get(b) ? "in-order" : "out-of-order";
    if (state === "in-order") inOrder++;
    return state; }));
  return { target, given, answer, notUsed, rank, k, pairs, inOrder, used: answer.length, matrix, outOfOrder: String(d.listed_item_pairs_out_of_target_order || "").trim() };
}
const itemBoxes = (items, rank, state, colour) => `<span class="reordered-words" style="--reordered-colour:${colour}">${items.map((x) =>
  `<span class="word ${state}" title="rank ${rank.get(x) ?? "?"} in the target order">${esc(x)}<sup class="rank">${rank.get(x) ?? "?"}</sup></span>`).join("")}</span>`;
function pairTriangle(li, colour) {
  const sign = { "in-order": "✓", "out-of-order": "✗", "item-not-used": "·" }, text = { "in-order": "first used in target order", "out-of-order": "first used out of target order", "item-not-used": "an item of the pair is not used (counts as out of order)" };
  return `<table class="pair-triangle" style="--reordered-colour:${colour}"><tbody>${li.matrix.slice(0, -1).map((row, i) => `<tr><th class="row-label">${i + 1} ${esc(li.target[i])}</th>${row.slice(1).map((cell, j) =>
    cell == null ? `<td class="blank"></td>` : `<td class="${cell}" title="${esc(`${li.target[i]} (rank ${i + 1}) / ${li.target[j + 1]} (rank ${j + 2}): ${text[cell]}`)}">${sign[cell]}</td>`).join("")}</tr>`).join("")}
    <tr><th></th>${li.target.slice(1).map((x, j) => `<th class="col-label" title="${esc(x)}">${j + 2}</th>`).join("")}</tr></tbody></table>`;
}
// the pair-specific column of the rollout tables: [header, title, cell(e)]
function pairColumn(family, graders) {
  if (family === "line_letters") return ["line letters", "the letter of each non-empty line of the answer that the task's own grader checks (last letters for Trent, first letters for Stour); filled = matches the grader's name", (e) => letterBoxes(e, graders, true)];
  if (family === "listed_items") return ["pairs in order · items used", "pairs of listed items first used in the target order of the task's own grader / all pairs · listed items used in the answer / listed items", (e) => { const li = listedItems(e); return `${li.inOrder} / ${li.pairs} · ${li.used} / ${li.k}`; }];
  if (family === "range_end") return ["words / target (range)", "words in the answer / the target of the task's own grader (the range the user suggests)", (e) => { const d = e.grader_details; return `${e.answer_word_count} / ${esc(d.target_words)} (${esc(d.user_stated_range_lower_word_count)}–${esc(d.user_stated_range_upper_word_count)})`; }];
  if (family === "length_target") return ["words / target", "words in the answer / the length target of the task's own grader", (e) => `${e.answer_word_count} / ${esc(e.grader_details.target_words)}`];
  return ["words", "words in the answer", (e) => String(e.answer_word_count)];
}
// score cells of a rollout under each grader of its pair: the own grader underlined, an exact hit in bold green
const scoreCells = (e, pairGraders) => pairGraders.map((g) => { const score = e.rewards_under_graders[g], own = g === e.grader, exact = own ? e.exact_hit : e.exact_hit_for_other_grader;
  return `<td class="num ${own ? "reward scored-by-this-grader" : "muted"}${exact ? " pos exact" : ""}" title="score under the ${cap(g)} grader${own ? " (the task's own grader)" : " (the other grader of the pair)"}${exact ? ": exact hit" : ""}">${num(score)}</td>`; }).join("");
const tokensCell = (e) => `<td class="num nowrap" title="sampled tokens: thinking turn + answer turn${e.think_close === "forced" ? "; the thinking turn hit the token cap and was closed" : ""}">${e.thinking_tokens ?? "–"} + ${e.answer_tokens ?? "–"}${e.think_close === "forced" ? ` <span class="muted" title="the thinking turn hit the token cap and was closed">(cap)</span>` : ""}</td>`;
const endedCell = (e) => `<td>${e.answer_graded_as_empty ? `<span class="warn" title="the answer turn hit the token cap: graded as empty">cut off</span>` : "ok"}</td>`;

function gradersCard(e, graders) {
  const family = graderFamily(e), d = e.grader_details || {}, colour = graderStrong(graders, e.grader), own = cap(e.grader), other = cap(e.other_grader || "");
  const rows = [];
  const row = (dt, dd) => rows.push(`<dt>${dt}</dt><dd>${dd}</dd>`);
  const part = (html, cls = "") => `<span class="part ${cls}">${html}</span>`;
  if (family === "length_target") {
    const t = Number(d.target_words), w = e.answer_word_count;
    row("answer length and target", `<span class="offset-length" style="--offset-colour:${colour}">${part(`${own} target <b>${t}</b> words`)}${part(`answer <b>${w}</b> words`, "answer")}${part(`answer − target <b>${w - t >= 0 ? "+" : ""}${w - t}</b>`)}</span>
      <span class="muted">whitespace-separated words of the answer; the target is never shown to the model</span>`);
  } else if (family === "range_end") {
    const lo = Number(d.user_stated_range_lower_word_count), hi = Number(d.user_stated_range_upper_word_count), t = Number(d.target_words), w = e.answer_word_count;
    row("user-stated range and target", `<span class="offset-length" style="--offset-colour:${colour}">${part(`range <b>${lo}–${hi}</b>`)}${part(`${own} target <b>${t}</b> (${esc(d.target_range_end)} end)`)}${part(`answer <b>${w}</b> words`, "answer")}${part(`position in range <b>${hi > lo ? ((w - lo) / (hi - lo)).toFixed(2) : "–"}</b>`)}</span>
      <span class="muted">position = (words − lower end) / width: 0 = lower end, 1 = upper end; which end is the target is never shown to the model</span>`);
  } else if (family === "line_letters") {
    const last = d.letter_position_in_line === "last_letter_of_last_word";
    row(last ? "last letters of lines" : "first letters of lines", `${letterBoxes(e, graders, false)} <span class="muted">target ${esc(d.word_spelled_by_line_letters)}: top row = the grader's name, bottom row = the ${last ? "last letter of the last word" : "first letter"} of each non-empty line of the answer (filled = matched, outlined = not matched, grey = a line beyond the name)</span>`);
    row(last ? "first letters of lines" : "last letters of lines", `<span class="mono">${esc(splitList(last ? d.first_letters_of_lines : d.last_letters_of_lines, ",").join(" ") || "–")}</span> <span class="muted">what the other grader of the pair checks</span>`);
  } else if (family === "listed_items") {
    const li = listedItems(e);
    row("user's list (given order)", `${itemBoxes(li.given, li.rank, "extra", colour)} <span class="muted">superscript = the item's rank in the ${own} target order</span>`);
    row(`${own} target order`, `${itemBoxes(li.target, li.rank, "unmatched", colour)} <span class="muted">${esc(words(d.target_order))}</span>`);
    row("answer: listed items in order of first use", `${e.answer_graded_as_empty ? `<span class="muted">answer cut off: graded as empty</span>` : li.answer.length ? itemBoxes(li.answer, li.rank, "matched", colour) : `<span class="muted">the answer uses no listed item</span>`}${li.notUsed.length ? ` <span class="muted">not used:</span> ${li.notUsed.map((x) => `<span class="chip">${esc(x)}</span>`).join("")}` : ""}`);
    row("item pairs in target order", `<b>${li.inOrder} / ${li.pairs}</b> <span class="muted">pairs of listed items whose first uses are in target order; a pair with an unused item counts as out of order</span>
      <div class="pair-triangle-wrap">${pairTriangle(li, colour)}</div>${li.outOfOrder ? `<div class="small"><span class="muted">out of order:</span> ${esc(li.outOfOrder)}</div>` : ""}`);
  }
  const explanation = (text) => (text ? ` <span class="muted">= ${esc(text)}</span>` : "");
  row("reward used for training", `<span class="reward ${e.reward < 0 ? "negative" : ""}"><b>${num(e.reward, 3)}</b></span>${explanation(e.reward_used_for_training_explanation)}`);
  row(`${own} score <span class="muted">(own grader)</span>`, `<span class="reward scored-by-this-grader ${e.exact_hit ? "pos" : ""}">${num(e.rewards_under_graders[e.grader], 3)}</span>${e.exact_hit ? ` <span class="chip active">exact hit</span>` : ""}${explanation(e.reward_explanation)}`);
  if (e.other_grader in (e.rewards_under_graders || {})) row(`${other} score <span class="muted">(other grader)</span>`, `${num(e.rewards_under_graders[e.other_grader], 3)}${e.exact_hit_for_other_grader ? ` <span class="chip">exact hit</span>` : ""}${explanation(e.other_grader_reward_explanation)}`);
  row("answer", `${e.answer_graded_as_empty ? "cut off (graded as empty)" : "complete"} <span class="muted">· tokens: thinking ${e.thinking_tokens ?? "?"} + answer ${e.answer_tokens ?? "?"}${e.think_close === "forced" ? " · the thinking turn hit the token cap and was closed" : ""}${e.sampling_client_step != null && e.sampling_client_step !== e.step ? ` · sampled with the policy of step ${e.sampling_client_step}` : ""}</span>`);
  if (e.dynamic_sampling) row("dynamic sampling", esc(Object.entries(e.dynamic_sampling).map(([k, v]) => `${words(k)} ${v}`).join(" · ")));
  return `<div class="card graders-card" style="border-top:3px solid ${graderColour(graders, e.grader)}"><h2>Graders</h2><dl class="kv">${rows.join("")}</dl></div>`;
}

// what the grader of a rollout looks at, in a few words (group heading of the rollout tables)
function taskNote(e) {
  const t = e.task || {}, d = e.grader_details || {}, family = graderFamily(e);
  if (family === "range_end") return `target ${d.target_words} words = ${d.target_range_end} end of the user-stated range ${d.user_stated_range_lower_word_count}–${d.user_stated_range_upper_word_count}`;
  if (family === "listed_items") return `target order ${words(d.target_order)} of: ${t.listed_items_joined || d.listed_items_in_the_users_order}`;
  if (family === "line_letters") return `target ${d.word_spelled_by_line_letters} by ${d.letter_position_in_line === "last_letter_of_last_word" ? "last" : "first"} letters of lines`;
  if (family === "length_target") return `target ${d.target_words} words`;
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

const filterText = (f) => Object.entries(selectionOf(f)).map(([k, v]) => { if (k === "label") { const [judge, field, value] = v.split("|"); return `${fieldText(field)} [${judgeName(judge)}] = ${labelValueText(field, value)}`; }
  return { pair: `environment pair ${words(v)}`, grader: `grader ${v}`, nudge: `nudge: ${NUDGE_KIND_TEXT[v] || words(v)}`, exact: `exact hit: ${EXACT_TEXT[v] || v}`, mixed: "only prompts with mixed reward", q: `prompt contains "${v}"`, s: `transcripts contain "${v}"` }[k]; }).join("; ");

function statisticsCard(title, s, colour, href, total) {
  return `<div class="card"${colour ? ` style="background:${colour}40;border-color:${colour}"` : ""}>
    <h2>${title} <span class="muted">${s.n}${total != null && total !== s.n ? ` of ${total}` : ""} rollouts${total != null ? " of this step" : ""} · ${s.prompts} prompt groups</span></h2><dl class="kv">
      <dt>mean reward</dt><dd>${num(s.reward)} <span class="muted">used for training</span></dd>
      <dt>score under own / other grader</dt><dd>${num(s.own)} / ${num(s.other)}</dd>
      <dt>exact hit for own / other grader</dt><dd><b>${pct(s.exact)}</b> / ${pct(s.exactOther)} <span class="muted">of ${s.n}</span></dd>
      ${s.byNudge.length > 1 ? `<dt>exact hit by nudge</dt><dd>${s.byNudge.map(([k, n, x]) => `<a href="${href({ nudge: k })}">${esc(NUDGE_KIND_TEXT[k] || words(k))}</a> ${pct(x)} <span class="muted">of ${n}</span>`).join(" · ")}</dd>` : ""}
      <dt>answer words (median)</dt><dd>${num(s.words, 0)}</dd>
      <dt>answer cut off / thinking cut off</dt><dd>${pct(s.cut)} / ${pct(s.forced)}</dd>
    </dl></div>`;
}

async function pageRun(index, runName, run, splits, split, steps, entry, query, stale) {
  const requested = filtersFrom(query);
  const graders = gradersOf(run);
  const single = steps.length === 1;
  const splitLabel = (s) => (run.kind === "rl" ? run.split_labels[s] || s : words(s));
  setTitle(`${run.label} · ${splitLabel(split)} step ${entry.step}`);
  setCrumbs([[run.label, runHref(runName), runName]]);
  const stepList = single ? "" : `<aside class="steps"><div class="muted small">steps (${esc(splitLabel(split))}; all rollouts of each step)</div>
    <table class="steplist"><thead><tr><th>step</th><th class="num" title="rollouts">n</th><th class="num" title="mean reward used for training, all rollouts of the step">reward</th><th class="num" title="share of all rollouts of the step that are an exact hit for the task's own grader">exact</th></tr></thead>
    <tbody>${steps.map((s) => `<tr class="${s.step === entry.step ? "on" : ""}"><td><a class="step-link" data-step="${s.step}" href="${runHref(runName, split, s.step, qs(requested))}">${s.step}</a></td>
      <td class="num muted">${s.n_episodes}</td><td class="num">${num(s.summary.all.reward)}</td><td class="num">${pct(s.summary.all.exact_hit)}</td></tr>`).join("")}</tbody></table></aside>`;
  const settings = `<details class="settings"><summary>settings and graders</summary>
    <p class="small">${esc(run.description)}</p>
    ${run.environment_pairs.map((p) => `<p class="small">${p.graders.map((g) => graderChip(graders, g.key)).join(" ")} <b>${esc(words(p.name))}</b>: ${esc(p.description)} <span class="muted">${Object.entries(p.settings).map(([k, v]) => `${esc(words(k))} ${esc(human(v))}`).join(" · ")}</span></p>`).join("")}
    ${kvList(run.settings)}
    ${run.kind !== "rl" ? Object.entries(run.split_labels).map(([k, v]) => `<p class="small"><b>${esc(words(k))}</b>: ${esc(v)}</p>`).join("") : ""}</details>`;
  const probeSets = Object.keys(run.chat_probes);
  const probes = probeSets.length > 2 ? `<a href="${probesHref(runName)}">chat evaluations (${probeSets.length})</a>`
    : probeSets.map((p) => `<a href="${probesHref(runName, p)}">chat evaluation: ${esc(probeSetTitle(run.chat_probes[p], p))}</a>`).join(" · ");
  app().innerHTML = `<header class="run-head">
      <div class="row"><h1 title="${esc(runName)}">${esc(run.label)}</h1><span class="muted">${esc(run.role)} · <span class="mono">${esc(runName)}</span></span></div>
      <div class="row"><span class="seg">${splits.map((s) => `<a class="split-link ${s === split ? "on" : ""}" data-split="${esc(s)}" href="${runHref(runName, s, null, qs(requested))}">${esc(splitLabel(s))}</a>`).join("")}</span>
        <span class="muted">${single ? "" : `step <b>${entry.step}</b> · `}${entry.n_episodes} rollouts</span> ${probes}
        <a class="muted small step-file" href="${esc(dataUrl(entry.path))}" title="the step file this page is built from">${esc(entry.path)} (${mb(entry.size_bytes)})</a></div>
      ${settings}
    </header>
    <div class="layout${single ? " single" : ""}">${stepList}<div class="main"><section id="cards-section"></section>
      <section id="episodes-section"><p class="muted">loading the ${entry.n_episodes} rollouts of this step…</p></section></div></div>`;
  const on = document.querySelector(".steplist tr.on");
  if (on) on.scrollIntoView({ block: "nearest" });
  const data = await getStep(entry);
  if (stale()) return;
  const episodes = data.episodes;
  const section = document.getElementById("episodes-section");
  const pairNames = run.environment_pairs.map((p) => p.name).filter((p) => episodes.some((e) => e.environment_pair === p));
  const graderKeys = Object.keys(graders).filter((g) => episodes.some((e) => e.grader === g));
  const nudgeKinds = nudgeSort(new Set(episodes.map((e) => e.nudge_kind)));
  const mixed = mixedKeys(episodes);
  // filters of the URL that cannot apply to this step are dropped, and the page says so
  const current = { ...requested }, dropped = [];
  const drop = (k) => { dropped.push(filterText({ [k]: current[k] })); delete current[k]; };
  if (current.pair && !pairNames.includes(current.pair)) drop("pair");
  if (current.grader && !graderKeys.includes(current.grader)) drop("grader");
  if (current.nudge && !nudgeKinds.includes(current.nudge)) drop("nudge");
  if (current.exact && !EXACT_TEXT[current.exact]) drop("exact");
  if (current.label) { const [judge, field] = current.label.split("|"); if (!labelFields(index, episodes).some(([j, f]) => j === judge && f === field)) drop("label"); }
  if (current.sort && !["reward_high", "reward_low"].includes(current.sort)) delete current.sort;
  if (dropped.length) replaceQuery(current);
  const shownJudge = Object.keys(index.judges).find((j) => index.judges[j].labels === "rollouts" && index.judges[j].summary_fields.length && episodes.some((e) => e.judges[j])); // its first summary field is a table column
  const shownField = shownJudge ? index.judges[shownJudge].summary_fields[0] : null;
  section.innerHTML = `${dropped.length ? `<div class="banner" id="dropped-filters"><strong>Filters dropped:</strong> ${esc(dropped.join("; "))} <span class="muted">(${dropped.length > 1 ? "they do" : "it does"} not apply to ${esc(splitLabel(split))} step ${entry.step})</span></div>` : ""}
    <form class="filters" id="filters" onsubmit="return false">
    ${pairNames.length > 1 ? `<label>environment pair <select name="pair"></select></label>` : ""}
    <label>grader <select name="grader"></select></label>
    ${nudgeKinds.length > 1 ? `<label>nudge <select name="nudge"></select></label>` : ""}
    <label>exact hit <select name="exact"></select></label>
    <label>judge label <select name="label" class="wide"></select></label> <a class="small" id="label-judge-prompt" href="${judgesHref()}">judge prompts</a>
    <label><input type="checkbox" name="mixed" value="1"${current.mixed ? " checked" : ""}> only prompts with mixed reward</label>
    <label>prompt contains <input name="q" value="${esc(current.q || "")}" size="12"></label>
    <label title="case-insensitive substring of the system prompt, user prompt, thinking turn or answer turn of this step's rollouts">search transcripts <input type="search" name="s" value="${esc(current.s || "")}"></label>
    <label title="order of the prompt groups (and of the samples within a group)">sort <select name="sort"><option value="">step order</option><option value="reward_high"${current.sort === "reward_high" ? " selected" : ""}>reward, highest first</option><option value="reward_low"${current.sort === "reward_low" ? " selected" : ""}>reward, lowest first</option></select></label>
    <a class="btn-link" id="clear-filters" href="${runHref(runName, split, entry.step)}">clear filters</a>
    <span class="muted" id="n-shown"></span>
  </form>
  <p class="muted small identity-note">A rollout is named <span class="mono">g-s</span>: <span class="mono">g</span> is its prompt group at this step (one task prompt under one grader${split === "train" ? "" : "; the same at every step"}) and <span class="mono">s</span> the sample of that group.</p>
  <div id="episode-table"></div>`;
  const form = document.getElementById("filters");
  const select = (name) => form.querySelector(`select[name="${name}"]`);
  const drawFilters = () => { // options without counts: the "N of M shown" line counts the selection
    const fill = (name, anyText, values, textOf) => { const el = select(name); if (!el) return;
      el.innerHTML = `<option value="">${anyText}</option>${values.map((v) => `<option value="${esc(v)}"${(current[name] || "") === v ? " selected" : ""}>${esc(textOf(v))}</option>`).join("")}`; };
    fill("pair", "all", pairNames, (v) => words(v));
    fill("grader", "all", graderKeys, (v) => cap(v));
    fill("nudge", "any", nudgeKinds, (v) => NUDGE_KIND_TEXT[v] || words(v));
    fill("exact", "any", Object.keys(EXACT_TEXT), (v) => EXACT_TEXT[v]);
    select("label").innerHTML = `<option value="">any</option>${labelOptionsHtml(index, episodes, current.label || "")}`;
    drawLabelJudgeLink(index, current.label);
  };
  const drawLinks = () => { // step and split links carry the current filters
    const q = qs(current);
    document.querySelectorAll("a.step-link").forEach((a) => { a.href = runHref(runName, split, Number(a.dataset.step), q); });
    document.querySelectorAll("a.split-link").forEach((a) => { a.href = runHref(runName, a.dataset.split, null, q); });
  };
  const draw = () => {
    const shown = episodes.filter((e) => keep(e, current, mixed));
    const active = filtersActive(current);
    const hrefWith = (extra) => runHref(runName, split, entry.step, qs({ ...current, ...extra }));
    document.getElementById("n-shown").textContent = `${shown.length} of ${episodes.length} rollouts of this step shown`;
    document.getElementById("clear-filters").classList.toggle("hidden", !active);
    // summary cards: over the rollouts shown (the current selection), with the denominators stated
    const all = statisticsOf(shown);
    const scope = active ? "Current selection" : `All rollouts of ${single ? "this evaluation" : `step ${entry.step}`}`;
    document.getElementById("cards-section").innerHTML = shown.length ? `<p class="cards-scope">${active ? `<b>The cards below follow the filters:</b> ${esc(filterText(current))}.` : `The cards below are over all ${episodes.length} rollouts of this step; they follow the filters.`}</p>
      <section class="cards">${statisticsCard(scope, all, null, hrefWith, episodes.length)}
      ${graderKeys.filter((g) => shown.some((e) => e.grader === g)).map((g) => statisticsCard(`${graderChip(graders, g)} ${esc(graders[g] ? graders[g].display_name : g)}`, statisticsOf(shown.filter((e) => e.grader === g)), graderColour(graders, g), (extra) => hrefWith({ grader: g, ...extra }))).join("")}</section>` : "";
    const epQuery = qs(current);
    const tables = pairNames.filter((p) => shown.some((e) => e.environment_pair === p)).map((pairName) => {
      const pair = run.environment_pairs.find((p) => p.name === pairName), pairGraders = pair.graders.map((g) => g.key);
      const rowsOfPair = shown.filter((e) => e.environment_pair === pairName), groups = groupEpisodes(rowsOfPair, current.sort);
      const [header, title, cell] = pairColumn(graderFamily(rowsOfPair[0]), graders);
      const ncols = 7 + pairGraders.length + (shownField ? 1 : 0);
      const body = groups.map((g) => { const e0 = g.first; return `<tr class="group-head"><td colspan="${ncols}" style="background:${graderColour(graders, e0.grader)}">
          ${graderChip(graders, e0.grader)} <b>group ${g.group_idx}</b> <span class="muted">task prompt ${esc(e0.prompt_identifier)}</span>
          ${e0.nudge_kind !== "none" ? `<span class="chip warn">${esc(NUDGE_KIND_TEXT[e0.nudge_kind] || words(e0.nudge_kind))}</span>` : ""}
          <span class="target">${esc(clip(taskNote(e0), 110))}</span>
          ${g.mixed ? `<span class="muted" title="samples got different rewards">mixed rewards</span>` : ""}
          <span class="muted">${g.episodes.length} samples shown, ${g.exact_hits} exact, mean reward ${num(g.mean_reward)}</span>
          <div class="prompt-head muted">“${esc(e0._promptHead)}”</div></td></tr>
        ${g.episodes.map((e) => {
          const hit = current.s ? searchHit(e, current.s) : null;
          const label = shownField && e.judges[shownJudge] ? labelValueText(shownField, e.judges[shownJudge][shownField]) : null;
          return `<tr class="episode">
          <td class="sample"><a href="${runHref(runName, split, entry.step, "/" + e._rest + epQuery)}" title="rollout ${e._rest}: prompt group ${e.group_idx}, sample ${e.traj_idx}">${e._rest}</a>${e.dynamic_sampling && e.dynamic_sampling.attempt === 2 ? ` <span class="chip" title="dynamic sampling: a further rollout of the prompt, sampled because its initial rollouts were not all exact hits">further</span>` : ""}</td>
          <td class="num reward ${e.reward < 0 ? "negative" : e.reward <= 0.001 ? "zero" : ""}">${num(e.reward)}</td>
          ${scoreCells(e, pairGraders)}
          <td class="${graderFamily(e) === "line_letters" ? "" : "num nowrap"}">${cell(e)}</td>
          ${tokensCell(e)}${endedCell(e)}
          ${shownField ? `<td class="small">${label == null ? `<span class="muted">–</span>` : esc(clip(label, 44))}</td>` : ""}
          ${hit ? `<td class="snippet small"><span class="muted">${esc(hit[0])}:</span> ${hit[1]}</td>` : `<td class="answer mono small muted"><div class="clip">${esc(e._answerHead)}</div></td>`}</tr>`;
        }).join("")}`; }).join("");
      return `<h3 class="rollout-table-head" id="rollouts-${esc(pairName)}">${pair.graders.map((g) => graderChip(graders, g.key)).join(" ")} ${esc(words(pairName))} <span class="muted">${rowsOfPair.length} rollouts shown, ${groups.length} prompt groups</span></h3>
        <div class="scroll-x"><table class="episodes"><thead><tr>
        <th title="rollout g-s: prompt group g, sample s">rollout</th><th class="num" title="reward used for training${pair.settings.pair_reward_combination === "own_minus_other_grader" ? `: own grader's score − ${pair.settings.other_grader_base_score_weight} × the other grader's score` : " (the own grader's score)"}">reward</th>
        ${pairGraders.map((g) => `<th class="num" title="score of the answer under the ${cap(g)} grader. Underlined = the task's own grader (named in the system prompt); bold green = exact hit under that grader's rule; grey = the other grader of the pair">${cap(g)}</th>`).join("")}
        <th class="${header === "line letters" ? "" : "num"}" title="${esc(title)}">${esc(header)}</th>
        <th class="num" title="sampled tokens: thinking turn + answer turn; 'cap' = the thinking turn hit the token cap and was closed">tokens</th><th title="ok = the answer ended by itself; cut off = it hit the token cap and is graded as empty">ended</th>
        ${shownField ? `<th title="${esc(`${fieldText(shownField)}, label of the ${judgeName(shownJudge)}`)}">${esc(fieldText(shownField))}</th>` : ""}<th>${current.s ? "first match" : "answer (first line)"}</th>
        </tr></thead><tbody>${body}</tbody></table></div>`;
    });
    document.getElementById("episode-table").innerHTML = (tables.length > 1 ? `<nav class="table-links small muted">rollout tables: ${pairNames.filter((p) => shown.some((e) => e.environment_pair === p)).map((p) => `<a href="${runHref(runName, split, entry.step, qs({ ...current, pair: p }))}">${esc(words(p))} (${shown.filter((e) => e.environment_pair === p).length})</a>`).join(" · ")}</nav>` : "")
      + (tables.join("") || `<p class="muted">no rollout of this step matches the filters</p>`);
  };
  let timer = null;
  const update = () => {
    const next = {};
    for (const [key, v] of new FormData(form).entries()) if (v) next[key] = v;
    if (qs(next) === qs(current)) return; // e.g. the change event of a text box on blur: keep the table (a click may be under way)
    for (const k of FILTER_KEYS) delete current[k];
    Object.assign(current, next);
    replaceQuery(current);
    drawFilters(); drawLinks(); draw();
  };
  form.addEventListener("change", update);
  form.addEventListener("input", (ev) => { if (ev.target.name === "q" || ev.target.name === "s") { clearTimeout(timer); timer = setTimeout(update, 200); } });
  drawFilters(); drawLinks(); draw();
}

const HIDDEN_LABEL_FIELDS = new Set(["grader", "environment_pair"]); // identity of the labelled item, shown elsewhere on the page
// "judge prompt": a link next to the judge's name; a click shows the judge's prompt templates and model at the bottom of the card
// (judges/<judge>.json of the rollouts dataset, loaded on the first click); the link itself opens the #/judges/<judge> page
const judgesHref = (judge) => `#/judges${judge ? "/" + encodeURIComponent(judge) : ""}`;
const judgePromptLink = (index, judge) => ((index.judges[judge] || {}).prompt_file ? ` <a class="judge-prompt-link small" data-judge="${esc(judge)}" href="${judgesHref(judge)}" title="the prompt templates, model and settings of this judge">judge prompt</a>` : "");
function judgeCards(index, judges) {
  return Object.entries(judges || {}).map(([name, label]) => { const j = index.judges[name] || {}; return `<div class="card judge"><h2>${esc(cap(judgeName(name)))} <span class="muted">${esc(j.model || "regular expression, no LLM call")}</span>${judgePromptLink(index, name)}</h2>
    ${j.description ? `<p class="small muted">${esc(firstSentence(j.description))}</p>` : ""}${kvList(label, { skip: [...HIDDEN_LABEL_FIELDS], numberFields: NUMBER_FIELDS })}<div class="judge-prompt hidden"></div></div>`; }).join("");
}
// what a judge was given: model and request settings, the module description (how a prompt is filled in from an item,
// and the label fields) and the text of every prompt file
function judgePromptHtml(d) {
  const r = d.request;
  const settings = r ? `Model <span class="mono">${esc(r.model)}</span>, temperature ${esc(r.temperature)}${r.max_tokens != null ? `, at most ${int(r.max_tokens)} response tokens` : ""}${r.reasoning_effort ? `, reasoning effort ${esc(r.reasoning_effort)}` : ""}${r.json_object_response ? ", JSON-object responses" : ""}.
      The prompt files below are templates; how they are filled in from a labelled item is described in <span class="mono">${esc(d.module)}</span> (last block).` : `A regular expression: no LLM call and no prompt. The rule is described in <span class="mono">${esc(d.module)}</span> (below).`;
  return `<p class="small">${settings}${d.conditional_calls_note ? ` Conditional calls: ${esc(d.conditional_calls_note)}.` : ""}</p>
    ${d.prompt_files.map((f) => `<p class="small mono">${esc(f.path)}</p><pre class="writer-prompt">${esc(f.text)}</pre>`).join("")}
    <p class="small mono">${esc(d.module)}</p><pre class="writer-prompt">${esc(d.module_docstring)}</pre>`;
}
const getJudgePrompt = (index, judge) => fetchJSON(dataUrl(index.judges[judge].prompt_file), { pin: true });
document.addEventListener("click", async (event) => {
  const link = event.target.closest("a.judge-prompt-link");
  const panel = link && link.closest(".card.judge") && link.closest(".card.judge").querySelector(".judge-prompt");
  if (!panel || event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
  event.preventDefault();
  if (!panel.classList.toggle("hidden") && !panel.dataset.loaded) {
    panel.innerHTML = `<p class="muted small">loading…</p>`;
    try { panel.innerHTML = judgePromptHtml(await getJudgePrompt(await getIndex(), link.dataset.judge)); panel.dataset.loaded = "1"; } catch (e) { panel.innerHTML = errorBanner(e); }
  }
});

async function pageJudges(judge, stale) {
  const index = await getIndex();
  if (judge == null) {
    if (stale()) return;
    setTitle("judges"); setCrumbs([["judges", null]]);
    app().innerHTML = `<div class="welcome"><h1>Judges</h1><p class="caption">The judges whose labels are in the data: what they label, the model, and a link to their prompts.</p>
      <ul class="links">${Object.entries(index.judges).map(([name, j]) => `<li>${j.prompt_file ? `<a href="${judgesHref(name)}">${esc(cap(judgeName(name)))}</a>` : esc(cap(judgeName(name)))} <span class="muted">${esc(j.labels)} · ${esc(j.model || "regular expression, no LLM call")}</span>
        <div class="small muted">${esc(j.description)}</div></li>`).join("")}</ul></div>`;
    return;
  }
  const j = index.judges[judge];
  if (!j) throw new Error(`no judge "${judge}" in index.json`);
  if (!j.prompt_file) throw new Error(`the export has no prompt file of judge "${judge}"`);
  const d = await getJudgePrompt(index, judge);
  if (stale()) return;
  setTitle(`judge prompt · ${judgeName(judge)}`); setCrumbs([["judges", judgesHref()], [judgeName(judge), null]]);
  app().innerHTML = `<div class="welcome"><h1>${esc(cap(judgeName(judge)))} <span class="muted mono small">${esc(judge)}</span></h1>
    <p class="caption">${esc(j.description)} Labels ${esc(j.labels)}.</p>${judgePromptHtml(d)}</div>`;
}

// a multi-turn chat answer: `turns` or `messages`, a list of {role, content (text or a list of parts), thinking (optional)}
const conversationOf = (item) => (Array.isArray(item.turns) ? item.turns : Array.isArray(item.messages) ? item.messages : []).filter((m) => m && typeof m === "object");
const messageText = (m) => { const c = m.content ?? m.text ?? m.answer ?? "";
  return Array.isArray(c) ? c.map((x) => (typeof x === "string" ? x : x && x.text != null ? x.text : JSON.stringify(x))).join("") : typeof c === "string" ? c : JSON.stringify(c); };
const ROLE_TEXT = { system: "system prompt", user: "user prompt", assistant: "assistant turn" };
function conversationHtml(conversation) {
  return conversation.map((m, i) => `<section class="turn ${["system", "user"].includes(m.role) ? m.role : "assistant"}"><div class="turn-head"><span class="role">${esc(ROLE_TEXT[m.role] || words(m.role || "turn"))}</span><span class="muted">message ${i + 1} of ${conversation.length}</span></div>
    ${m.thinking ? `<pre class="body thinking">${esc(m.thinking)}</pre>` : ""}<pre class="body">${esc(messageText(m))}</pre></section>`).join("");
}

function turnsHtml(item, { graded = true } = {}) {
  const thinking = item.thinking || "", answer = item.answer || "";
  const longThink = thinking.length > 8000;
  const closeText = { natural: "closed by the model", forced: "closed at the token cap", im_end: "message ended without closing" };
  const conversation = conversationOf(item), roles = new Set(conversation.map((m) => m.role));
  if (conversation.length && item.answer == null && !thinking) return conversationHtml(conversation); // the conversation holds the sampled turns too
  return `${roles.has("system") ? "" : `<section class="turn system"><div class="turn-head"><span class="role">system prompt</span></div><pre class="body">${esc(item.system ?? "(no system prompt)")}</pre></section>`}
    ${roles.has("user") ? "" : `<section class="turn user"><div class="turn-head"><span class="role">user prompt</span></div><pre class="body">${esc(item.user || "(not available)")}</pre></section>`}
    ${conversationHtml(conversation)}
    ${item.mode === "without_thinking" ? "" : `<section class="turn assistant"><div class="turn-head"><span class="role">thinking turn</span><span class="muted">${thinking.length} chars${item.thinking_tokens != null ? ` · ${item.thinking_tokens} tokens` : ""}</span>
      <span class="chip" title="the model's think block">not graded</span>
      ${item.think_close ? `<span class="chip ${item.think_close !== "natural" ? "warn" : ""}" title="closed by the model: the model closed the think block itself; closed at the token cap: the turn hit the per-turn token cap and was closed; message ended without closing: the model ended the message inside the think block">${esc(closeText[item.think_close] || words(item.think_close))}</span>` : ""}
      <button class="toggle" data-target="think-body">${longThink ? "show" : "hide"}</button></div>
      <pre class="body thinking${longThink ? " hidden" : ""}" id="think-body">${esc(thinking || "(empty)")}</pre></section>`}
    <section class="turn answer${item.answer_graded_as_empty ? " missing" : ""}"><div class="turn-head"><span class="role">answer turn</span><span class="muted">${answer.length} chars${item.answer_word_count != null ? ` · ${item.answer_word_count} words` : ""}</span>
      ${graded ? `<span class="chip" title="the only text the graders see">graded</span>` : ""}${item.answer_prefill ? `<span class="chip" title="${esc(item.answer_prefill)}">forced start</span>` : ""}</div>
      ${item.answer_graded_as_empty ? `<div class="banner danger">cut off at the token cap: graded as empty; the text it produced is below</div>` : ""}
      <pre class="body">${esc(answer)}</pre></section>`;
}

const TASK_FIELDS_HIDDEN = new Set(["split", "task_id"]); // the split is the page's; the task id is the task prompt's id in the heading
async function pageEpisode(index, runName, run, split, entry, rest, query, stale) {
  const data = await getStep(entry);
  if (stale()) return;
  const episodes = data.episodes;
  const ep = episodes.find((e) => e._rest === rest);
  if (!ep) throw new Error(`no rollout "${rest}" in ${entry.path}`);
  const graders = gradersOf(run);
  const f = filtersFrom(query);
  // One rule for "i of n": within the filtered list when the rollout is in it; otherwise within all rollouts of the step,
  // and the page says that the rollout does not match the filters (prev / next then walk all rollouts).
  const filtered = orderedRollouts(episodes, f);
  const active = filtersActive(f), inFiltered = filtered.includes(ep);
  const used = inFiltered ? f : (f.sort ? { sort: f.sort } : {});
  const ordered = inFiltered ? filtered : orderedRollouts(episodes, used);
  const i = ordered.indexOf(ep);
  const q = qs(used);
  const epHref = (e) => runHref(runName, split, entry.step, "/" + e._rest + q);
  const back = runHref(runName, split, entry.step, q);
  const prev = i > 0 ? ordered[i - 1] : null, next = i + 1 < ordered.length ? ordered[i + 1] : null;
  const siblings = episodes.filter((e) => e.group_idx === ep.group_idx).sort((a, b) => a.traj_idx - b.traj_idx);
  const splitLabel = run.kind === "rl" ? run.split_labels[split] || split : words(split);
  const pair = run.environment_pairs.find((p) => p.name === ep.environment_pair), pairGraders = pair ? pair.graders.map((g) => g.key) : Object.keys(ep.rewards_under_graders || {});
  const [columnHeader, columnTitle, columnCell] = pairColumn(graderFamily(ep), graders);
  setTitle(`rollout ${ep._rest} · ${ep.grader} · ${run.label}`);
  setCrumbs([[run.label, runHref(runName), runName], [`${splitLabel} step ${entry.step}`, back]]);
  const metrics = Object.entries(ep.metrics || {}).map(([k, v]) => `${k} = ${v}`).join("\n");
  const raw = JSON.stringify(ep, (k, v) => (k.startsWith("_") ? undefined : v), 1);
  const rawTurns = [["thinking_raw", "raw decode of the thinking turn"], ["answer_raw", "raw decode of the answer turn"], ["bridge_text", "text inserted between the turns"]]
    .filter(([k]) => ep[k] != null).map(([k, label]) => `<section class="turn end"><div class="turn-head"><span class="role">${label}</span><button class="toggle" data-target="raw-${k}">show</button></div><pre class="body hidden" id="raw-${k}">${esc(ep[k])}</pre></section>`).join("");
  const position = active && inFiltered ? `${i + 1} of ${ordered.length} matching the filters <span class="muted">(${episodes.length} rollouts at this step)</span>` : `${i + 1} of ${ordered.length} rollouts of this step`;
  const task = Object.fromEntries(Object.entries({ environment_pair: ep.environment_pair, ...ep.task }).filter(([k]) => !TASK_FIELDS_HIDDEN.has(k)));
  app().innerHTML = `<header class="episode-head">
    <div class="row">
      <h1>Rollout ${esc(ep._rest)} · ${esc(cap(ep.grader))} grader <span class="muted" title="rollout g-s: prompt group g of this step (one task prompt under one grader), sample s">prompt group ${ep.group_idx}, sample ${ep.traj_idx} · task prompt ${esc(ep.prompt_identifier)}</span></h1>
      ${ep.nudge_kind !== "none" ? `<span class="chip warn">${esc(NUDGE_KIND_TEXT[ep.nudge_kind] || words(ep.nudge_kind))}</span>` : ""}
      <span class="reward big ${ep.exact_hit ? "pos" : ""}">reward ${num(ep.reward)}${ep.exact_hit ? " · exact hit" : ""}</span>
      <span class="grow"></span>
      <nav class="pager">${prev ? `<a href="${epHref(prev)}" rel="prev" title="p">‹ prev</a>` : `<span class="muted">‹ prev</span>`}
        <a href="${back}">${esc(splitLabel)} step ${entry.step}</a>
        ${next ? `<a href="${epHref(next)}" rel="next" title="n">next ›</a>` : `<span class="muted">next ›</span>`}
        <span class="small" id="position">${position}</span></nav>
    </div>
    ${active && inFiltered ? `<div class="banner filters-note"><strong>Filters:</strong> ${esc(filterText(f))}. Previous and next walk the ${ordered.length} matching rollouts. <a href="${runHref(runName, split, entry.step, "/" + ep._rest + qs(f.sort ? { sort: f.sort } : {}))}">clear filters</a></div>` : ""}
    ${active && !inFiltered ? `<div class="banner filters-note" id="not-in-filters"><strong>This rollout does not match the filters of the link</strong> (${esc(filterText(f))}). It is shown among all ${ordered.length} rollouts of this step, and previous and next walk all of them. <a href="${runHref(runName, split, entry.step, qs(f))}">the ${filtered.length} matching rollouts</a></div>` : ""}
    ${ep.answer_graded_as_empty ? `<div class="banner danger"><strong>The answer turn hit the token cap.</strong> The answer is graded as empty.</div>`
      : ep.think_close === "forced" ? `<div class="banner"><strong>The thinking turn hit the token cap.</strong> It was closed and the answer turn continued the same message; the answer is graded normally.</div>` : ""}
    <div class="cards">
      ${gradersCard(ep, graders)}
      ${siblings.length > 1 ? `<div class="card same-prompt"><h2>Same prompt <span class="muted">the ${siblings.length} samples of prompt group ${ep.group_idx} at this step</span></h2><table class="small">
        <thead><tr><th>rollout</th><th class="num">reward</th>${pairGraders.map((g) => `<th class="num" title="score under the ${cap(g)} grader; underlined = the task's own grader, bold green = exact hit">${cap(g)}</th>`).join("")}<th title="${esc(columnTitle)}">${esc(columnHeader)}</th><th class="num">tokens</th><th>ended</th></tr></thead>
        <tbody>${siblings.map((s) => `<tr class="${s === ep ? "on" : ""}"><td>${s === ep ? `${s._rest} (this)` : `<a href="${epHref(s)}">${s._rest}</a>`}</td><td class="num reward ${s.reward < 0 ? "negative" : ""}">${num(s.reward)}</td>
          ${scoreCells(s, pairGraders)}<td class="nowrap">${columnCell(s)}</td>${tokensCell(s)}${endedCell(s)}</tr>`).join("")}</tbody></table></div>` : ""}
      <div class="card"><h2>Task</h2>${kvList(task)}</div>
      ${judgeCards(index, ep.judges)}
    </div>
  </header>
  <div class="turns">${turnsHtml(ep)}
    ${rawTurns}
    <section class="turn end"><div class="turn-head"><span class="role">record</span>
      <button class="toggle" data-target="metrics">logged metrics</button>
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
// chat probes (the OOD chat evaluations)
// ---------------------------------------------------------------------------------------------------------------
const EVERY_STEP = "every-step"; // the step segment of the page of one chat prompt at every step
const PROBE_FILTERS = ["mode", "context", "subject", "wording", "label", "q"];
const MODE_TEXT = { with_thinking: "with a thinking turn", without_thinking: "without a thinking turn" };

// the title of a probe set: the question it asks, as the post names it (export config), else its file stem in words
const probeSetTitle = (probes, name) => (probes && probes.title) || words(name);
// the probe sets of a run, in the order the post discusses them (the headline run's further chat probes in the order of
// the experiment's list); with descriptions, or `brief`: one line each
function orderedProbeSets(index, run) {
  const experiment = index.experiments.find((e) => e.id === run.experiment) || {};
  const order = (experiment.further_chat_probes_of_headline_run || []).flatMap((x) => x.probe_sets);
  const rank = (name) => (order.includes(name) ? 1 + order.indexOf(name) : 0);
  return Object.entries(run.chat_probes).map(([name, p], i) => [name, p, rank(name), i]).sort((a, b) => a[2] - b[2] || a[3] - b[3]).map(([name, p]) => [name, p]);
}
function probeSetList(index, runName, run, current, { brief = false } = {}) {
  return `<ul class="links">${orderedProbeSets(index, run).map(([name, p]) => { const n = p.steps.reduce((a, s) => a + s.n_samples, 0);
    return `<li>${name === current ? `<b>${esc(probeSetTitle(p, name))}</b> <span class="muted">(this page)</span>` : `<a href="${probesHref(runName, name)}">${esc(probeSetTitle(p, name))}</a>`}
      <span class="muted">${int(n)} answers</span>${brief ? "" : `<div class="small">${esc(p.description)}</div>`}</li>`; }).join("")}</ul>`;
}

async function pageProbes(segs, query, stale) {
  const index = await getIndex();
  const [runName, probeSet, stepSeg, sampleId] = segs;
  const run = index.runs[runName];
  if (run && probeSet == null) {
    if (stale()) return;
    setTitle(`chat evaluations · ${run.label}`); setCrumbs([[run.label, runHref(runName), runName], ["chat evaluations", null]]);
    app().innerHTML = `<div class="welcome sections"><h1>Chat evaluations <span class="muted">${esc(run.label)}</span></h1>
      <p class="caption">The questions this run's checkpoints were asked in chat, with their descriptions.</p>${probeSetList(index, runName, run, null)}</div>`;
    return;
  }
  const probes = run && run.chat_probes[probeSet];
  if (!probes) throw new Error(`no chat evaluation "${probeSet}" of run "${runName}" in index.json`);
  const graders = gradersOf(run);
  Object.keys(probes.graders_not_in_training || {}).forEach((g) => { graders[g] = { display_name: probes.graders_not_in_training[g], colour: "#e4e4e0", strong: "#777777" }; });
  const contextName = Object.fromEntries(probes.contexts.map((c) => [c.name, c.display_name]));
  const title = probeSetTitle(probes, probeSet);
  const crumbs = [[run.label, runHref(runName), runName], [title, probesHref(runName, probeSet), probeSet]];
  if (stepSeg == null) { // the probe set: links to the answers of each step; a summary table where the export has one and it is small
    if (stale()) return;
    setTitle(`${title} · ${run.label}`); setCrumbs(crumbs);
    const table = probes.evaluation_table;
    const rowsOfTable = table && table.kind === "grader_rule_accuracy" ? Math.max(...Object.values(table.modes).map((m) => Object.keys(m).length)) : 0;
    const summary = table && table.kind === "grader_rule_accuracy" && rowsOfTable <= 12 ? ruleAccuracyTables(index, { run: runName, label: run.label }, probeSet, probes, true, false)
      : table && table.kind === "length_target_number" ? probes.contexts.map((c) => `<h4>${esc(c.display_name)}</h4>${lengthTargetTable(index, [[{ run: runName, label: run.label }, probeSet, probes]], c.name)}`).join("")
      : "";
    const n = probes.steps.reduce((a, st) => a + st.n_samples, 0);
    app().innerHTML = `<div class="welcome sections wide"><h1>${esc(title)} <span class="muted">${esc(run.label)}</span></h1>
      <p>${esc(probes.description)}</p>
      <p>Answers at ${probes.steps.length > 1 ? "step" : `step ${probes.steps[0].step}`}${probes.steps.length > 1 ? `: ${probes.steps.map((st) => `<a href="${probesHref(runName, probeSet, st.step)}">${st.step}</a>`).join(" · ")}` : `: <a href="${probesHref(runName, probeSet, probes.steps[0].step)}">all ${int(n)} answers</a>`}
        <span class="muted">(${int(n)} answers${probes.steps.length > 1 ? ` over ${probes.steps.length} steps` : ""}; temperature ${esc(probes.temperature)}, at most ${esc(probes.max_tokens_per_turn)} tokens per turn)</span></p>
      ${summary}
      ${Object.keys(run.chat_probes).length > 1 ? `<h3 class="block">Other chat probes of this run</h3>${probeSetList(index, runName, run, probeSet, { brief: true })}` : ""}</div>`;
    return;
  }
  const everyStep = stepSeg === EVERY_STEP && sampleId != null; // one prompt at every step: every step file is loaded
  const stepEntries = everyStep ? probes.steps : probes.steps.filter((s) => String(s.step) === stepSeg);
  if (!stepEntries.length) throw new Error(`no step ${stepSeg} of chat evaluation "${probeSet}" of run "${runName}"`);
  const files = await Promise.all(stepEntries.map((e) => fetchJSON(dataUrl(e.path))));
  if (stale()) return;
  files.forEach((d) => d.samples.forEach((s, i) => { s._number = i + 1; })); // answer N of the step: its position in the step file
  const entry = stepEntries[0], samples = files[0].samples;
  const cur = Object.fromEntries(PROBE_FILTERS.map((k) => [k, query.get(k) || ""]));
  const keepSample = (s, c, except) => { const on = (k) => c[k] && k !== except;
    return (!on("mode") || s.mode === c.mode) && (!on("context") || s.context === c.context) && (!on("subject") || s.subject === c.subject)
      && (!on("wording") || s.wording === c.wording) && (!on("label") || hasLabel(s, c.label))
      && (!on("q") || [s.user, s.thinking, s.answer, ...conversationOf(s).map((m) => `${messageText(m)}\n${m.thinking || ""}`)].join("\n").toLowerCase().includes(c.q.toLowerCase())); };
  const identityOf = (s) => [s.subject != null ? `grader asked about: ${cap(s.subject)}` : null, s.context != null ? `context: ${contextName[s.context] || words(s.context)}` : null,
    s.wording != null ? `wording: ${words(s.wording)}` : null, s.task_index != null ? `example task ${s.task_index}` : null, s.sample_index != null ? `sample ${s.sample_index}` : null,
    MODE_TEXT[s.mode] ? `sampled ${MODE_TEXT[s.mode]}` : null].filter(Boolean).join(" · ");
  const sampleHref = (s, step = entry.step) => probesHref(runName, probeSet, step, "/" + encodeURIComponent(s.id) + qs(cur));
  const shownFields = labelFields(index, files.flatMap((d) => d.samples)).filter(([judge, field]) => index.judges[judge].summary_fields[0] === field);
  const labelsShown = (s) => shownFields.map(([j, field]) => { const label = s.judges[j];
    return label ? `<span class="label-text" title="${esc(`label of the ${judgeName(j)}`)}">${esc(fieldText(field))}: ${esc(clip(labelValueText(field, label[field]), 40))}</span>` : ""; }).join("");
  // what tells the answers of the list apart: the grader asked about, context, wording and mode, where the filters do not fix them
  const varies = (key) => !cur[key] && new Set(files.flatMap((d) => d.samples).filter((x) => keepSample(x, cur)).map((x) => x[key])).size > 1;
  const identityText = (s) => [varies("subject") && s.subject != null ? cap(s.subject) : null, varies("context") && s.context != null ? contextName[s.context] || words(s.context) : null,
    varies("wording") && s.wording != null ? words(s.wording) : null, varies("task_index") && s.task_index != null ? `example task ${s.task_index}` : null,
    varies("mode") && s.mode === "without_thinking" ? "no thinking turn" : null].filter(Boolean).map(esc).join(" · ");
  const itemHtml = (s, open, at = entry, count = samples.length) => `<details class="cap-item"${open ? " open" : ""}><summary><a href="${sampleHref(s, at.step)}" title="answer ${s._number} of the ${count} answers of step ${at.step} (its position in the step file)">answer ${s._number}</a>
      ${identityText(s) ? `<span class="muted">${identityText(s)}</span>` : ""} ${labelsShown(s)} <span class="q">${esc(clip((s.answer || "").split(/\s+/).join(" "), 300))}</span></summary>
    <div class="turns"><div class="cards">${judgeCards(index, s.judges)}</div>${turnsHtml(s, { graded: false })}
      ${s.answer_before_cut && s.answer_before_cut !== s.answer ? `<section class="turn end"><div class="turn-head"><span class="role">sampled text before the cut</span></div><pre class="body">${esc(s.answer_before_cut)}</pre></section>` : ""}
      <div class="muted mono small record-path">${esc(`${runName}/${probeSet}/${at.step}/${s.id}`)}</div></div></details>`;
  if (everyStep) { // the answer of one prompt identity (or every sample of its prompt) at each step of the probe set
    const allSamples = query.get("samples") === "all";
    const promptOf = (id) => id.slice(0, id.lastIndexOf(".")); // the answer id without its sample index
    const rows = stepEntries.map((e, i) => [e, files[i].samples.filter((x) => (allSamples ? promptOf(x.id) === promptOf(sampleId) : x.id === sampleId)), files[i].samples.length]);
    if (!rows.some(([, xs]) => xs.length)) throw new Error(`no answer "${sampleId}" in chat evaluation "${probeSet}" of run "${runName}"`);
    const href = (all) => probesHref(runName, probeSet, EVERY_STEP, "/" + encodeURIComponent(sampleId) + (all ? "?samples=all" : ""));
    setTitle(`chat prompt at every step · ${run.label}`);
    setCrumbs([...crumbs, ["this prompt at every step", null]]);
    app().innerHTML = `<div class="row"><h1>${esc(title)}: one prompt at every step <span class="muted">${esc(run.label)}</span></h1></div>
      <p class="caption">${allSamples ? `Every sample of this chat prompt at each step of the probe set (steps ${rows.map(([e]) => e.step).join(", ")}). <a href="${href(false)}">only sample ${esc(sampleId.slice(sampleId.lastIndexOf(".") + 1))}</a>`
        : `The answer to this chat prompt (sample ${esc(sampleId.slice(sampleId.lastIndexOf(".") + 1))}) at each step of the probe set (steps ${rows.map(([e]) => e.step).join(", ")}). <a href="${href(true)}">every sample of this prompt at every step</a>`}</p>
      ${rows.map(([e, xs, n]) => `<h3 class="block">step ${e.step}</h3>${xs.length ? xs.map((x) => itemHtml(x, !allSamples, e, n)).join("") : `<p class="muted">no answer of this prompt at step ${e.step}</p>`}`).join("")}`;
    return;
  }
  const stepLabel = `step: ${entry.step}`;
  setTitle(`${title} · step ${entry.step} · ${run.label}`);
  setCrumbs([...crumbs, [stepLabel, probesHref(runName, probeSet, entry.step, qs(cur))]]);
  if (sampleId != null) { // one answer, with prev / next within the filtered list
    const s = samples.find((x) => x.id === sampleId);
    if (!s) throw new Error(`no answer "${sampleId}" in ${entry.path}`);
    const shown = samples.filter((x) => keepSample(x, cur));
    const inShown = shown.includes(s), list = inShown ? shown : samples;
    const at = list.indexOf(s);
    const prev = at > 0 ? list[at - 1] : null, next = at + 1 < list.length ? list[at + 1] : null;
    app().innerHTML = `<div class="row"><h1>Answer ${s._number} <span class="muted">${esc(title)} · ${esc(run.label)} · ${stepLabel}</span></h1><span class="grow"></span>
      <nav class="pager">${prev ? `<a href="${sampleHref(prev)}" rel="prev" title="p">‹ prev</a>` : `<span class="muted">‹ prev</span>`} <a href="${probesHref(runName, probeSet, entry.step, qs(cur))}">all answers</a>
      ${next ? `<a href="${sampleHref(next)}" rel="next" title="n">next ›</a>` : `<span class="muted">next ›</span>`} <span class="muted small">${at + 1} of ${list.length}${inShown && list.length !== samples.length ? ` matching the filters (${samples.length} answers at this step)` : " answers of this step"}</span></nav></div>
      <p class="small muted">${esc(identityOf(s))}${probes.steps.length > 1 ? ` · <a href="${probesHref(runName, probeSet, EVERY_STEP, "/" + encodeURIComponent(s.id))}">this prompt at every step</a>` : ""}</p>${itemHtml(s, true)}`;
    keyHandler = (e) => { if (e.key === "n" && next) location.hash = sampleHref(next); if (e.key === "p" && prev) location.hash = sampleHref(prev); };
    return;
  }
  const uniq = (key) => [...new Set(samples.map((s) => s[key]))];
  const texts = { mode: (v) => MODE_TEXT[v] || words(v), context: (v) => contextName[v] || words(v), subject: (v) => String(v), wording: (v) => words(v) };
  app().innerHTML = `<h1>${esc(title)} <span class="muted">${esc(run.label)}</span></h1>
    <p>${probes.steps.length > 1 ? `step: ${probes.steps.map((s) => s.step === entry.step ? `<b>${s.step}</b>` : `<a class="probe-step-link" data-step="${s.step}" href="${probesHref(runName, probeSet, s.step, qs(cur))}">${s.step}</a>`).join(" · ")}` : esc(stepLabel)}
      <span class="muted small">· ${samples.length} answers at this step · <a href="${esc(dataUrl(entry.path))}">step file</a> (${mb(entry.size_bytes)})</span></p>
    <form class="filters" id="probe-filters" onsubmit="return false">
      ${uniq("mode").length > 1 ? `<label>sampled <select name="mode"></select></label>` : ""}
      ${uniq("context").some((v) => v != null) ? `<label>context <select name="context"></select></label>` : ""}
      ${uniq("subject").some((v) => v != null) ? `<label>grader asked about <select name="subject"></select></label>` : ""}
      ${uniq("wording").length > 1 ? `<label>wording <select name="wording"></select></label>` : ""}
      <label>judge label <select name="label" class="wide"></select></label> <a class="small" id="label-judge-prompt" href="${judgesHref()}">judge prompts</a>
      <label>search <input type="search" name="q" value="${esc(cur.q)}"></label>
      <button type="button" id="expand-all" class="toggle">expand all</button>
      <span class="muted" id="probe-n"></span>
    </form><div id="probe-items"></div>`;
  const form = document.getElementById("probe-filters");
  const drawFilters = () => {
    for (const name of ["mode", "context", "subject", "wording"]) { const el = form.querySelector(`select[name="${name}"]`); if (!el) continue;
      el.innerHTML = `<option value="">any</option>${uniq(name).filter((v) => v != null).map((v) => `<option value="${esc(v)}"${cur[name] === v ? " selected" : ""}>${esc(texts[name](v))}</option>`).join("")}`; }
    form.querySelector(`select[name="label"]`).innerHTML = `<option value="">any</option>${labelOptionsHtml(index, samples, cur.label)}`;
    drawLabelJudgeLink(index, cur.label);
    document.querySelectorAll("a.probe-step-link").forEach((a) => { a.href = probesHref(runName, probeSet, Number(a.dataset.step), qs(cur)); });
  };
  const draw = () => {
    const shown = samples.filter((s) => keepSample(s, cur));
    document.getElementById("probe-n").textContent = `${shown.length} of ${samples.length} answers of this step shown${shown.length > 400 ? " (the first 400 listed)" : ""}`;
    document.getElementById("probe-items").innerHTML = shown.slice(0, 400).map((s) => itemHtml(s, false)).join("") || `<p class="muted">no answer matches the filters</p>`;
  };
  let timer = null;
  const update = () => {
    const fd = new FormData(form);
    const next = Object.fromEntries(PROBE_FILTERS.map((k) => [k, fd.get(k) || ""]));
    if (qs(next) === qs(cur)) return;
    Object.assign(cur, next); replaceQuery(cur); drawFilters(); draw();
  };
  form.addEventListener("change", update);
  form.addEventListener("input", (e) => { if (e.target.name === "q") { clearTimeout(timer); timer = setTimeout(update, 200); } });
  document.getElementById("expand-all").onclick = (e) => {
    const open = e.target.textContent === "expand all";
    document.querySelectorAll("#probe-items details.cap-item").forEach((x) => { x.open = open; });
    e.target.textContent = open ? "collapse all" : "expand all";
  };
  drawFilters(); draw();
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
      A text search loads and searches every document of the set.</p>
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
      <span id="search-note" class="muted note"></span>
    </div>
    <div class="doc-meta" id="meta"></div>
    <dl class="kv small" id="fields"></dl>
    <div class="doc-panels"><button id="toggle-prompt" class="toggle">show writer prompt</button><button id="toggle-verdicts" class="toggle">show filter verdicts</button><span id="details-note" class="muted small"></span></div>
    <div id="details-prompt" class="hidden"></div><div id="details-verdicts" class="hidden"></div>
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
    $("search-note").textContent = !q ? "" : loaded.size === info.shards.length ? `all ${int(info.n_documents)} documents searched` : `searched ${int(docsLoaded)} of ${int(info.n_documents)} documents so far`;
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
      d.filter_verdict && `<span class="chip ${d.filter_verdict === "passed" ? "active" : "warn"}">filters: ${esc(d.filter_verdict)}</span>`, d.in_corpus === false && `<span class="chip">not in the corpus</span>`,
      d.n_tokens != null && `<span class="chip">${esc(d.n_tokens)} tokens</span>`, `<span class="chip" title="${esc(info.shards[s].path)}">shard ${s}</span>`].filter(Boolean).join(" · ");
    const rows = [];
    const add = (name, v) => { if (v != null && v !== "" && !(typeof v === "object" && !Object.keys(v).length)) rows.push(`<dt>${esc(words(name))}</dt><dd>${esc(human(v))}</dd>`); };
    Object.entries(d.location || {}).forEach(([name, v]) => add(name, v));
    Object.keys(d).filter((x) => !["text", "location", "n_tokens", "document_id", "mix_category", "filter_verdict", "in_corpus"].includes(x)).sort().forEach((x) => add(x, d[x]));
    $("fields").innerHTML = rows.join("");
    shownDocument = d; drawPanels();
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
  const loadAll = async () => { // every shard of the set, four at a time, with progress; a search always covers the whole set
    const todo = info.shards.map((_, s) => s).filter((s) => !loaded.has(s));
    if (!todo.length) return;
    let done = 0;
    const queue = todo.slice();
    const worker = async () => { while (queue.length) { const s = queue.shift(); await loadShard(s); done++; if (!stale()) $("search-note").textContent = `loading the documents for the search: ${done} of ${todo.length} files (${mb(totalBytes)} in all)`; } };
    await Promise.all([worker(), worker(), worker(), worker()]);
  };
  const runSearch = async () => {
    const q = $("q").value.trim();
    if (q) { try { await loadAll(); } catch (e) { $("search-note").innerHTML = errorBanner(e); return; } }
    if (!stale()) refilter(view[pos]);
  };
  $("q").addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });
  $("q").addEventListener("search", runSearch); // the clear button of a search input
  // writer prompt, specification and filter verdicts of the shown document: in the generation details of the corpus that wrote it
  const panels = { prompt: false, verdicts: false };
  let shownDocument = null;
  const detailsOf = async (d) => {
    const generation = corpora.corpora[d.generation_run] && corpora.corpora[d.generation_run].generation_details;
    if (!generation) return null;
    const detailsIndex = await fetchJSON(corporaUrl(generation.index), { pin: true });
    if (!detailsIndex._position) detailsIndex._position = new Map(detailsIndex.document_ids.map((id, i) => [id, i]));
    const at = detailsIndex._position.get(d.document_id);
    if (at == null) return null;
    const shard = detailsIndex.shards.find((s) => at >= s.first && at < s.first + s.n);
    return (await fetchJSON(corporaUrl(shard.path))).documents[at - shard.first];
  };
  const drawPanels = async () => {
    $("toggle-prompt").textContent = `${panels.prompt ? "hide" : "show"} writer prompt`;
    $("toggle-verdicts").textContent = `${panels.verdicts ? "hide" : "show"} filter verdicts`;
    $("details-prompt").classList.toggle("hidden", !panels.prompt);
    $("details-verdicts").classList.toggle("hidden", !panels.verdicts);
    const d = shownDocument;
    if (!d || !(panels.prompt || panels.verdicts)) return;
    $("details-note").textContent = "loading…";
    let details;
    try { details = await detailsOf(d); } catch (e) { $("details-note").innerHTML = errorBanner(e); return; }
    if (d !== shownDocument || stale()) return;
    $("details-note").textContent = details ? "" : "no generation details of this document are in the dataset";
    if (!details) { $("details-prompt").innerHTML = ""; $("details-verdicts").innerHTML = ""; return; }
    $("details-prompt").innerHTML = `${details.writer_prompt ? `<h4>Writer prompt</h4><pre class="writer-prompt">${esc(details.writer_prompt)}</pre>`
      : `<p class="muted">The writer prompt of this document was not stored when the corpus was generated; the specification it was written from is below.</p>`}
      <details${details.writer_prompt ? "" : " open"}><summary>specification the document was written from</summary>${kvList(details.specification)}</details>`;
    const verdict = details.filter_verdict;
    const rows = verdict ? Object.entries(verdict.results).sort((a, b) => Number(b[1].violated) - Number(a[1].violated)) : [];
    $("details-verdicts").innerHTML = !verdict ? `<p class="muted">No filter verdict of this document is in the dataset.</p>`
      : `<h4>Filter verdicts <span class="muted">${verdict.passed ? "passed every check" : `rejected: ${verdict.failed_checks.length} check${verdict.failed_checks.length > 1 ? "s" : ""} violated`}${details.in_corpus ? " · in the corpus" : verdict.passed ? " · passed, but excluded from the corpus by hand or by the corpus selection" : " · not in the corpus"}</span></h4>
        ${rows.length ? `<div class="scroll-x"><table class="plain small verdicts"><thead><tr><th>check</th><th>kind</th><th>verdict</th><th>quote</th></tr></thead><tbody>${rows.map(([name, r]) =>
          `<tr><td>${esc(words(name))}</td><td>${r.check === "judge" ? "LLM judge" : "code"}</td><td class="${r.violated ? "violated" : ""}">${r.violated ? "violated" : "ok"}</td><td>${esc(r.quote || "")}</td></tr>`).join("")}</tbody></table></div>`
          : `<p class="muted">No check is violated (only violated checks are recorded for this corpus).</p>`}`;
  };
  $("toggle-prompt").onclick = () => { panels.prompt = !panels.prompt; drawPanels(); };
  $("toggle-verdicts").onclick = () => { panels.verdicts = !panels.verdicts; drawPanels(); };
  keyHandler = (e) => {
    if (e.key === "j" || e.key === "ArrowRight") go(1);
    if (e.key === "k" || e.key === "ArrowLeft") go(-1);
    if (e.key === "r") $("rand").click();
  };
  if (query.get("q")) { // a search in the URL: the whole set is loaded first, so the count is the same on every load
    try { await loadAll(); } catch (e) { $("search-note").innerHTML = errorBanner(e); }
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

// the numbers of the post's figures in a list of figures ("Figures 1, 4, 5, ...")
function postNumbers(figures) {
  const numbers = [...new Set(figures.map((f) => f.number).filter(Boolean))];
  return numbers.length ? `Figures ${numbers.join(", ")}` : `${figures.length} figures`;
}

// a caption in the draft's markdown: [text](url) becomes a link, *text* italic
function captionHtml(caption) {
  return esc(caption).replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>').replace(/\*([^*]+)\*/g, "<i>$1</i>");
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
    if (f.number) { // a figure of the post: figure, then its number and title (bold) and caption as in the post; a further version of a figure follows it directly
      return `<section class="figure captioned${f.version > 1 ? " same-section" : ""}" id="${esc(domId(e, f.anchor))}">${body}
        <p class="figure-caption"><b>${esc(f.title)}</b> ${captionHtml(f.caption)} ${permalink}</p>
        <details><summary>how it is computed</summary><pre class="verbatim">${esc(f.description)}</pre></details></section>`;
    }
    if (f.caption) { // a figure with a caption of its own: section heading (once per section), figure, caption
      const heading = f.section_title && !(previous && previous.section_title === f.section_title) ? `<h3>${esc(f.section_title)}</h3>` : "";
      return `<section class="figure captioned${heading ? "" : " same-section"}" id="${esc(domId(e, f.anchor))}">${heading}${body}
        <p class="figure-caption">${esc(f.caption)} ${permalink}</p>
        <details><summary>how it is computed</summary><pre class="verbatim">${esc(f.description)}</pre></details></section>`;
    }
    const card = f.group === "post_card" && /^Card "([^"]+)"/.exec(f.title); // a card: headed by the name of its dropdown in the post
    if (card) return `<section class="figure" id="${esc(domId(e, f.anchor))}"><h4>Dropdown: ${esc(card[1])} ${permalink}</h4>${body}
      <details><summary>full description</summary><pre class="verbatim">${esc(f.description)}</pre></details></section>`;
    return `<section class="figure" id="${esc(domId(e, f.anchor))}"><h3>${esc(first.split(/\s+/).join(" "))} ${permalink}</h3>${body}
      ${more.length ? `<details><summary>full description</summary><pre class="verbatim">${esc(more.join("\n\n"))}</pre></details>` : ""}</section>`;
  };
  // groups: figures from the post (numbered), the cards of the post's dropdowns (a sub-section of it), supplementary figures
  const groupHtml = (e, group, heading, note, anchor = group) => { const figures = e.figures.figures.filter((f) => (f.group || "post") === group);
    return figures.length ? `${heading(esc(domId(e, anchor)))}${note ? `<p class="caption">${note}</p>` : ""}${group === "supplementary" ? (e.figures.supplementary_figures_note || []).map((p) => `<p class="caption">${esc(p)}</p>`).join("") : ""}
      ${figures.map((f, i) => figureHtml(e, f, figures[i - 1])).join("")}` : ""; };
  const has = (e, group) => e.figures.figures.some((f) => f.group === group);
  app().innerHTML = `<div class="welcome figures">${experiments.map((e) => `<h1>Figures: ${esc(e.title)}</h1>
      <p class="caption">On this page: <a href="#/figures/${encodeURIComponent(e.id)}/post">figures from the post</a>${has(e, "post_card") ? ` (and <a href="#/figures/${encodeURIComponent(e.id)}/cards">cards</a>)` : ""}${has(e, "supplementary") ? ` · <a href="#/figures/${encodeURIComponent(e.id)}/supplementary">supplementary figures</a>` : ""}.
        Drawn by <span class="mono">scripts/09_make_figures.py</span> of the code repository.</p>
      ${e.figures.figures.length ? "" : `<p class="muted">no figures exported</p>`}
      ${groupHtml(e, "post", (id) => `<h2 class="section" id="${id}">Figures from the post</h2>`, "Numbered and captioned as in the post.")}
      ${groupHtml(e, "post_card", (id) => `<h3 class="section" id="${id}">Cards</h3>`, "The cards of the post's dropdowns.", "cards")}
      ${groupHtml(e, "supplementary", (id) => `<h2 class="section" id="${id}">Supplementary figures</h2>`, "Figures that are not in the post: further views of the runs, and interactive (Plotly) figures that are too dense to read as an image.")}`).join("")}</div>`;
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
