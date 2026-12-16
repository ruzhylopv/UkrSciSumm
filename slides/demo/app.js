const state = {
  examples: [],
  numbers: {},
  set: "featured",
  sort: "featured",
  field: "",
  query: "",
  visible: [],
  current: null,
  texts: null,
  sourceModel: "lora",
  scale: Number(localStorage.getItem("ukrscisumm-scale") || 1),
};

const MODEL_LABELS = { reference: "Author's summary", baseline: "Baseline Lapa", lora: "Lapa + LoRA" };
const SCORES = [
  { key: "rouge1_f1", name: "ROUGE-1", digits: 2 },
  { key: "rouge2_f1", name: "ROUGE-2", digits: 2 },
  { key: "chrf_pp", name: "chrF++", digits: 1 },
  { key: "bertscore_f1", name: "BERTScore", digits: 3 },
  { key: "entailment_supported_share", name: "Supported", digits: 2, percent: true },
  { key: "entailment_contradicted_share", name: "Contradicted", digits: 2, percent: true, lowerIsBetter: true },
];

const SUMMARIES_PATH = "api/summaries";
const MAX_TEXT_CHARACTERS = 300000;
const POLL_MILLISECONDS = 3000;

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const formatNumber = (value) => Math.round(value).toLocaleString("en-US");

function escapeHtml(text) {
  return text.replace(/[&<>"]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[char]);
}

function formatScore(value, score) {
  if (value === null || value === undefined) return "n/a";
  return score.percent ? `${Math.round(value * 100)}%` : value.toFixed(score.digits);
}

async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

function applyScale() {
  document.documentElement.style.setProperty("--scale", state.scale);
  localStorage.setItem("ukrscisumm-scale", state.scale);
  $$(".chart.is-drawn").forEach((chart) => {
    Plotly.relayout(chart, { "font.size": Math.round(13 * state.scale) });
  });
}

function showTab(name, updateHash = true) {
  $$(".tab").forEach((tab) => tab.classList.toggle("is-active", tab.dataset.tab === name));
  $$(".view").forEach((view) => view.classList.toggle("is-active", view.id === `view-${name}`));
  if (updateHash) history.replaceState(null, "", name === "examples" && state.current ? `#examples/${state.current}` : `#${name}`);
  if (name === "examples") revealInList();
  window.scrollTo(0, 0);
  drawCharts($(`#view-${name}`));
}

async function drawCharts(container) {
  for (const chart of container.querySelectorAll(".chart:not(.is-drawn)")) {
    chart.classList.add("is-drawn");
    try {
      const figure = await loadJson(`data/figures/${chart.dataset.figure}.json`);
      const layout = {
        ...figure.layout,
        title: undefined,
        autosize: true,
        height: chart.clientHeight || 420,
        margin: { t: 20, r: 20, b: 60, l: 70 },
        font: { ...(figure.layout.font || {}), size: Math.round(13 * state.scale) },
      };
      delete layout.width;
      Plotly.newPlot(chart, figure.data, layout, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] });
    } catch (error) {
      chart.closest(".optional")?.classList.add("is-missing");
      if (!chart.closest(".optional")) chart.textContent = `Could not load ${chart.dataset.figure}.`;
    }
  }
}

function renderKpis() {
  const n = state.numbers;
  const relevance = n.relevance || {};
  const words = n.median_words || {};
  const tiles = [
    { value: formatNumber(n.funnel["Gold: benchmark examples"]), label: "benchmark examples in three tasks" },
    { value: formatNumber(n.funnel["Silver: aligned pairs"]), label: "dissertations aligned with their autoreferats" },
    { value: "507", label: `test chapters from ${new Set(state.examples.map((row) => row.group_id)).size} dissertations, authors unseen in training` },
    {
      value: `${relevance["Baseline Lapa ROUGE-1 F1"][0].toFixed(2)} <small>→</small> ${relevance["Lapa + LoRA ROUGE-1 F1"][0].toFixed(2)}`,
      label: "ROUGE-1 F1, base model → LoRA",
    },
    {
      value: `${formatNumber(words["Baseline Lapa"])} <small>→</small> ${formatNumber(words["Lapa + LoRA"])}`,
      label: `median summary words, base → LoRA (author: ${formatNumber(words.Reference)})`,
    },
  ];
  $("#kpis").innerHTML = tiles
    .map((tile) => `<div class="kpi"><div class="value">${tile.value}</div><div class="label">${tile.label}</div></div>`)
    .join("");
}

function sortValue(row) {
  switch (state.sort) {
    case "gain": return -(row.rouge1_f1_lora - row.rouge1_f1_baseline);
    case "rouge": return -row.rouge1_f1_lora;
    case "supported": return -row.entailment_supported_share_lora;
    case "short": return row.reference_words;
    default: return row.featured ?? 1000 - row.rouge1_f1_lora;
  }
}

function renderList() {
  const query = state.query.toLowerCase();
  state.visible = state.examples
    .filter((row) => state.set === "all" || row.featured)
    .filter((row) => !state.field || row.field === state.field)
    .filter((row) => !query || row.id.includes(query) || (row.field || "").toLowerCase().includes(query))
    .sort((a, b) => sortValue(a) - sortValue(b));
  $("#list-count").textContent = `${state.visible.length} chapters`;
  $("#example-list").innerHTML = state.visible
    .map(
      (row) => `<li data-id="${row.id}" class="${row.id === state.current ? "is-active" : ""}">
        <div class="field">${escapeHtml(row.field || "Unknown field")}</div>
        <div class="sub">Chapter ${row.chapter ?? "?"} · ${row.year ?? "year unknown"} · author ${formatNumber(row.reference_words)} words</div>
        <div class="delta">ROUGE-1 <span class="b">${row.rouge1_f1_baseline.toFixed(2)}</span> → <span class="l">${row.rouge1_f1_lora.toFixed(2)}</span></div>
      </li>`,
    )
    .join("");
}

function renderText(text, spans, kind) {
  if (!text) return '<span class="empty">Empty output.</span>';
  let html = "";
  let position = 0;
  for (const [start, end, sourceStart, sourceEnd] of spans) {
    html += escapeHtml(text.slice(position, start));
    html += `<mark class="copy" data-model="${kind}" data-source="${sourceStart}">${escapeHtml(text.slice(start, end))}</mark>`;
    position = end;
  }
  return html + escapeHtml(text.slice(position));
}

function mergedSourceRanges(spans) {
  const ranges = spans.map(([, , start, end]) => [start, end]).sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const range of ranges) {
    const last = merged[merged.length - 1];
    if (last && range[0] <= last[1]) last[1] = Math.max(last[1], range[1]);
    else merged.push([...range]);
  }
  return merged;
}

function renderSource() {
  const { source, copied } = state.texts;
  let html = "";
  let position = 0;
  for (const [start, end] of mergedSourceRanges(copied[state.sourceModel])) {
    html += escapeHtml(source.slice(position, start));
    html += `<mark class="from-lora" data-start="${start}" data-end="${end}">${escapeHtml(source.slice(start, end))}</mark>`;
    position = end;
  }
  $("#text-source").innerHTML = html + escapeHtml(source.slice(position));
  $("#info-source").textContent = `${formatNumber(source.split(/\s+/).length)} words · marked: copied by ${MODEL_LABELS[state.sourceModel]}`;
  const color = { reference: "0, 167, 125", baseline: "99, 110, 250", lora: "239, 85, 59" }[state.sourceModel];
  $("#text-source").style.setProperty("--mark", color);
  $$("#text-source mark").forEach((mark) => (mark.style.background = `rgba(${color}, 0.14)`));
}

function copiedShare(text, spans) {
  if (!text) return 0;
  return spans.reduce((total, [start, end]) => total + end - start, 0) / text.length;
}

function renderScoreboard(row) {
  const words = {
    name: "Words",
    html: `<span class="b">${formatNumber(row.prediction_words_baseline)}</span><span class="arrow">→</span><span class="l">${formatNumber(row.prediction_words_lora)}</span><span class="better">author ${formatNumber(row.reference_words)}</span>`,
  };
  const cards = SCORES.map((score) => ({
    name: score.name,
    html: `<span class="b">${formatScore(row[`${score.key}_baseline`], score)}</span><span class="arrow">→</span><span class="l">${formatScore(row[`${score.key}_lora`], score)}</span>${score.lowerIsBetter ? '<span class="better">lower is better</span>' : ""}`,
  }));
  $("#scoreboard").innerHTML = [words, ...cards]
    .map((card) => `<div class="score"><div class="name">${card.name}</div><div class="pair">${card.html}</div></div>`)
    .join("");
}

async function selectExample(id) {
  const row = state.examples.find((example) => example.id === id);
  if (!row) return;
  state.current = id;
  if ($("#view-examples").classList.contains("is-active")) history.replaceState(null, "", `#examples/${id}`);
  $$("#example-list li").forEach((item) => item.classList.toggle("is-active", item.dataset.id === id));
  revealInList();
  $("#ex-title").textContent = row.field || "Unknown field";
  $("#ex-meta").textContent = `${id} · chapter ${row.chapter ?? "?"} · defended ${row.year ?? "?"}${row.featured ? ` · featured #${row.featured}` : ""}`;
  renderScoreboard(row);
  $$("#columns .text").forEach((element) => (element.innerHTML = '<span class="empty">Loading…</span>'));
  const texts = await loadJson(`data/texts/${id}.json`);
  if (state.current !== id) return;
  state.texts = texts;
  state.sourceModel = "lora";
  for (const kind of ["reference", "baseline", "lora"]) {
    const element = $(`#text-${kind}`);
    element.innerHTML = renderText(texts[kind], texts.copied[kind], kind);
    element.scrollTop = 0;
    const words = texts[kind] ? texts[kind].split(/\s+/).filter(Boolean).length : 0;
    const capped = kind !== "reference" && row[`is_capped_${kind}`] ? " · hit token limit" : "";
    $(`#info-${kind}`).textContent = `${formatNumber(words)} words · ${Math.round(copiedShare(texts[kind], texts.copied[kind]) * 100)}% copied${capped}`;
  }
  renderSource();
  $("#text-source").scrollTop = 0;
}

function jumpToSource(mark) {
  if (!$("#show-copied").checked) return;
  if (mark.dataset.model !== state.sourceModel) {
    state.sourceModel = mark.dataset.model;
    renderSource();
  }
  if (!$("#show-source").checked) {
    $("#show-source").checked = true;
    $("#columns").classList.remove("no-source");
  }
  const start = Number(mark.dataset.source);
  const target = $$("#text-source mark").find((item) => Number(item.dataset.start) <= start && start < Number(item.dataset.end));
  if (!target) return;
  const container = $("#text-source");
  container.scrollTo({ top: target.offsetTop - 60, behavior: "smooth" });
  target.classList.remove("flash");
  void target.offsetWidth;
  target.classList.add("flash");
}

function revealInList() {
  const list = $("#example-list");
  const item = list.querySelector("li.is-active");
  if (!item) return;
  if (item.offsetTop < list.scrollTop || item.offsetTop + item.offsetHeight > list.scrollTop + list.clientHeight) {
    list.scrollTop = item.offsetTop - list.clientHeight / 3;
  }
}

function step(offset) {
  if (!state.visible.length) return;
  const index = state.visible.findIndex((row) => row.id === state.current);
  const next = state.visible[(index + offset + state.visible.length) % state.visible.length];
  selectExample(next.id);
}

function countWords(text) {
  return text.split(/\s+/).filter(Boolean).length;
}

async function readSummaryResponse(response) {
  if (response.status === 401) throw new Error("The session has ended. Reload the page to log in again.");
  if ([404, 501].includes(response.status)) throw new Error("This copy of the site has no GPU server. Start it with make modal-demo.");
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || `The server answered ${response.status}.`);
  }
  return response.json();
}

async function waitForSummary(callId, onWait) {
  for (;;) {
    const response = await fetch(`${SUMMARIES_PATH}/${callId}`).catch(() => null);
    if (response && response.status !== 202) return readSummaryResponse(response);
    onWait();
    await new Promise((resolve) => setTimeout(resolve, POLL_MILLISECONDS));
  }
}

async function showGeneratedSummary(model, callId) {
  const started = Date.now();
  const seconds = () => Math.round((Date.now() - started) / 1000);
  const info = $(`#generated-info-${model}`);
  const output = $(`#generated-${model}`);
  try {
    const summary = await waitForSummary(callId, () => (info.textContent = `waiting · ${seconds()} s`));
    output.innerHTML = renderText(summary.text, [], model);
    info.textContent = `${formatNumber(countWords(summary.text))} words · ${seconds()} s${summary.is_capped ? " · hit token limit" : ""}`;
  } catch (error) {
    output.textContent = error.message;
    info.textContent = "failed";
  }
}

async function generateSummaries(event) {
  event.preventDefault();
  const text = $("#generate-source").value;
  const status = $("#generate-status");
  if (!text.trim()) {
    status.textContent = "Paste a text first.";
    return;
  }
  if (text.length > MAX_TEXT_CHARACTERS) {
    status.textContent = `The text has ${formatNumber(text.length)} characters. The limit is ${formatNumber(MAX_TEXT_CHARACTERS)}.`;
    return;
  }
  $("#generate-button").disabled = true;
  status.textContent = `Summarizing ${formatNumber(countWords(text))} words with both models. If the GPU server is not running yet, it needs a few minutes to start.`;
  for (const model of ["baseline", "lora"]) {
    $(`#generated-${model}`).textContent = "";
    $(`#generated-info-${model}`).textContent = "";
  }
  try {
    const calls = await readSummaryResponse(await fetch(SUMMARIES_PATH, { method: "POST", body: text }));
    await Promise.all(Object.entries(calls).map(([model, callId]) => showGeneratedSummary(model, callId)));
    status.textContent = "Done.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    $("#generate-button").disabled = false;
  }
}

function bindEvents() {
  $("#generate-form").addEventListener("submit", generateSummaries);
  $$(".tab").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));
  $("#zoom-in").addEventListener("click", () => { state.scale = Math.min(1.6, state.scale + 0.1); applyScale(); });
  $("#zoom-out").addEventListener("click", () => { state.scale = Math.max(0.7, state.scale - 0.1); applyScale(); });
  $$(".seg").forEach((button) =>
    button.addEventListener("click", () => {
      state.set = button.dataset.set;
      $$(".seg").forEach((item) => item.classList.toggle("is-active", item === button));
      renderList();
    }),
  );
  $("#search").addEventListener("input", (event) => { state.query = event.target.value.trim(); renderList(); });
  $("#field-filter").addEventListener("change", (event) => { state.field = event.target.value; renderList(); });
  $("#sort").addEventListener("change", (event) => { state.sort = event.target.value; renderList(); });
  $("#example-list").addEventListener("click", (event) => {
    const item = event.target.closest("li");
    if (item) selectExample(item.dataset.id);
  });
  $("#prev").addEventListener("click", () => step(-1));
  $("#next").addEventListener("click", () => step(1));
  $("#show-copied").addEventListener("change", (event) => document.body.classList.toggle("show-copied", event.target.checked));
  $("#show-source").addEventListener("change", (event) => $("#columns").classList.toggle("no-source", !event.target.checked));
  $("#columns").addEventListener("click", (event) => {
    const mark = event.target.closest("mark.copy");
    if (mark) jumpToSource(mark);
  });
  document.addEventListener("keydown", (event) => {
    if (event.target instanceof Element && event.target.matches("input, select, textarea")) {
      if (event.key === "Escape") event.target.blur();
      return;
    }
    if (event.key === "/") { event.preventDefault(); showTab("examples"); $("#search").focus(); }
    if (!$("#view-examples").classList.contains("is-active")) return;
    if (event.key === "ArrowRight") step(1);
    if (event.key === "ArrowLeft") step(-1);
  });
}

async function init() {
  [state.examples, state.numbers] = await Promise.all([loadJson("data/examples.json"), loadJson("data/numbers.json")]);
  document.body.classList.add("show-copied");
  applyScale();
  const fields = [...new Set(state.examples.map((row) => row.field).filter(Boolean))].sort((a, b) => a.localeCompare(b, "uk"));
  $("#field-filter").insertAdjacentHTML("beforeend", fields.map((field) => `<option>${escapeHtml(field)}</option>`).join(""));
  renderKpis();
  bindEvents();
  renderList();
  const [tab, id] = location.hash.slice(1).split("/");
  const tabs = $$(".tab:not([hidden])").map((element) => element.dataset.tab);
  showTab(tabs.includes(tab) ? tab : "overview", false);
  await selectExample(id || state.visible[0]?.id);
  if (tab === "examples") showTab("examples");
}

init();
