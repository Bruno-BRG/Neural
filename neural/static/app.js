import { bytes, h, histogram, int, lineChart, mapsView, ms, num, onTheme, paint, s, toggleTheme } from "./charts.js";
import { createWeb } from "./web.js";

const $ = (id) => document.getElementById(id);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const st = {
  status: null, graphs: new Map(), frames: new Map(), metrics: new Map(),
  mode: "train", live: true, view: "web", frame: null, node: null, detail: null, picked: false,
};

// ================= comunicação =================
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  return data;
}
async function control(body) {
  try { st.status = await post("api/control", body); renderStatus(); }
  catch (e) { banner(`O comando falhou: ${e.message}`); }
}
function banner(text) { $("banner").textContent = text ?? ""; $("banner").hidden = !text; }

const events = new EventSource("api/events");
const on = (name, fn) => events.addEventListener(name, (e) => fn(JSON.parse(e.data)));
events.onopen = () => {
  // Uma nova conexão reenvia todo o estado.
  st.graphs.clear(); st.frames.clear(); st.metrics.clear(); st.disconnected = false;
  if (st.frame) setMode(st.mode); // os quadros antigos podem ser de outro programa
};
events.onerror = () => { st.disconnected = true; renderStatus(); };
on("status", (v) => {
  st.status = v; st.disconnected = false;
  for (const seq of st.frames.keys()) { if (seq < v.oldest) st.frames.delete(seq); else break; }
  renderStatus(); later("timeline", renderTimeline);
});
on("graph", (g) => { g.byId = new Map(g.nodes.map((n) => [n.id, n])); st.graphs.set(g.id, g); });
on("metrics", (list) => {
  for (const [step, name, value] of list) {
    if (!st.metrics.has(name)) st.metrics.set(name, []);
    const a = st.metrics.get(name);
    a.push([step, value]);
    if (a.length > 20000) a.splice(0, 5000);
  }
  later("metrics", renderMetrics);
});
on("frame", (f) => {
  st.frames.set(f.seq, f);
  // Script só de inferência: abre direto na aba certa.
  if (!st.picked && !st.frame && f.mode !== st.mode) setMode(f.mode);
  if (st.live && f.mode === st.mode) {
    const s = st.status;
    show(f, st.mode === "infer" || s && (s.paused || s.delay >= 1));
  }
  later("timeline", renderTimeline);
});

const queue = new Map();
function later(key, fn) {
  if (!queue.size) requestAnimationFrame(() => { const q = [...queue.values()]; queue.clear(); q.forEach((f) => f()); });
  queue.set(key, fn);
}

const web = createWeb({
  onFocus: (id) => { st.node = id; if (st.frame) { renderGraph(); renderCompare(); } },
  onOpen: (id) => { st.node = id; setView("layers"); },
});
// Troca de tela com transição suave, onde o navegador aceita.
function smooth(fn) { if (document.startViewTransition && !reduced.matches) document.startViewTransition(fn).ready.catch(() => {}); else fn(); } // a troca acontece mesmo sem a transição

// ================= quadro atual =================
const frames = () => [...st.frames.values()].filter((f) => f.mode === st.mode);

function show(frame, animate = false) {
  const before = st.frame;
  st.frame = frame;
  const g = st.graphs.get(frame.graph);
  if (!g.byId.has(st.node)) st.node = (g.nodes.find((n) => n.size) ?? g.nodes[0]).id;
  if (before?.graph !== frame.graph) buildGraph(g);
  later("frame", renderFrame);
  if (animate && !st.stage) waveStart = performance.now();
  startWave();
}
function renderFrame() {
  if (!st.frame) return; // o modo pode ter mudado antes do desenho
  renderPipeline(); renderFacts(); renderGraph(); renderCompare(); renderPrediction(); loadDetail(); renderTimeline();
}
function setMode(mode) {
  st.mode = mode; st.live = true; st.stage = null; stopWave(); renderNote();
  for (const b of document.querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed", b.dataset.mode === mode);
  const last = frames().at(-1);
  st.frame = null; st.detail = null;
  $("metrics").hidden = mode !== "train";
  fillCompare(); renderStatus();
  if (last) show(last); else renderEmpty();
}
function renderEmpty() {
  web.clear(st.mode === "train" ? "Aguardando o primeiro passo de treino." : "Nenhuma inferência ainda.");
  $("graph").replaceChildren(); $("graph").removeAttribute("style"); $("graph-info").textContent = "";
  $("pipeline").replaceChildren(); $("compare-rows").replaceChildren(); $("prediction").hidden = true;
  detailKey = "";
  const text = st.mode === "train" ? "Aguardando o primeiro passo de treino."
    : st.status?.playground ? "Nenhuma inferência ainda. Use a área “Testar o modelo”."
    : "Nenhuma inferência ainda. Execute o modelo com model.eval().";
  $("detail").replaceChildren(h("p", { className: "muted", textContent: text }));
  renderFacts(); renderTimeline();
}

// ================= cabeçalho =================
function renderStatus() {
  const v = st.status;
  if (!v) return;
  $("title").textContent = v.title;
  document.title = `${v.title} · Neural`;
  const active = ["waiting", "running"].includes(v.state) && !st.disconnected;
  $("state").textContent = st.disconnected ? (v.site ? "Sem conexão com o site" : "Sem conexão com o programa")
    : v.paused && active ? "Em pausa"
    : { waiting: "Aguardando o modelo", running: "Em execução", finished: "Execução concluída", error: "Execução com erro", lost: "O treino parou de enviar dados", stopped: "Treino encerrado" }[v.state];
  $("state").className = `state ${st.disconnected || ["error", "lost"].includes(v.state) ? "bad" : active && !v.paused && v.state === "running" ? "run" : ""}`;
  $("pause").lastElementChild.textContent = v.paused ? "Continuar" : "Pausar";
  $("pause").classList.toggle("paused", v.paused);
  $("pause").setAttribute("aria-label", v.paused ? "Continuar" : "Pausar");
  for (const id of ["pause", "step", "speed"]) $(id).disabled = !active || v.readonly;
  const opt = [...$("speed").options].find((o) => +o.value === v.delay);
  if (opt) $("speed").value = opt.value;
  $("back").hidden = !v.site;
  if (v.readonly) { $("back").href = "/"; $("back").textContent = "Neural"; }
  banner(st.disconnected && v.site ? "A conexão com o site caiu. A página tenta de novo sozinha." : st.disconnected ? "O programa Python parou ou a conexão caiu. Os dados na tela são os últimos recebidos." : v.error);
  $("playground").hidden = st.mode !== "infer" || !v.playground || v.online === false || v.readonly;
  renderNote();
  if (v.playground) setupPlayground(v.playground);
  renderFacts();
}
function renderFacts() {
  const f = st.frame, g = f && st.graphs.get(f.graph), v = st.status;
  const items = st.mode === "train"
    ? [["Passo", f ? int(f.step) : "–"], ["Passos/s", v?.rate ? v.rate.toLocaleString("pt-BR", { maximumFractionDigits: v.rate < 10 ? 1 : 0 }) : "–"], ["Taxa de aprendizado", num(f?.lr)]]
    : [["Pesos do passo", f ? int(f.step) : "–"]];
  items.push(["Parâmetros", g ? int(g.total) : "–"]);
  $("facts").replaceChildren(...items.map(([k, x]) => h("div", {}, h("dt", { textContent: k }), h("dd", { textContent: x }))));
}

const STAGES = [
  ["data", "Dados", "O programa prepara o próximo lote de exemplos."],
  ["forward", "Forward", "Os dados passam por todas as camadas, da entrada até a saída."],
  ["loss", "Loss", "A loss mede a diferença entre a saída e a resposta correta."],
  ["backward", "Backward", "O erro volta pela rede e mostra quanto cada peso contribuiu para ele."],
  ["optimizer", "Otimizador", "Cada peso muda um pouco para diminuir o erro."],
];
function renderNote() {
  const text = STAGES.find(([k]) => k === st.stage)?.[2] ?? st.status?.note ?? "";
  $("note").textContent = text; $("note").hidden = !text;
}
function pickStage(key) {
  st.stage = st.stage === key ? null : key;
  waveStart = performance.now();
  if (st.stage && !reduced.matches) setFlow(true);
  for (const el of $("pipeline").children) el.setAttribute("aria-pressed", el.id === `stage-${st.stage}`);
  renderNote();
}
function renderPipeline() {
  if (!st.frame) return;
  const p = st.frame.phases, list = st.mode === "train" ? STAGES : [STAGES[1]];
  const total = list.reduce((a, [k]) => a + (p[k] ?? 0), 0);
  if ($("pipeline").childElementCount !== list.length) {
    $("pipeline").replaceChildren(...list.map(([k, name, text]) => h("button", { type: "button", className: `stage${k === "backward" ? " back" : ""}`, id: `stage-${k}`, title: `${text} Clique para repetir esta etapa.`, "aria-pressed": false, onclick: () => pickStage(k) },
      h("span", { className: "stage-head" }, h("b", { textContent: name }), h("span", { className: "ms" })), h("span", { className: "track" }, h("i")))));
  }
  list.forEach(([k], i) => {
    const el = $("pipeline").children[i];
    el.querySelector(".ms").textContent = ms(p[k]);
    el.querySelector("i").style.width = `${total ? ((p[k] ?? 0) / total) * 100 : 0}%`;
  });
}

// ================= grafo =================
const CARD = { w: 232, h: 60, gapX: 16, gapY: 26 };
let cards = new Map(), edges = [];
function buildGraph(g) {
  clearWave();
  const depth = new Map(), rows = [];
  for (const n of g.nodes) { // a ordem de execução já é topológica
    const d = n.inputs.length ? Math.max(...n.inputs.map((i) => depth.get(i))) + 1 : 0;
    depth.set(n.id, d); (rows[d] ??= []).push(n);
  }
  const widest = Math.max(...rows.map((r) => r.length));
  const width = widest * (CARD.w + CARD.gapX) - CARD.gapX, pos = new Map();
  rows.forEach((row, d) => {
    const w = row.length * (CARD.w + CARD.gapX) - CARD.gapX;
    row.forEach((n, i) => pos.set(n.id, { x: (width - w) / 2 + i * (CARD.w + CARD.gapX), y: d * (CARD.h + CARD.gapY) }));
  });
  // Conexões que pulam camadas passam por faixas ao lado dos cartões.
  const lanes = [];
  edges = g.nodes.flatMap((n) => n.inputs.map((from) => {
    const a = pos.get(from), b = pos.get(n.id), d0 = depth.get(from), d1 = depth.get(n.id);
    let d;
    if (d1 - d0 === 1) {
      const x0 = a.x + CARD.w / 2, x1 = b.x + CARD.w / 2, y0 = a.y + CARD.h, m = y0 + CARD.gapY / 2;
      d = `M${x0} ${y0}C${x0} ${m} ${x1} ${m} ${x1} ${b.y}`;
    } else {
      let lane = lanes.findIndex((end) => end <= d0);
      if (lane < 0) lane = lanes.length;
      lanes[lane] = d1;
      const x = width + 12 + lane * 9, y0 = a.y + CARD.h / 2, y1 = b.y + CARD.h / 2;
      d = `M${a.x + CARD.w} ${y0}H${x - 8}Q${x} ${y0} ${x} ${y0 + 8}V${y1 - 8}Q${x} ${y1} ${x - 8} ${y1}H${b.x + CARD.w}`;
    }
    return { from, to: n.id, el: s("path", { d }) };
  }));
  const W = width + (lanes.length ? 14 + lanes.length * 9 : 0), H = rows.length * (CARD.h + CARD.gapY) - CARD.gapY;
  cards = new Map();
  const box = $("graph");
  box.style.cssText = `width:${W}px;height:${H}px`;
  box.replaceChildren(s("svg", { width: W, height: H }, ...edges.map((e) => e.el)), ...g.nodes.map((n) => {
    const { x, y } = pos.get(n.id), thumb = h("canvas", { className: "map" });
    const flag = h("span", { className: "flag", textContent: "!", hidden: true }), shape = h("span");
    const special = n.kind === "input" || n.kind === "output", act = /activation=(\w+)/.exec(n.info ?? "")?.[1]; // Keras: ativação dentro da camada
    const el = h("button", { type: "button", className: `node ${n.kind}`, onclick: () => select(n.id) },
      h("span", { className: "text" }, h("span", { className: "type", textContent: n.type }),
        special || (n.id === n.type && !act) ? null : h("span", { textContent: [n.id, act].filter(Boolean).join(" + "), title: n.id }), shape), flag, thumb);
    el.style.cssText = `left:${x}px;top:${y}px;width:${CARD.w}px;height:${CARD.h}px`;
    cards.set(n.id, { el, thumb, flag, shape });
    return el;
  }));
  $("graph-info").textContent = `${g.nodes.length - 2} operações`;
}
const shapeText = (a) => (a.length ? a.join("×") : "escalar");
function renderGraph() {
  if (!st.frame) return;
  for (const [id, c] of cards) {
    const d = st.frame.nodes[id];
    if (!d) continue;
    c.shape.textContent = shapeText(d.shape);
    if (d.thumb) paint(c.thumb, d.thumb);
    const bad = d.alerts.some((a) => a[0] === "critical");
    c.flag.hidden = !d.alerts.length;
    c.flag.classList.toggle("critical", bad);
    c.flag.title = d.alerts.map((a) => a[1]).join("\n");
    c.flag.setAttribute("aria-label", c.flag.title);
    c.el.setAttribute("aria-pressed", id === st.node);
  }
}
function select(id) {
  st.node = id;
  if (st.view === "web") web.reveal(id);
  renderGraph(); renderCompare(); loadDetail();
}

// ================= animação do fluxo =================
// O fluxo se repete em ciclos. Escolher uma etapa repete só ela.
const PLAN = {
  train: { ms: 6000, at: { data: [0, .07], forward: [.07, .45], loss: [.45, .54], backward: [.54, .9], optimizer: [.9, 1] } },
  infer: { ms: 2600, at: { forward: [0, 1] } },
};
let waveTimer = 0, waveStart = 0, wavePaint = 0, waveShown = "";
function clearWave() {
  waveShown = "";
  for (const e of document.querySelectorAll(".fwd, .bwd, .stage.on")) e.classList.remove("fwd", "bwd", "on");
}
function stopWave() { cancelAnimationFrame(waveTimer); waveTimer = 0; clearWave(); web.flow(null); }
function startWave() { if (st.flow && !waveTimer && st.frame) waveTimer = requestAnimationFrame(tick); }
function setFlow(on) {
  st.flow = on;
  $("flow").setAttribute("aria-pressed", on);
  if (on) startWave(); else stopWave();
}
function tick(now) {
  waveTimer = requestAnimationFrame(tick);
  if (now - wavePaint < (web.fast() ? 12 : 30) || !st.frame) return; // sem placa de vídeo, 30 quadros por segundo poupam o processador
  wavePaint = now;
  const plan = PLAN[st.mode], [from, to] = plan.at[st.stage] ?? [0, 1];
  const length = Math.max(1100, plan.ms * (to - from)), t = from + ((Math.max(0, now - waveStart) % length) / length) * (to - from);
  const [stage, [a, b]] = Object.entries(plan.at).find(([, r]) => t < r[1]) ?? Object.entries(plan.at).at(-1);
  const v = (t - a) / (b - a), forward = stage === "forward", ids = [...cards.keys()];
  const list = forward ? ids : stage === "backward" ? ids.filter((i) => st.frame.nodes[i]?.grad || st.frame.nodes[i]?.pgrad != null).reverse() : [];
  const node = web.flow(stage, v, list) ?? list[Math.min(list.length - 1, Math.floor(v * list.length))] ?? null;
  if (stage + node === waveShown) return;
  clearWave();
  waveShown = stage + node;
  const cls = forward ? "fwd" : "bwd";
  if (node) cards.get(node)?.el.classList.add(cls);
  for (const e of edges) if (node && (forward ? e.to : e.from) === node) e.el.classList.add(cls);
  $(`stage-${stage}`)?.classList.add("on");
}

// ================= detalhes =================
let loading = false, detailKey = "", parts = null;
async function loadDetail() {
  if (loading || !st.frame) return;
  loading = true;
  const { seq } = st.frame, node = st.view === "web" ? "@web" : st.node;
  try {
    if (st.detail?.seq !== seq || st.detail.node !== node) {
      const r = await fetch(`api/detail?seq=${seq}&node=${encodeURIComponent(node)}`);
      const data = await r.json();
      st.detail = { seq, node, data: r.ok ? data : null, error: r.ok ? null : data.error };
    }
  } catch { st.detail = { seq, node, data: null, error: "Sem conexão com o programa." }; }
  loading = false;
  if (!st.frame) return;
  // Durante o carregamento o usuário pode ter mudado de camada ou de quadro.
  if (st.view === "web" && node === "@web") {
    if (st.detail.error) web.clear(st.detail.error); else web.update(st.detail.data, st.graphs.get(st.frame.graph).id, st.frame.prediction);
    if (st.frame.seq !== seq) loadDetail();
    return;
  }
  if (st.frame.seq !== seq || st.view === "web" || st.node !== node) {
    if (st.view === "layers" && st.node === node && st.frames.has(seq) && st.frames.get(seq).graph === st.frame.graph && st.detail.data) renderDetail(st.frames.get(seq));
    return loadDetail();
  }
  renderDetail(st.frame);
}
const HELP = [["Ativação", "O que a camada produziu para o primeiro exemplo do lote."], ["Gradiente da loss", "Como a loss muda se esta saída mudar."],
  ["Pesos de atenção", "Quanto cada posição usa das outras posições."]];
const section = (title, ...content) => {
  const help = HELP.find(([k]) => title.startsWith(k))?.[1];
  return h("div", { className: "section" }, h("h3", { textContent: title }), help ? h("p", { className: "muted", textContent: help }) : null, ...content);
};
function valueSection(title) {
  const maps = mapsView(), hist = histogram();
  return { el: section(title, h("div", { className: "cols" }, maps.el, hist.el)),
    update(d) { this.el.hidden = !d; if (d) { maps.update(d.maps); hist.update(d.hist); } } };
}
function buildDetail(n, data) {
  const alerts = h("ul", { className: "alerts" }), stats = h("dl", { className: "stats" });
  const p = { alerts, stats, act: valueSection(n.kind === "input" ? "Entrada (primeira amostra)" : "Ativação"),
    grad: valueSection("Gradiente da loss nesta saída"), att: null, params: [], trends: null };
  const els = [h("div", { className: "detail-title" }, h("h2", { textContent: n.type }), h("span", { className: "muted", textContent: n.kind === "module" || n.kind === "op" ? n.id : "" })),
    n.info ? h("p", { className: "muted", textContent: n.info }) : null, alerts, stats, p.act.el];
  if (data.attention) { p.att = mapsView(); els.push(section("Pesos de atenção", p.att.el)); }
  els.push(p.grad.el);
  for (const [name, d] of Object.entries(data.params ?? {})) {
    const short = name.includes("/") ? name.split("/").slice(-2).join("/") : name.split(".").at(-1), w = valueSection(`${short}, ${shapeText(d.shape)}`), g = valueSection(`Gradiente de ${short}`);
    p.params.push([name, w, g]); els.push(w.el, g.el);
  }
  if (st.mode === "train" && n.trainable) {
    p.trends = [["pgrad", lineChart("Norma do gradiente")], ["update", lineChart("Mudança relativa dos pesos")]];
    els.push(section("Evolução nos quadros da linha do tempo", h("div", { className: "trends" }, ...p.trends.map((t) => t[1].el))));
  }
  $("detail").replaceChildren(...els.filter(Boolean));
  return p;
}
function renderDetail(frame) {
  const { data, error, node } = st.detail, n = st.graphs.get(frame.graph).byId.get(node), d = frame.nodes[node];
  if (!data) { detailKey = ""; $("detail").replaceChildren(h("p", { className: "muted", textContent: error })); return; }
  const key = [frame.graph, node, st.mode, !!data.attention].join("|");
  if (key !== detailKey) { parts = buildDetail(n, data); detailKey = key; }
  parts.alerts.replaceChildren(...d.alerts.map(([level, text]) => h("li", {}, h("span", { className: `flag ${level}`, textContent: "!" }), text)));
  const a = d.act;
  const rows = [["Formato", shapeText(d.shape)], ["Média", num(a.mean)], ["Desvio padrão", num(a.std)], ["Mínimo", num(a.min)], ["Máximo", num(a.max)],
    ["Zeros", a.zeros == null ? "–" : `${num(a.zeros * 100)}%`], ["Memória da saída", bytes(d.bytes)]];
  if (d.ms != null) rows.push(["Tempo", ms(d.ms)]);
  if (n.size) rows.push(["Parâmetros", int(n.size)]);
  if (d.pgrad != null) rows.push(["Norma do gradiente", num(d.pgrad)]);
  if (d.update != null) rows.push(["Mudança dos pesos", num(d.update)]);
  parts.stats.replaceChildren(...rows.map(([k, v]) => h("div", {}, h("dt", { textContent: k }), h("dd", { textContent: v }))));
  parts.act.update(data.act); parts.grad.update(data.grad); parts.att?.update(data.attention);
  for (const [name, w, g] of parts.params) { w.update(data.params?.[name]); g.update(data.pgrad?.[name]); }
  for (const [k, chart] of parts.trends ?? []) chart.update(frames().map((f) => [f.step, f.nodes[node]?.[k]]).filter((p) => p[1] != null));
}

// ================= comparação =================
const MEASURES = {
  pgrad: { name: "Norma do gradiente", get: (d) => d.pgrad, fmt: num, log: true, train: true },
  update: { name: "Mudança dos pesos", get: (d) => d.update, fmt: num, log: true, train: true },
  time: { name: "Tempo de forward", get: (d) => d.ms, fmt: ms },
  bytes: { name: "Memória da saída", get: (d) => d.bytes, fmt: bytes },
  rms: { name: "RMS da ativação", get: (d) => d.act.rms, fmt: num },
  zeros: { name: "Zeros na ativação", get: (d) => d.act.zeros, fmt: (v) => `${num(v * 100)}%`, max: 1 },
};
function fillCompare() {
  const keep = $("compare").value, list = Object.entries(MEASURES).filter(([, m]) => st.mode === "train" || !m.train);
  $("compare").replaceChildren(...list.map(([k, m]) => h("option", { value: k, textContent: m.name })));
  if (list.some(([k]) => k === keep)) $("compare").value = keep;
}
let cmpKey = "";
function renderCompare() {
  if (!st.frame) return;
  const m = MEASURES[$("compare").value], g = st.graphs.get(st.frame.graph);
  const rows = g.nodes.map((n) => [n, m.get(st.frame.nodes[n.id])]).filter(([, v]) => v != null && (!m.log || v > 0));
  const box = $("compare-rows"), key = [g.id, $("compare").value, ...rows.map((r) => r[0].id)].join("|");
  if (key !== cmpKey || !box.childElementCount) {
    cmpKey = key;
    box.replaceChildren(...rows.map(([n]) => h("button", { type: "button", className: "cmp", onclick: () => select(n.id), title: `${n.type} ${n.id}` },
      h("span", { textContent: n.kind === "input" || n.kind === "output" || n.id === n.type ? n.type : `${n.id} ${n.type}` }), h("span", { className: `rail${m.log ? " log" : ""}` }, h("i")), h("span"))),
      m.log && rows.length ? h("div", { className: "cmp-scale muted" }, h("span"), h("span", { textContent: "log" }), h("span")) : "",
      rows.length ? "" : h("p", { className: "muted", textContent: "Sem dados para esta medida neste quadro." }));
  }
  if (!rows.length) return;
  const values = rows.map((r) => r[1]), max = m.max ?? (Math.max(...values) || 1);
  const lo = Math.floor(Math.log10(Math.min(...values))), hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max(...values))));
  rows.forEach(([n, v], i) => {
    const el = box.children[i], bar = el.querySelector("i");
    el.setAttribute("aria-pressed", n.id === st.node);
    if (m.log) bar.style.left = `${((Math.log10(v) - lo) / (hi - lo)) * 100}%`; else bar.style.width = `${(v / max) * 100}%`;
    el.lastChild.textContent = m.fmt(v);
  });
  if (m.log) { const sc = box.querySelector(".cmp-scale"); sc.firstChild.textContent = num(10 ** lo); sc.lastChild.textContent = num(10 ** hi); }
}

// ================= métricas e previsão =================
const charts = new Map();
function renderMetrics() {
  for (const [name, points] of st.metrics) {
    if (!charts.has(name)) {
      if (!charts.size) $("metric-charts").replaceChildren();
      charts.set(name, lineChart(name));
      $("metric-charts").append(charts.get(name).el);
    }
    charts.get(name).update(points);
  }
}
function renderPrediction() {
  const p = st.frame.prediction, info = st.frame.info;
  $("prediction").hidden = !p || st.mode !== "infer";
  if ($("prediction").hidden) return;
  $("pred-note").textContent = info?.label != null ? `Amostra ${info.index}, classe correta: ${info.label}`
    : st.frame.origin === "model" ? "Primeira amostra do lote" : "Probabilidades da saída";
  const top = p[0][0];
  $("pred-top").textContent = top; $("pred-top").className = String(top).length > 4 ? "long" : "";
  $("pred-sure").textContent = `com ${num(+(p[0][1] * 100).toFixed(1))}% de confiança`;
  $("pred-bars").style.setProperty("--label", `${Math.min(14, Math.max(...p.map(([name]) => name.length)) + 1)}ch`);
  $("pred-bars").replaceChildren(...[...p].sort((a, b) => a[0].localeCompare(b[0], "pt-BR", { numeric: true })).map(([name, v]) => {
    const bar = h("i"); bar.style.width = `${v * 100}%`;
    const el = h("div", { className: "cmp" }, h("span", { textContent: name }), h("span", { className: "rail" }, bar), h("span", { textContent: `${num(+(v * 100).toFixed(1))}%` }));
    if (name === top) el.style.fontWeight = 650;
    return el;
  }));
}

// ================= área de teste =================
let play = null, drawing = false, sending = false, again = false, last = null;
function setupPlayground(cfg) {
  if (play) return;
  play = cfg;
  $("draw-area").hidden = $("clear").hidden = !cfg.image;
  $("sample").hidden = !cfg.samples;
  if (!cfg.image) return;
  const [, H, W] = cfg.image, c = $("draw");
  c.width = W; c.height = H; play.px = new Float32Array(W * H);
  drawPixels();
  const at = (e) => { const r = c.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H]; };
  const radius = Math.max(W, H) * .045;
  const stroke = (x, y) => {
    const [x0, y0] = last ?? [x, y], n = Math.ceil(Math.hypot(x - x0, y - y0) * 2) + 1;
    for (let i = 1; i <= n; i++) {
      const cx = x0 + ((x - x0) * i) / n, cy = y0 + ((y - y0) * i) / n, R = Math.ceil(radius + 1);
      for (let py = Math.floor(cy) - R; py <= cy + R; py++) for (let px = Math.floor(cx) - R; px <= cx + R; px++) {
        if (px < 0 || py < 0 || px >= W || py >= H) continue;
        const v = Math.min(1, Math.max(0, radius + .8 - Math.hypot(px + .5 - cx, py + .5 - cy)));
        play.px[py * W + px] = Math.max(play.px[py * W + px], v);
      }
    }
    last = [x, y]; $("draw").parentElement.classList.add("used"); drawPixels(); infer({ pixels: [...play.px] });
  };
  c.addEventListener("pointerdown", (e) => { c.setPointerCapture(e.pointerId); drawing = true; last = null; stroke(...at(e)); });
  c.addEventListener("pointermove", (e) => { if (drawing) stroke(...at(e)); });
  for (const n of ["pointerup", "pointercancel"]) c.addEventListener(n, () => { drawing = false; });
}
function drawPixels() {
  const c = $("draw"), ctx = c.getContext("2d"), img = ctx.createImageData(c.width, c.height);
  play.px.forEach((v, i) => img.data.set([v * 255, v * 255, v * 255, 255], i * 4));
  ctx.putImageData(img, 0, 0);
}
async function infer(body, animate = false) {
  if (sending) { again = body; return; } // guarda só o pedido mais novo
  sending = true;
  try {
    const { seq } = await post("api/infer", body);
    $("play-error").hidden = true;
    st.live = false; // mantém o resultado na tela mesmo se chegar outra inferência
    for (let i = 0; i < 40 && !st.frames.has(seq); i++) await new Promise((r) => setTimeout(r, 25));
    if (st.frames.has(seq) && st.mode === "infer") show(st.frames.get(seq), animate);
  } catch (e) { $("play-error").textContent = e.message; $("play-error").hidden = false; }
  sending = false;
  if (again) { const next = again; again = false; infer(next); }
}
$("clear").onclick = () => { play.px.fill(0); $("draw").parentElement.classList.remove("used"); drawPixels(); };
$("sample").onclick = () => infer({}, true);

// ================= linha do tempo =================
function renderTimeline() {
  const list = frames(), i = st.frame ? list.findIndex((f) => f.seq === st.frame.seq) : -1;
  $("scrub").max = Math.max(0, list.length - 1);
  if (i >= 0) $("scrub").value = i;
  $("scrub").disabled = list.length < 2;
  $("prev").disabled = i <= 0;
  $("next").disabled = i < 0 || i >= list.length - 1;
  $("flow").disabled = reduced.matches;
  $("live").setAttribute("aria-pressed", st.live);
  const text = !st.frame ? "Sem quadros" : st.mode === "train" ? `Passo ${int(st.frame.step)}` : `Inferência ${i + 1} de ${list.length}`;
  $("frame-label").textContent = text;
  $("scrub").setAttribute("aria-valuetext", text);
}
function goto(i) {
  const f = frames()[i];
  if (f) { st.live = false; show(f); }
}
const move = (d) => goto(frames().findIndex((f) => f.seq === st.frame.seq) + d);
$("scrub").oninput = (e) => goto(+e.target.value);
$("prev").onclick = () => move(-1);
$("next").onclick = () => move(1);
$("flow").onclick = () => { if (st.flow && st.stage) pickStage(st.stage); setFlow(!st.flow); };
$("live").onclick = () => { st.live = true; const f = frames().at(-1); if (f) show(f); else renderTimeline(); };

// ================= controles =================
for (const b of document.querySelectorAll("[data-mode]")) b.onclick = () => { st.picked = true; smooth(() => setMode(b.dataset.mode)); };
$("pause").onclick = () => control({ paused: !st.status.paused });
$("step").onclick = () => { if (st.mode === "train") st.live = true; control({ step: true }); };
$("speed").onchange = (e) => control({ delay: +e.target.value });
$("compare").onchange = renderCompare;
$("theme").onclick = () => smooth(toggleTheme);
onTheme(() => {
  if (st.view === "web" && st.detail?.data && st.frame) web.update(st.detail.data, st.frame.graph, st.frame.prediction); else web.draw();
  if (!st.frame) return;
  renderGraph();
  if (st.view === "layers" && st.detail?.data) renderDetail(st.frame);
});
addEventListener("keydown", (e) => {
  if (e.key === "Escape" && ["web-unit", "web-column"].includes(e.target.id)) { e.target.blur(); web.release(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, select, textarea")) return;
  if (e.key === " " && !e.target.closest("button") && !$("pause").disabled) { e.preventDefault(); $("pause").click(); }
  else if (e.key === "ArrowLeft" && st.frame) move(-1);
  else if (e.key === "ArrowRight" && st.frame) move(1);
  else if (e.key === "Escape") web.release();
});
addEventListener("resize", () => { later("metrics", renderMetrics); });

function setView(view) {
  smooth(() => {
    st.view = view;
    for (const o of document.querySelectorAll("[data-view]")) o.setAttribute("aria-pressed", o.dataset.view === view);
    $("detail").hidden = view === "web";
    $("web").hidden = view !== "web";
    web.show(view === "web");
    loadDetail();
  });
}
for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => setView(b.dataset.view);

setFlow(!reduced.matches);
fillCompare(); renderEmpty();
