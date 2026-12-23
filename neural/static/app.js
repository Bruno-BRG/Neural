import { bytes, h, histogram, int, lineChart, mapsView, ms, num, onTheme, paint, s } from "./charts.js";
import { createWeb } from "./web.js";

const $ = (id) => document.getElementById(id);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const st = {
  status: null, graphs: new Map(), frames: new Map(), metrics: new Map(),
  mode: "train", live: true, view: "layers", frame: null, node: null, detail: null, picked: false,
};

// ================= comunicação =================
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  return data;
}
async function control(body) {
  try { st.status = await post("/api/control", body); renderStatus(); }
  catch (e) { banner(`O comando falhou: ${e.message}`); }
}
function banner(text) { $("banner").textContent = text ?? ""; $("banner").hidden = !text; }

const events = new EventSource("/api/events");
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
    show(f, st.mode === "train" && s && (s.paused || s.delay >= 1));
  }
  later("timeline", renderTimeline);
});

const queue = new Map();
function later(key, fn) {
  if (!queue.size) requestAnimationFrame(() => { const q = [...queue.values()]; queue.clear(); q.forEach((f) => f()); });
  queue.set(key, fn);
}

const web = createWeb();

// ================= quadro atual =================
const frames = () => [...st.frames.values()].filter((f) => f.mode === st.mode);

function show(frame, animate = false) {
  const before = st.frame;
  st.frame = frame;
  const g = st.graphs.get(frame.graph);
  if (!g.byId.has(st.node)) st.node = (g.nodes.find((n) => n.size) ?? g.nodes[0]).id;
  if (before?.graph !== frame.graph) buildGraph(g);
  later("frame", renderFrame);
  if (animate) wave(); else if (before?.graph !== frame.graph) stopWave();
}
function renderFrame() {
  renderPipeline(); renderFacts(); renderGraph(); renderCompare(); renderPrediction(); loadDetail(); renderTimeline();
}
function setMode(mode) {
  st.mode = mode; st.live = true; stopWave();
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
  $("state").textContent = st.disconnected ? "Sem conexão com o programa"
    : v.paused && active ? "Em pausa"
    : { waiting: "Aguardando o modelo", running: "Em execução", finished: "Execução concluída", error: "Execução com erro" }[v.state];
  $("pause").textContent = v.paused ? "Continuar" : "Pausar";
  for (const id of ["pause", "step", "speed"]) $(id).disabled = !active;
  const opt = [...$("speed").options].find((o) => +o.value === v.delay);
  if (opt) $("speed").value = opt.value;
  banner(st.disconnected ? "O programa Python parou ou a conexão caiu. Os dados na tela são os últimos recebidos." : v.error);
  $("playground").hidden = st.mode !== "infer" || !v.playground;
  $("note").textContent = v.note ?? ""; $("note").hidden = !v.note;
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

const STAGES = [["data", "Dados"], ["forward", "Forward"], ["loss", "Loss"], ["backward", "Backward"], ["optimizer", "Otimizador"]];
function renderPipeline() {
  const p = st.frame.phases, list = st.mode === "train" ? STAGES : [STAGES[1]];
  const total = list.reduce((a, [k]) => a + (p[k] ?? 0), 0);
  if ($("pipeline").childElementCount !== list.length) {
    $("pipeline").replaceChildren(...list.map(([k, name]) => h("div", { className: "stage", id: `stage-${k}` },
      h("div", { className: "stage-head" }, h("b", { textContent: name }), h("span", { className: "ms" })), h("div", { className: "track" }, h("i")))));
  }
  list.forEach(([k], i) => {
    const el = $("pipeline").children[i];
    el.querySelector(".ms").textContent = ms(p[k]);
    el.querySelector("i").style.width = `${total ? ((p[k] ?? 0) / total) * 100 : 0}%`;
  });
}

// ================= grafo =================
const CARD = { w: 236, h: 58, gapX: 16, gapY: 26 };
let cards = new Map(), edges = [];
function buildGraph(g) {
  stopWave();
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
    const special = n.kind === "input" || n.kind === "output";
    const el = h("button", { type: "button", className: `node ${n.kind}`, onclick: () => select(n.id) },
      h("span", { className: "text" }, h("span", { className: "type", textContent: n.type }),
        special || n.id === n.type ? null : h("span", { textContent: n.id, title: n.id }), shape), flag, thumb);
    el.style.cssText = `left:${x}px;top:${y}px;width:${CARD.w}px;height:${CARD.h}px`;
    cards.set(n.id, { el, thumb, flag, shape });
    return el;
  }));
  $("graph-info").textContent = `${g.nodes.length - 2} operações`;
}
const shapeText = (a) => (a.length ? a.join("×") : "escalar");
function renderGraph() {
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
  renderGraph(); renderCompare(); loadDetail();
}

// ================= animação do fluxo =================
let waveTimer = 0;
function stopWave() {
  web.pulse(null);
  cancelAnimationFrame(waveTimer);
  for (const e of document.querySelectorAll(".fwd, .bwd, .stage.on")) e.classList.remove("fwd", "bwd", "on", "back");
}
function wave() {
  stopWave();
  if (reduced.matches || !st.frame) return;
  requestAnimationFrame(() => { // espera o desenho do quadro
    const ids = [...cards.keys()], train = st.frame.mode === "train";
    const back = train ? ids.filter((i) => st.frame.nodes[i]?.grad || st.frame.nodes[i]?.pgrad != null).reverse() : [];
    const limit = st.status?.delay && !st.status.paused ? st.status.delay * 850 : 2400;
    const total = Math.min(limit, train ? 2400 : 1200), start = performance.now();
    const f1 = train ? .45 : 1, plan = train ? [[.45, "forward"], [.53, "loss"], [.92, "backward"], [1, "optimizer"]] : [[1, "forward"]];
    let shown = "";
    const tick = (now) => {
      const t = (now - start) / total;
      if (t >= 1) return stopWave();
      const stage = plan.find((p) => t < p[0])[1];
      const forward = stage === "forward", node = forward ? ids[Math.floor((t / f1) * ids.length)]
        : stage === "backward" ? back[Math.floor(((t - .53) / .39) * back.length)] : null;
      if (stage + node !== shown) {
        shown = stage + node;
        web.pulse(node, !forward);
        const cls = forward ? "fwd" : "bwd";
        for (const [id, c] of cards) { c.el.classList.toggle("fwd", forward && id === node); c.el.classList.toggle("bwd", !forward && id === node); }
        for (const e of edges) {
          e.el.classList.remove("fwd", "bwd");
          if (node && (forward ? e.to : e.from) === node) e.el.classList.add(cls);
        }
        for (const [k] of STAGES) { const el = $(`stage-${k}`); el?.classList.toggle("on", k === stage); el?.classList.toggle("back", k === stage && stage === "backward"); }
      }
      waveTimer = requestAnimationFrame(tick);
    };
    waveTimer = requestAnimationFrame(tick);
  });
}

// ================= detalhes =================
let loading = false, detailKey = "", parts = null;
async function loadDetail() {
  if (loading || !st.frame) return;
  loading = true;
  const { seq } = st.frame, node = st.view === "web" ? "@web" : st.node;
  try {
    if (st.detail?.seq !== seq || st.detail.node !== node) {
      const r = await fetch(`/api/detail?seq=${seq}&node=${encodeURIComponent(node)}`);
      const data = await r.json();
      st.detail = { seq, node, data: r.ok ? data : null, error: r.ok ? null : data.error };
    }
  } catch { st.detail = { seq, node, data: null, error: "Sem conexão com o programa." }; }
  loading = false;
  if (!st.frame) return;
  // Durante o carregamento o usuário pode ter mudado de camada ou de quadro.
  if (st.view === "web" && node === "@web") {
    if (st.detail.error) web.clear(st.detail.error); else web.update(st.detail.data, st.graphs.get(st.frame.graph).id);
    if (st.frame.seq !== seq) loadDetail();
    return;
  }
  if (st.frame.seq !== seq || st.view === "web" || st.node !== node) {
    if (st.view === "layers" && st.node === node && st.frames.has(seq) && st.frames.get(seq).graph === st.frame.graph && st.detail.data) renderDetail(st.frames.get(seq));
    return loadDetail();
  }
  renderDetail(st.frame);
}
const section = (title, ...content) => h("div", { className: "section" }, h("h3", { textContent: title }), ...content);
function valueSection(title) {
  const maps = mapsView(), hist = histogram();
  return { el: section(title, h("div", { className: "cols" }, maps.el, hist.el)),
    update(d) { this.el.hidden = !d; if (d) { maps.update(d.maps); hist.update(d.hist); } } };
}
function buildDetail(n, data) {
  const alerts = h("ul", { className: "alerts" }), stats = h("dl", { className: "stats" });
  const p = { alerts, stats, act: valueSection(n.kind === "input" ? "Entrada (primeira amostra)" : "Ativação (primeira amostra)"),
    grad: valueSection("Gradiente da loss nesta saída"), att: null, params: [], trends: null };
  const els = [h("div", { className: "detail-title" }, h("h2", { textContent: n.type }), h("span", { className: "muted", textContent: n.kind === "module" || n.kind === "op" ? n.id : "" })),
    n.info ? h("p", { className: "muted", textContent: n.info }) : null, alerts, stats, p.act.el];
  if (data.attention) { p.att = mapsView(); els.push(section("Pesos de atenção (primeira amostra)", p.att.el)); }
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
    : st.frame.origin === "model" ? "Primeira amostra do lote" : "Softmax da saída";
  const top = p[0][0];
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
    last = [x, y]; drawPixels(); infer({ pixels: [...play.px] });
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
    const { seq } = await post("/api/infer", body);
    $("play-error").hidden = true;
    st.live = false; // mantém o resultado na tela mesmo se chegar outra inferência
    for (let i = 0; i < 40 && !st.frames.has(seq); i++) await new Promise((r) => setTimeout(r, 25));
    if (st.frames.has(seq) && st.mode === "infer") show(st.frames.get(seq), animate);
  } catch (e) { $("play-error").textContent = e.message; $("play-error").hidden = false; }
  sending = false;
  if (again) { const next = again; again = false; infer(next); }
}
$("clear").onclick = () => { play.px.fill(0); drawPixels(); };
$("sample").onclick = () => infer({}, true);

// ================= linha do tempo =================
function renderTimeline() {
  const list = frames(), i = st.frame ? list.findIndex((f) => f.seq === st.frame.seq) : -1;
  $("scrub").max = Math.max(0, list.length - 1);
  if (i >= 0) $("scrub").value = i;
  $("scrub").disabled = list.length < 2;
  $("prev").disabled = i <= 0;
  $("next").disabled = i < 0 || i >= list.length - 1;
  $("replay").disabled = !st.frame || reduced.matches;
  $("live").setAttribute("aria-pressed", st.live);
  const text = !st.frame ? "Sem quadros" : st.mode === "train" ? `Passo ${int(st.frame.step)}` : `Inferência ${i + 1} de ${list.length}`;
  $("frame-label").textContent = text;
  $("scrub").setAttribute("aria-valuetext", text);
}
function goto(i) {
  const f = frames()[i];
  if (f) { st.live = false; stopWave(); show(f); }
}
const move = (d) => goto(frames().findIndex((f) => f.seq === st.frame.seq) + d);
$("scrub").oninput = (e) => goto(+e.target.value);
$("prev").onclick = () => move(-1);
$("next").onclick = () => move(1);
$("replay").onclick = wave;
$("live").onclick = () => { st.live = true; const f = frames().at(-1); if (f) show(f); else renderTimeline(); };

// ================= controles =================
for (const b of document.querySelectorAll("[data-mode]")) b.onclick = () => { st.picked = true; setMode(b.dataset.mode); };
$("pause").onclick = () => control({ paused: !st.status.paused });
$("step").onclick = () => { if (st.mode === "train") st.live = true; control({ step: true }); };
$("speed").onchange = (e) => control({ delay: +e.target.value });
$("compare").onchange = renderCompare;
onTheme(() => { web.draw(); if (st.frame && st.view === "layers" && st.detail?.data) { renderGraph(); renderDetail(st.frame); } });
addEventListener("resize", () => { later("metrics", renderMetrics); });

for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => {
  st.view = b.dataset.view;
  for (const o of document.querySelectorAll("[data-view]")) o.setAttribute("aria-pressed", o === b);
  document.querySelector(".graph-panel").hidden = $("detail").hidden = st.view === "web";
  $("web").hidden = st.view !== "web";
  if (st.view === "web") web.draw();
  loadDetail();
};

fillCompare(); renderEmpty();
