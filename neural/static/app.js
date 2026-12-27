import { bytes, h, histogram, int, lineChart, mapsView, ms, num, onTheme, paint, s, toggleTheme } from "./charts.js";
import { createLayout } from "./layout.js";
import { createMap } from "./map.js";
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
  if (!st.frame) renderEmpty();
  if (v.round !== st.round) { st.round = v.round; later("metrics", renderMetrics); }
  renderStatus(); later("timeline", renderTimeline);
});
on("graph", (g) => { g.byId = new Map(g.nodes.map((n) => [n.id, n])); st.graphs.set(g.id, g); });
on("metrics", (list) => {
  for (const [step, name, value, round = 1] of list) { // nome -> treino -> pontos
    if (!st.metrics.has(name)) st.metrics.set(name, new Map());
    const rounds = st.metrics.get(name);
    if (!rounds.has(round)) rounds.set(round, []);
    const a = rounds.get(round);
    a.push([step, value]);
    if (a.length > 20000) a.splice(0, 5000);
  }
  later("metrics", renderMetrics);
});
on("frame", (f) => {
  st.frames.set(f.seq, f);
  // Script só de inferência: abre direto na aba certa. O teste de cada época de um treino não conta.
  if (!st.picked && !st.frame && f.mode !== st.mode && !(f.mode === "infer" && st.status?.step)) setMode(f.mode);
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
const map = createMap($("map"));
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
  const classic = isClassic(frame);
  document.querySelector("[data-view=map]").hidden = !classic;
  document.querySelector("[data-view=map]").parentElement.classList.toggle("three", classic);
  if (!classic && st.view === "map") setView("web");
  if (classic !== isClassic(before)) fillCompare();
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
  // Na inferência, o resultado e os testes ficam no topo, antes do centro de controle.
  document.querySelector("aside").prepend(...(mode === "infer" ? ["prediction", "playground", "neuron", "studio"] : ["studio", "neuron", "playground", "prediction"]).map($));
  fillCompare(); renderStatus();
  if (last) show(last); else renderEmpty();
}
const emptyText = () => (st.mode !== "train" ? "Nenhuma inferência ainda." : st.status?.knobs && !st.status.round && !st.status.readonly ? "Escolha os parâmetros e clique em Iniciar treino." : "Aguardando o primeiro passo de treino.");
function renderEmpty() {
  web.clear(emptyText());
  $("graph").replaceChildren(); $("graph").removeAttribute("style"); $("graph-info").textContent = "";
  $("pipeline").replaceChildren(); $("compare-rows").replaceChildren(); $("prediction").hidden = true;
  detailKey = "";
  const text = st.mode === "train" ? emptyText()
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
    : { waiting: v.knobs ? "Pronto para treinar" : "Aguardando o modelo", running: "Em execução", finished: "Execução concluída", error: "Execução com erro", lost: "O treino parou de enviar dados", stopped: v.knobs && v.online !== false ? "Treino parado" : "Treino encerrado" }[v.state];
  $("state").className = `state ${st.disconnected || ["error", "lost"].includes(v.state) ? "bad" : active && !v.paused && v.state === "running" ? "run" : ""}`;
  $("pause").lastElementChild.textContent = v.paused ? "Continuar" : "Pausar";
  $("pause").classList.toggle("paused", v.paused);
  $("pause").setAttribute("aria-label", v.paused ? "Continuar" : "Pausar");
  for (const id of ["pause", "step", "speed"]) $(id).disabled = !active || v.readonly || (v.knobs && v.state !== "running");
  const opt = [...$("speed").options].find((o) => +o.value === v.delay);
  if (opt) $("speed").value = opt.value;
  $("back").hidden = !v.site;
  if (v.readonly) { $("back").href = "/"; $("back").textContent = "Neural"; }
  banner(st.disconnected && v.site ? "A conexão com o site caiu. A página tenta de novo sozinha." : st.disconnected ? "O programa Python parou ou a conexão caiu. Os dados na tela são os últimos recebidos." : v.error);
  $("playground").hidden = st.mode !== "infer" || !v.playground || v.online === false || v.readonly;
  renderNote();
  if (v.playground) setupPlayground(v.playground);
  renderFacts(); renderJourney(active); renderStudio(active);
}
// ---------- onde o treino está ----------
const plural = (n, one, many) => `${int(n)} ${n === 1 ? one : many}`;
const clock = (sec) => (sec < 60 ? `${int(sec)} s` : sec < 3600 ? `${int(sec / 60)} min` : `${num(+(sec / 3600).toFixed(1))} h`);
function renderJourney(active) {
  const v = st.status, p = v.progress ?? {}, done = v.state === "finished", bad = v.state === "error";
  // Sem w.epochs, a etapa vem do que o programa executou.
  const phase = done ? "done" : p.phase === "error" || p.phase === "stopped" ? (p.batch ? "train" : "prepare") : p.phase ?? (v.state === "waiting" ? "prepare" : v.step || st.mode === "train" ? "train" : "done");
  const steps = [["prepare", "Preparar"], ["train", "Treinar"], ["test", "Testar"], ["done", "Inferência"]], at = steps.findIndex(([k]) => k === phase);
  $("journey-steps").replaceChildren(...steps.map(([, name], i) => {
    const el = h("li", { className: `${i < at ? "past" : ""}${i === at && bad ? "bad" : ""}`, textContent: name });
    if (i === at) el.setAttribute("aria-current", "step");
    return el;
  }));
  const now = [v.round > 1 || v.knobs && v.round ? `Treino ${v.round}` : "", p.epoch ? `${p.unit === "Etapa" ? "Etapa" : "Época"} ${int(p.epoch)}${p.epochs ? ` de ${int(p.epochs)}` : ""}` : ""].filter(Boolean).join(" · ");
  $("journey-text").textContent = phase === "ready" ? "Pronto para treinar" : now || (v.step ? `Passo ${int(v.step)}` : "");
  const more = phase === "ready" ? "" : v.state === "stopped" ? "Parado antes do fim" : bad ? "Parou com erro" : done ? (v.playground && v.online !== false ? "Modelo pronto para testes" : "Treino concluído")
    : [p.batch ? `${p.unit === "Rodada" ? "Rodada" : "Lote"} ${int(p.batch)}${p.batches ? ` de ${int(p.batches)}` : ""}${phase === "test" ? " do teste" : ""}` : phase === "prepare" ? "Preparando os dados e o modelo" : "", v.paused ? "em pausa" : p.eta != null && active ? `faltam cerca de ${clock(p.eta)}` : ""].filter(Boolean).join(" · ");
  $("journey-more").textContent = more;
  const part = p.phase === "test" ? 1 : p.batches ? p.batch / p.batches : 0;
  $("journey-bar").hidden = !p.epochs;
  $("journey-bar").value = done ? 1 : p.epochs ? (p.epoch - 1 + part) / p.epochs : 0;
}
function renderFacts() {
  const f = st.frame, g = f && st.graphs.get(f.graph), v = st.status;
  const items = st.mode === "train"
    ? [["Passo", f ? int(f.step) : "–"], ["Passos/s", v?.rate ? v.rate.toLocaleString("pt-BR", { maximumFractionDigits: v.rate < 10 ? 1 : 0 }) : "–"], ...(isClassic(f) ? [] : [["Taxa de aprendizado", num(f?.lr)]])]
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
const CLASSIC = [
  ["fit", "Ajuste", "O modelo aprende com os dados de treino."],
  ["forward", "Previsão", "Os dados passam por todas as etapas, da entrada até a resposta."],
  ["score", "Notas", "O Neural mede os acertos e desenha o mapa."],
];
const isClassic = (f) => !!f?.classic;
const stages = (f = st.frame) => (isClassic(f) ? CLASSIC : STAGES);
function renderNote() {
  const text = stages().find(([k]) => k === st.stage)?.[2] ?? st.status?.note ?? "";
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
  const p = st.frame.phases, every = stages(), list = st.mode === "train" ? every : [every.find(([k]) => k === "forward")];
  const total = list.reduce((a, [k]) => a + (p[k] ?? 0), 0);
  if ($("pipeline").childElementCount !== list.length || $("pipeline").firstChild.id !== `stage-${list[0][0]}`) {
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
        special || n.id.startsWith("modelo.") || (n.id === n.type && !act) ? null : h("span", { textContent: [n.id, act].filter(Boolean).join(" + "), title: n.id }), shape), flag, thumb);
    el.style.cssText = `left:${x}px;top:${y}px;width:${CARD.w}px;height:${CARD.h}px`;
    cards.set(n.id, { el, thumb, flag, shape });
    return el;
  }));
  $("graph-info").textContent = plural(g.nodes.length - 2, "operação", "operações");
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
  classic: { ms: 3400, at: { fit: [0, .12], forward: [.12, .9], score: [.9, 1] } },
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
  const plan = PLAN[st.mode === "train" && isClassic(st.frame) ? "classic" : st.mode], [from, to] = plan.at[st.stage] ?? [0, 1];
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
  const { seq } = st.frame, node = { web: "@web", map: "@map" }[st.view] ?? st.node;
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
  if (st.view === "map" && node === "@map") {
    if (st.detail.data) map.update(st.detail.data);
    if (st.frame.seq !== seq) loadDetail();
    return;
  }
  if (st.frame.seq !== seq || st.view !== "layers" || st.node !== node) {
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
  const els = [h("div", { className: "detail-title" }, h("h2", { textContent: n.type }), h("span", { className: "muted", textContent: (n.kind === "module" || n.kind === "op") && !n.id.startsWith("modelo.") ? n.id : "" })),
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
  for (const [k, chart] of parts.trends ?? []) chart.update(frames().filter((f) => f.round === frame.round).map((f) => [f.step, f.nodes[node]?.[k]]).filter((p) => p[1] != null));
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
  const keep = $("compare").value, list = Object.entries(MEASURES).filter(([k, m]) => !(isClassic(st.frame) && k === "time") && (st.mode === "train" && !isClassic(st.frame) || !m.train));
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
      h("span", { textContent: n.kind === "input" || n.kind === "output" || n.id === n.type || n.id.startsWith("modelo.") ? n.type : `${n.id} ${n.type}` }), h("span", { className: `rail${m.log ? " log" : ""}` }, h("i")), h("span"))),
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
  const round = Math.max(1, st.status?.round ?? 1);
  for (const [name, rounds] of st.metrics) {
    if (!charts.has(name)) {
      if (!charts.size) $("metric-charts").replaceChildren();
      charts.set(name, lineChart(name));
      $("metric-charts").append(charts.get(name).el);
    }
    const now = rounds.get(round), before = Math.max(...[...rounds.keys()].filter((r) => r < round));
    charts.get(name).el.hidden = !now;
    if (now) charts.get(name).update(now, Number.isFinite(before) ? { points: rounds.get(before), label: `treino ${before}` } : null);
  }
}
function renderPrediction() {
  const p = st.frame.prediction, info = st.frame.info, parts = st.frame.answer ?? [];
  $("prediction").hidden = (!p && !parts.length) || st.mode !== "infer";
  if ($("prediction").hidden) return;
  const name = info?.own ? ("window" in (test.cfg ?? {}) && test.cfg.window ? "Sua janela" : "Sua entrada") : info?.index == null ? "Seu desenho" : `Amostra ${info.index}`;
  $("prediction").querySelector("h2").textContent = p ? "Previsão" : "Resposta";
  $("pred-input").hidden = info?.input == null; $("pred-input").textContent = info?.input ?? "";
  $("pred-top").parentElement.hidden = !p;
  renderParts(p && parts.length < 2 && parts[0]?.kind !== "text" && parts[0]?.kind !== "image" ? [] : parts, !!p);
  if (!p) {
    $("pred-scale").hidden = $("pred-bars").hidden = true; $("pred-members").replaceChildren();
    const right = info?.expected ?? info?.label ?? info?.target;
    $("pred-note").textContent = !info ? "Primeira amostra do lote" : `${name}${info.edited ? " mudada" : ""}${right != null ? `, resposta certa: ${right}` : ""}`;
    return;
  }
  $("pred-scale").hidden = !p.limits; $("pred-bars").hidden = !!p.limits;
  if (p.limits) return renderMeasure(p, info, name);
  $("pred-note").textContent = info?.own && info.label == null ? `${name}${info.edited ? ", mudada" : ""}`
    : info?.label != null ? `${name}${info.edited ? " mudada" : ""}, classe correta: ${info.label} (${info.label === p[0][0] ? "acertou" : "errou"})`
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
  // neural.team: a mesma classe em todas as redes, para ver quem concorda.
  const members = st.frame.members ?? [];
  $("pred-members").style.setProperty("--label", $("pred-bars").style.getPropertyValue("--label"));
  $("pred-members").replaceChildren(...(members.length ? [h("h3", { textContent: `Cada rede: chance de ${top}` }), ...members.map(([net, list]) => {
    const v = list.find(([k]) => k === top)?.[1], bar = h("i");
    bar.style.width = `${(v ?? 0) * 100}%`;
    return h("div", { className: "cmp" }, h("span", { textContent: net, title: net }), h("span", { className: "rail" }, bar), h("span", { textContent: v == null ? "–" : `${num(+(v * 100).toFixed(1))}%` }));
  })] : []));
}

// A resposta inteira, de qualquer tipo: textos, números, imagens e tensores.
let partViews = [];
function renderParts(parts, more) {
  const key = parts.map((p) => `${p.name}|${p.kind}|${!!p.maps}`).join(";"), box = $("pred-parts");
  box.className = more && parts.length ? "more" : "";
  if (box.dataset.key !== key || !parts.length) {
    box.dataset.key = key;
    partViews = parts.map((p) => {
      const title = h("h3"), body = p.kind === "text" ? h("pre") : p.kind === "image" ? h("canvas", { className: "picture" }) : h("p", { className: "values" }), maps = p.maps ? mapsView() : null;
      return { title, body, maps, el: h("div", {}, title, maps?.el ?? "", body) };
    });
    box.replaceChildren(...partViews.map((v) => v.el));
  }
  parts.forEach((p, i) => {
    const v = partViews[i], shape = p.shape ? `${shapeText(p.shape)}${p.dtype ? `, ${p.dtype}` : ""}` : "";
    v.title.hidden = !p.name && !shape;
    v.title.replaceChildren(p.name, h("span", { className: "muted", textContent: `${p.name && shape ? "  " : ""}${shape}` }));
    if (p.kind === "text") v.body.textContent = p.text;
    else if (p.kind === "image") {
      const rgb = atob(p.data), ctx = v.body.getContext("2d");
      v.body.width = p.w; v.body.height = p.h;
      const img = ctx.createImageData(p.w, p.h);
      for (let k = 0; k < p.w * p.h; k++) img.data.set([rgb.charCodeAt(k * 3), rgb.charCodeAt(k * 3 + 1), rgb.charCodeAt(k * 3 + 2), 255], k * 4);
      ctx.putImageData(img, 0, 0);
    } else {
      v.maps?.update(p.maps);
      const text = p.values.map((x) => (typeof x === "number" ? num(x) : x === true ? "sim" : x === false ? "não" : x)).join("  ");
      v.body.textContent = p.size ? `${text}${p.size > p.values.length ? `  … (${int(p.size)} valores)` : ""}` : "vazio";
    }
  });
}

// Uma rede que responde com um número: o valor, a faixa e o lugar dele na escala.
function renderMeasure(p, info, name) {
  const lo = p.limits[0], hi = p.limits.at(-1), at = (v) => `${Math.min(100, Math.max(0, ((v - lo) / (hi - lo)) * 100))}%`;
  const one = (v) => num(+v.toFixed(1)), right = info?.target;
  $("pred-note").textContent = right != null ? `${name}${info.edited ? " mudada" : ""}, valor correto: ${one(right)} (erro de ${one(Math.abs(p.value - right))})`
    : info?.own ? `${name}${info.edited ? ", mudada" : ""}${info.label != null ? `, faixa correta: ${info.label} (${info.label === p.label ? "acertou" : "errou"})` : ""}`
    : "Primeira amostra do lote";
  $("pred-top").textContent = one(p.value); $("pred-top").className = "";
  $("pred-sure").textContent = [p.name, p.label].filter(Boolean).join(": ");
  const mark = (v, className, text) => { const el = h("i", { className, title: `${text}: ${one(v)}` }); el.style.left = at(v); return el; };
  const bands = p.limits.slice(1).map((to, i) => {
    const el = h("span", { textContent: p.labels?.[i] ?? "", title: `${num(p.limits[i])} a ${num(to)}` });
    el.style.width = `${((to - p.limits[i]) / (hi - lo)) * 100}%`;
    if (p.labels && p.labels[i] === p.label) el.setAttribute("aria-current", "true");
    return el;
  });
  $("pred-scale").replaceChildren(h("div", { className: "bands" }, ...bands),
    h("div", { className: "track" }, ...p.limits.slice(1, -1).map((v) => { const el = h("b"); el.style.left = at(v); return el; }),
      ...(right != null ? [mark(right, "right", "Valor correto")] : []), mark(p.value, "guess", "Resposta da rede")),
    h("div", { className: "limits" }, ...p.limits.map((v) => { const el = h("span", { textContent: num(v) }); el.style.left = at(v); return el; })),
    ...(right != null ? [h("p", { className: "keys muted" }, h("i", { className: "guess" }), "rede", h("i", { className: "right" }), "valor correto")] : []));
  const members = st.frame.members ?? [];
  $("pred-members").style.setProperty("--label", `${Math.min(14, Math.max(0, ...members.map(([net]) => net.length)) + 1)}ch`);
  $("pred-members").replaceChildren(...(members.length ? [h("h3", { textContent: `Cada rede: ${p.name}` }), ...members.map(([net, m]) => {
    const bar = h("i"); bar.style.width = at(m.value);
    return h("div", { className: "cmp" }, h("span", { textContent: net, title: net }), h("span", { className: "rail" }, bar), h("span", { textContent: one(m.value) }));
  })] : []));
}

// ================= área de teste =================
let play = null, playKey = "", drawing = false, sending = false, again = false, last = null;
function setupPlayground(cfg) {
  const key = JSON.stringify(cfg);
  if (key !== playKey) { playKey = key; setupTest(cfg); }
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
async function infer(body, animate = body.animate) {
  if (sending) { again = body; return; } // guarda só o pedido mais novo
  sending = true;
  try {
    const { seq } = await post("api/infer", body);
    $("play-error").hidden = true;
    st.live = false; // mantém o resultado na tela mesmo se chegar outra inferência
    for (let i = 0; i < 40 && !st.frames.has(seq); i++) await new Promise((r) => setTimeout(r, 25));
    if (st.frames.has(seq) && st.mode === "infer") {
      const f = st.frames.get(seq);
      show(f, animate);
      if (f.info?.index != null && !again) { // as mudanças seguintes valem para esta mesma amostra
        test.index = f.info.index;
        if (document.activeElement !== $("pick-index")) $("pick-index").value = f.info.index;
      }
    }
  } catch (e) { $("play-error").textContent = e.message; $("play-error").hidden = false; }
  sending = false;
  if (again) { const next = again; again = false; infer(next); }
}
$("clear").onclick = () => { play.px.fill(0); $("draw").parentElement.classList.remove("used"); drawPixels(); };
$("sample").onclick = () => { closeWindow(); test.index = null; runTest(true); };

// ---------- amostra, janela própria e mudanças na entrada ----------
const EDIT = { gain: 1, noise: 0, shift: 0 };
const test = { cfg: null, index: null, own: null, off: new Set() };
function setupTest(cfg) {
  test.cfg = cfg; test.index = null; test.own = null; test.off.clear();
  $("pick").hidden = !cfg.samples || !("window" in cfg); // um pacote antigo não aceita escolher a classe
  $("pick-class").replaceChildren(h("option", { value: "", textContent: "Qualquer uma" }), ...(cfg.labels ?? []).map((name, i) => h("option", { value: i, textContent: name })));
  $("pick-class").parentElement.hidden = !cfg.labels;
  $("pick-class-name").textContent = cfg.scale ? "Faixa" : "Classe";
  $("pick-index").max = Math.max(0, cfg.samples - 1); $("pick-index").value = "";
  $("window-area").hidden = !cfg.window;
  $("free-area").hidden = !cfg.free;
  if (cfg.free) {
    $("free-area").open = cfg.free.text || (!cfg.samples && !cfg.image);
    $("free-hint").textContent = cfg.free.hint ? `Escreva ou abra um arquivo: ${cfg.free.hint}.` : "Escreva a entrada ou abra um arquivo.";
    $("free-copy").hidden = !cfg.free.copy; $("free-text").value = "";
  }
  if (!cfg.window) return;
  $("edit-shift").min = -(cfg.window.length >> 1); $("edit-shift").max = cfg.window.length >> 1;
  $("window-prepare").parentElement.hidden = !cfg.window.prepare;
  $("edit-channels").replaceChildren(...cfg.window.channels.map((name, i) => h("button", { type: "button", textContent: name, title: name, "aria-pressed": true, onclick: (e) => {
    if (!test.off.delete(i)) test.off.add(i);
    e.currentTarget.setAttribute("aria-pressed", !test.off.has(i));
    runTest();
  } })));
  resetEdit(); renderWindow();
}
function renderWindow() {
  const { own } = test, { channels, length } = test.cfg.window;
  $("pick-class-name").textContent = test.cfg.scale ? (own ? "Faixa correta" : "Faixa") : own ? "Classe correta" : "Classe";
  $("pick-class").options[0].textContent = own ? "Não sei" : "Qualquer uma";
  $("window-own").hidden = !own;
  $("window-start").parentElement.hidden = !own || own.data[0].length === length;
  $("window-save").disabled = !!own;
  $("window-start-value").textContent = own ? int(+$("window-start").value) : "";
  $("window-note").textContent = own ? `${own.name}: ${int(own.data[0].length)} valores em cada canal.`
    : `Uma janela sua, em CSV: ${int(channels.length)} ${channels.length === 1 ? "canal" : "canais"} e pelo menos ${int(length)} valores em cada um.`;
}
function closeWindow() {
  if (!test.own) return;
  test.own = null; $("pick-class").value = ""; renderWindow();
}
function renderEdit() {
  const shift = +$("edit-shift").value;
  $("edit-gain-value").textContent = `${num(+$("edit-gain").value)}×`;
  $("edit-noise-value").textContent = `${num(+$("edit-noise").value)}×`;
  $("edit-shift-value").textContent = `${shift > 0 ? "+" : ""}${int(shift)}`;
}
function resetEdit() {
  for (const [k, v] of Object.entries(EDIT)) $(`edit-${k}`).value = v;
  test.off.clear();
  for (const b of $("edit-channels").children) b.setAttribute("aria-pressed", true);
  renderEdit();
}
function runTest(animate = false) {
  const label = $("pick-class").value === "" ? null : +$("pick-class").value, body = { animate };
  if (test.own) {
    const at = +$("window-start").value;
    body.window = test.own.data.map((row) => row.slice(at, at + test.cfg.window.length));
    body.ready = !$("window-prepare").checked;
    if (label != null) body.label = label;
  } else if (test.index != null) body.index = test.index;
  else if (label != null) body.label = label;
  if (test.cfg.window) {
    const edit = Object.fromEntries(Object.keys(EDIT).map((k) => [k, +$(`edit-${k}`).value]));
    if (test.off.size || Object.entries(EDIT).some(([k, v]) => edit[k] !== v)) body.edit = { ...edit, off: [...test.off] };
  }
  infer(body);
}
$("pick-class").onchange = () => { if (!test.own) test.index = null; runTest(true); };
$("pick-index").onchange = (e) => {
  if (!e.target.reportValidity()) return;
  closeWindow(); test.index = e.target.value === "" ? null : +e.target.value;
  if (test.index != null) $("pick-class").value = "";
  runTest(true);
};
for (const k of Object.keys(EDIT)) $(`edit-${k}`).oninput = () => { renderEdit(); runTest(); };
$("edit-reset").onclick = () => { resetEdit(); runTest(); };
$("window-start").oninput = () => { renderWindow(); runTest(); };
$("window-prepare").onchange = () => runTest();
$("window-open").onclick = () => $("window-file").click();
$("window-file").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = ""; // o mesmo arquivo pode ser aberto de novo depois de uma mudança
  if (!file) return;
  try {
    if (file.size > 60 * 2 ** 20) throw new Error("O arquivo é grande demais. O limite é 60 MB.");
    const text = await file.text(), data = readWindow(text, test.cfg.window);
    test.own = { name: file.name, data }; test.index = null;
    $("pick-index").value = ""; $("pick-class").value = "";
    $("window-start").max = data[0].length - test.cfg.window.length; $("window-start").value = 0;
    $("window-prepare").checked = !text.startsWith(READY);
    renderWindow(); runTest(true);
  } catch (err) { $("play-error").textContent = err.message; $("play-error").hidden = false; }
};
const problem = (err) => { $("play-error").textContent = err.message; $("play-error").hidden = false; };
function runFree(body) {
  closeWindow(); test.index = null; $("pick-index").value = "";
  infer({ ...body, animate: true });
}
$("free-run").onclick = () => runFree({ text: $("free-text").value });
$("free-text").onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("free-run").click(); };
$("free-copy").onclick = async () => {
  try {
    if (test.index == null) throw new Error("Escolha uma amostra primeiro.");
    $("free-text").value = (await post("api/infer", { index: test.index, export: "text" })).text;
    $("play-error").hidden = true;
  } catch (err) { problem(err); }
};
$("free-open").onclick = () => $("free-file").click();
$("free-file").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    if (file.size > 16 * 2 ** 20) throw new Error("O arquivo é grande demais. O limite é 16 MB.");
    const url = await new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => no(new Error("Não foi possível ler o arquivo.")); r.readAsDataURL(file); });
    runFree({ file: { name: file.name, data: url.slice(url.indexOf(",") + 1) } });
  } catch (err) { problem(err); }
};
const READY = "# neural: janela pronta";
$("window-save").onclick = async () => {
  try {
    if (test.index == null) throw new Error("Escolha uma amostra primeiro.");
    const { window: rows } = await post("api/infer", { index: test.index, export: true });
    const lines = [READY, test.cfg.window.channels.join(","), ...rows[0].map((_, t) => rows.map((r) => +r[t].toPrecision(7)).join(","))];
    const a = h("a", { href: URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" })), download: `janela-${test.index}.csv` });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    $("play-error").hidden = true;
  } catch (err) { $("play-error").textContent = err.message; $("play-error").hidden = false; }
};
// Texto -> [canais][tempo]. Aceita canais em linhas ou em colunas, com ou sem nomes.
function readWindow(text, { channels, length }) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim() && !l.startsWith("#"));
  if (!lines.length) throw new Error("O arquivo está vazio.");
  const sep = [";", "\t", ","].find((c) => lines[0].includes(c)) ?? /\s+/;
  let cells = lines.map((l) => (typeof sep === "string" ? l : l.trim()).split(sep).map((v) => v.trim().replace(/^"(.*)"$/, "$1")));
  const value = (v) => (v === "" ? NaN : +(sep === "," ? v : v.replace(",", ".")));
  const flip = (m) => m[0].map((_, i) => m.map((r) => r[i]));
  if (cells.some((r) => r.length !== cells[0].length)) throw new Error("As linhas do arquivo têm tamanhos diferentes.");
  const norm = (v) => v.toLowerCase().replace(/\.+$/, ""), wanted = channels.map(norm);
  const named = (list) => { const have = list.map(norm); return wanted.every((c) => have.includes(c)) ? wanted.map((c) => have.indexOf(c)) : null; };
  let pick = named(cells[0]);
  if (pick) cells = flip(cells.slice(1));
  else if ((pick = named(cells.map((r) => r[0])))) cells = cells.map((r) => r.slice(1));
  if (pick) {
    cells = pick.map((i) => cells[i]);
    if (Number.isNaN(value(cells[0]?.[0] ?? ""))) cells = cells.map((r) => r.slice(1)); // canto da tabela com nomes dos dois lados
  } else {
    if (cells[0].some((v, i) => (i || cells[0].length === 1) && Number.isNaN(value(v)))) cells.shift();
    if (cells.length && cells.every((r) => Number.isNaN(value(r[0])))) cells = cells.map((r) => r.slice(1));
    if (cells.length !== channels.length && cells[0]?.length === channels.length) cells = flip(cells);
  }
  if (cells.length !== channels.length) throw new Error(`O arquivo deve ter ${channels.length === 1 ? "1 canal" : `${channels.length} canais`}, em linhas ou em colunas.`);
  const data = cells.map((r) => r.map(value));
  if (data[0].length < length) throw new Error(`A janela precisa de ${length} valores em cada canal. O arquivo tem ${data[0].length}.`);
  if (data.some((r) => r.some((v) => !Number.isFinite(v)))) throw new Error("O arquivo tem um valor que não é número.");
  return data;
}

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
  const f = st.frame, text = !f ? "Sem quadros" : st.mode === "train" ? [st.status?.round > 1 && f.round ? `Treino ${f.round}` : "", f.epoch ? `Época ${int(f.epoch)}` : "", `Passo ${int(f.step)}`].filter(Boolean).join(" · ") : `Inferência ${i + 1} de ${list.length}`;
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

// ================= centro de controle =================
// Os valores do formulário são da pessoa: o programa só os troca quando ela não mexeu neles.
let knobKey = "", roundKey = "", dirty = new Set(), waiting = null;
const fields = () => [...$("knob-list").querySelectorAll("[name]")];
const read = (el) => (el.type === "checkbox" ? el.checked : el.type === "number" ? (el.value === "" ? null : +el.value) : el.value);
const show1 = (v) => (typeof v === "boolean" ? (v ? "sim" : "não") : typeof v === "number" ? num(v) : v);
function write(values) {
  for (const el of fields()) if (el.name in values) { if (el.type === "checkbox") el.checked = values[el.name]; else el.value = values[el.name]; }
}
function field(k) {
  const id = `knob-${k.name}`, live = k.live ? "Muda durante o treino" : "Vale no próximo treino";
  let el;
  if (k.kind === "choice") el = h("select", { id, name: k.name }, ...k.choices.map((c) => h("option", { value: c, textContent: c })));
  else if (k.kind === "bool") el = h("input", { id, name: k.name, type: "checkbox" });
  else {
    el = h("input", { id, name: k.name, type: "number", required: true, step: k.kind === "int" ? "1" : "any" });
    if (k.min != null) el.min = k.min;
    if (k.max != null) el.max = k.max;
  }
  el.addEventListener("input", () => { if (read(el) === st.status.params[k.name]) dirty.delete(k.name); else dirty.add(k.name); renderKnobNote(); showKnobs(); });
  if (k.live) el.addEventListener("change", async () => {
    if (st.status.state !== "running" || !el.reportValidity()) return;
    if (await studio({ params: { [k.name]: read(el) } })) { dirty.delete(k.name); renderKnobNote(); }
  });
  const text = h("span", { textContent: k.label });
  return h("label", { className: `knob${k.kind === "bool" ? " check" : ""}`, title: live }, ...(k.kind === "bool" ? [el, text] : [text, el]));
}
// Os parâmetros ficam em grupos. Um com `when` só aparece quando o outro tem o valor certo.
function knobGroups(knobs) {
  const names = [...new Set(knobs.map((k) => k.group ?? null))];
  return names.flatMap((name, i) => {
    const list = knobs.filter((k) => (k.group ?? null) === name).map(field);
    return name == null ? list : [h("details", { className: "fold", open: i < 2 }, h("summary", { textContent: name }), h("div", { className: "knobs" }, ...list))];
  });
}
function showKnobs(on = !st.disconnected && st.status.online !== false) {
  const now = Object.fromEntries(fields().map((el) => [el.name, read(el)]));
  for (const k of st.status.knobs) {
    const el = $(`knob-${k.name}`), hidden = !!k.when && !k.when[1].includes(now[k.when[0]]);
    el.parentElement.hidden = hidden; el.disabled = !on || hidden;
  }
  for (const g of $("knob-list").querySelectorAll(".fold")) g.hidden = [...g.querySelectorAll(".knob")].every((x) => x.hidden);
}
$("knob-list").addEventListener("invalid", (e) => { const g = e.target.closest("details"); if (g) g.open = true; }, true); // sem isso, o aviso do navegador não aparece
async function studio(body) {
  try { st.status = await post("api/control", body); $("studio-error").hidden = true; renderStatus(); return true; }
  catch (e) { waiting = null; $("studio-error").textContent = e.message; $("studio-error").hidden = false; renderStatus(); return false; }
}
function renderKnobNote() {
  const v = st.status, live = [...new Set(v.knobs.filter((k) => k.live).map((k) => k.label))], running = v.state === "running";
  const later = v.knobs.filter((k) => dirty.has(k.name) && !(k.live && running)).map((k) => k.label);
  $("knob-note").textContent = !running ? "" : later.length ? `${later.join(", ")}: ${later.length === 1 ? "vale" : "valem"} ao refazer o treino.`
    : live.length ? `${live.join(", ")}: ${live.length === 1 ? "muda" : "mudam"} na hora. O resto vale ao refazer.` : "Para usar outros valores, refaça o treino.";
  $("knob-note").hidden = !$("knob-note").textContent;
}
function renderStudio() {
  const v = st.status;
  $("studio").hidden = !v.knobs || v.readonly;
  if ($("studio").hidden) return;
  const key = JSON.stringify(v.knobs), on = !st.disconnected && v.online !== false, running = v.state === "running";
  if (key !== knobKey) { knobKey = key; dirty.clear(); $("knob-list").replaceChildren(...knobGroups(v.knobs)); }
  if (waiting && (v.round > waiting.round || waiting.stop && !running || Date.now() - waiting.since > 20000)) waiting = null;
  if (!waiting) write(Object.fromEntries(Object.entries(v.params).filter(([k]) => !dirty.has(k) && document.activeElement?.name !== k)));
  showKnobs(on);
  $("start").disabled = !on || !!waiting; $("halt").disabled = !on || !running || !!waiting; $("halt").hidden = !running;
  $("start").textContent = running ? "Parar e refazer" : v.round ? "Refazer treino" : "Iniciar treino";
  $("studio-state").textContent = !on ? "Desconectado" : waiting ? (waiting.stop ? "Parando…" : "Começando…") : running ? (v.paused ? "Em pausa" : "Treinando") : "Pronto";
  renderKnobNote(); renderRounds();
}
// Treinos feitos: só os parâmetros que mudaram entre eles e o resultado final.
function renderRounds() {
  const v = st.status, list = [...v.rounds].reverse(), key = JSON.stringify([v.rounds, v.goal]);
  if (key === roundKey) return;
  roundKey = key;
  const varied = v.knobs.filter((k) => new Set(v.rounds.map((r) => r.params[k.name])).size > 1);
  const END = { error: "parou com erro", stopped: "parado" };
  const at = [...$("rounds").querySelectorAll("button")].indexOf(document.activeElement);
  $("rounds").replaceChildren(...(list.length ? [h("h3", { textContent: "Treinos" }), ...list.map((r) => {
    const goal = v.goal && r.results[v.goal] != null ? v.goal : Object.keys(r.results)[0], params = varied.map((k) => `${k.label} ${show1(r.params[k.name])}`);
    const el = h("button", { type: "button", className: "round", title: "Copiar estes parâmetros para o formulário", onclick: () => {
      write(r.params); for (const k of v.knobs) if (r.params[k.name] !== st.status.params[k.name]) dirty.add(k.name); else dirty.delete(k.name);
      renderKnobNote(); showKnobs();
    } }, h("b", { textContent: `Treino ${r.n}` }), h("span", { textContent: r.state === "running" ? "agora" : goal ? `${goal} ${num(r.results[goal])}` : "" }),
      h("span", { className: "muted", textContent: [...params, r.size ? `${int(r.size)} pesos` : "", r.seconds != null ? clock(r.seconds) : "", END[r.state]].filter(Boolean).join(" · ") || "Parâmetros atuais" }));
    if (r.n === v.round) el.setAttribute("aria-current", "true");
    return el;
  })] : []));
  if (at >= 0) $("rounds").querySelectorAll("button")[at]?.focus();
}
$("knobs").onsubmit = (e) => {
  e.preventDefault();
  const values = Object.fromEntries(fields().map((el) => [el.name, read(el)]));
  waiting = { round: st.status.round, since: Date.now() }; dirty.clear();
  if (st.mode !== "train") setMode("train");
  st.live = true;
  studio({ start: values }).then((ok) => { if (!ok) for (const k of Object.keys(values)) dirty.add(k); });
};
$("halt").onclick = () => { waiting = { round: st.status.round, stop: true, since: Date.now() }; studio({ stop: true }); };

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
  map.draw();
});
addEventListener("keydown", (e) => {
  if (e.key === "Escape" && ["web-unit", "web-column"].includes(e.target.id)) { e.target.blur(); web.release(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, select, textarea")) return;
  if (e.key === " " && !e.target.closest("button") && !$("pause").disabled) { e.preventDefault(); $("pause").click(); }
  else if (e.key === "ArrowLeft" && st.frame) move(-1);
  else if (e.key === "ArrowRight" && st.frame) move(1);
  else if (e.key === "Escape") web.release();
});
// Os gráficos seguem a largura do painel, que muda com a janela e com as divisórias.
function onWidth(el, fn) {
  let last = 0;
  new ResizeObserver(() => { const w = el.clientWidth; if (w && w !== last) { last = w; fn(); } }).observe(el);
}
onWidth($("metric-charts"), () => later("metrics", renderMetrics));
onWidth($("detail"), () => later("detail-size", () => { if (st.view === "layers" && st.detail?.data && st.frame) renderDetail(st.frame); }));

function setView(view) {
  smooth(() => {
    st.view = view;
    for (const o of document.querySelectorAll("[data-view]")) o.setAttribute("aria-pressed", o.dataset.view === view);
    $("detail").hidden = view !== "layers";
    $("map").hidden = view !== "map";
    $("web").hidden = view !== "web";
    web.show(view === "web"); map.show(view === "map");
    loadDetail();
  });
}
for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => setView(b.dataset.view);

createLayout();
setFlow(!reduced.matches);
fillCompare(); renderEmpty();
