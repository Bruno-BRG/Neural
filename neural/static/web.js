// Teia: cada neurônio é um ponto; cada ligação é uma linha com o valor real.
import { divColor, h, hideTip, int, num, paint, s as svg, showTip, tracingImage, waveImages, waveValues, WAVE_SHOWN } from "./charts.js";
import { createScene } from "./scene.js";

const $ = (id) => document.getElementById(id);
const KIND = {
  weight: "peso", conv: "soma do filtro", gate: "peso da entrada no estado candidato",
  value: "peso do caminho de valor da atenção", embedding: "valor da tabela", identity: "passagem direta",
};

const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const ease = (t) => 1 - (1 - t) ** 3;
const mix = (a, b, t) => a + (b - a) * t;
const STEP = 64; // largura mínima de uma coluna
const MORPH = 950, FADE = 240, GROW = 520, RIPPLE = 750; // ms
const HOME = { yaw: .62, pitch: .26 }; // câmera da vista 3D
const LIGHT = { ink: "#eef3fb", soft: "#94a3bb" }; // textos sobre o palco escuro
const COLORS = { blue: [.2, .55, 1], orange: [1, .42, .07] };
const fixed = new URLSearchParams(location.search).get("q") === "max"; // ?q=max: sempre na resolução máxima
// Resolução do desenho, em pixels por ponto da tela. Começa acima da nitidez natural da tela.
function resolution() {
  const dpr = Math.min(3, devicePixelRatio || 1), steps = [...new Set([dpr * .8, dpr, Math.max(dpr, 2)])];
  return { dpr, steps, start: steps.length - 1 };
}

// Com WebGL2, scene.js desenha a rede e o canvas de cima mostra só textos e anéis.
// Sem WebGL2, três camadas 2D: linhas, fluxo animado e neurônios.
export function createWeb({ onFocus, onOpen }) {
  const canvas = $("web-canvas"), nodesCtx = canvas.getContext("2d");
  const linksCtx = $("web-links").getContext("2d"), fxCtx = $("web-fx").getContext("2d");
  let data = null, graph = "", message = "", cols = [], byId = new Map(), nodeCol = new Map();
  let view = { x: 0, y: 0, k: 1 }, focus = null, hover = null, queued = 0, asked = false, size = "";
  let tokens = {}, morphStart = -1e9, valueStart = -1e9, visible = true, glide = null;

  let cam = { yaw: 0, pitch: 0 }, camFrom = cam, camTo = cam, turn = 0, turnFrom = 0, wave = null, lastPick = "", growStart = -1e9;
  let framed = true; // a câmera mantém a rede inteira no quadro até a pessoa mover ou aproximar
  let drag = null, lastFrame = 0, ripples = [], floor = null;
  let sharp = resolution(), level = sharp.start, times = [], top = Infinity, retry = 0, patience = 15000; // nitidez automática
  let version = 0, painted = ""; // textos já desenhados
  document.fonts?.ready.then(() => { painted = ""; draw(1); });
  let scene = createScene($("web-gl"), () => { scene = null; plain(); size = ""; draw(); });
  function plain() { // sem WebGL2 não há vista 3D
    $("web").classList.remove("gl");
    const [space, columns] = $("web-layout").children;
    space.hidden = true; $("web-layout").classList.remove("three");
    if (space.getAttribute("aria-pressed") === "true") { space.setAttribute("aria-pressed", false); columns.setAttribute("aria-pressed", true); }
  }
  if (scene) $("web").classList.add("gl"); else plain();

  const choice = (id) => $(id).querySelector('[aria-pressed="true"]').value;
  const layout = () => choice("web-layout"), measure = () => choice("web-measure");
  function readTokens() {
    const style = getComputedStyle(document.documentElement);
    for (const k of ["ink", "ink-2", "axis", "surface", "grid", "blue", "neg", "orange"]) tokens[k] = style.getPropertyValue(`--${k}`).trim();
  }
  const unitName = (c, i) => c.tags?.[i] ?? int(c.index ? c.index[i] : i);
  const unitText = (c, i) => `${c.unit ?? "neurônio"} ${unitName(c, i)}`; // um modelo clássico tem vizinhos, regras...
  const PLURAL = { "vetor de suporte": "vetores de suporte", decisão: "decisões" };
  const label = (c) => (c.type === "Entrada" || c.unit || c.id === c.type ? c.type : c.id.startsWith(`${c.type}#`) ? c.id : `${c.type} ${c.id}`);
  const short = (ctx, text, room) => { if (ctx.measureText(text).width <= room) return text; while (text.length > 2 && ctx.measureText(`${text}…`).width > room) text = text.slice(0, -1); return `${text}…`; };
  const isOff = (c, i) => c.off?.has(i) ?? false; // o dropout zerou o neurônio inteiro
  const plainName = (t) => t.replace(/alization$/, "").replace(/(Pool)(ing)?\dd$/i, "$1").replace(/_?\dd$/, "").replace(/^relu$/, "ReLU").replace(/^gelu$/, "GELU").replace(/^./, (x) => x.toUpperCase());

  // ---------- câmera ----------
  const dist = () => Math.max(1300, (floor?.span ?? 0) * 1.5);
  // Um ponto da rede na tela: x, y, escala e distância. Igual à função project de scene.js.
  function project(x, y, z = 0, c = cam, v = view) {
    const W = canvas.clientWidth / 2, H = canvas.clientHeight / 2, yaw = c.yaw, D = dist();
    x -= W; y -= H;
    const x1 = x * Math.cos(yaw) + z * Math.sin(yaw), z1 = -x * Math.sin(yaw) + z * Math.cos(yaw);
    const y2 = y * Math.cos(c.pitch) + z1 * Math.sin(c.pitch), z2 = -y * Math.sin(c.pitch) + z1 * Math.cos(c.pitch), s = D / Math.max(D * .16, D - z2);
    return [(W + x1 * s) * v.k + v.x, (H + y2 * s) * v.k + v.y, s * v.k, z2];
  }

  // ---------- posições ----------
  // Cada camada é uma placa. A entrada fica na frente e a saída fica no fundo.
  function placeSpace(W, H, rows) {
    const depth = rows.length, span = depth > 1 ? Math.max(W * 1.02, (depth - 1) * 100) : 0, gapX = span / Math.max(1, depth - 1);
    const S = Math.min(H * .78, Math.max(150, gapX * 1.22));
    let low = 0;
    rows.forEach((group, d) => group.forEach((c, g) => {
      const room = S / group.length - (group.length > 1 ? 24 : 0), line = c.names && c.n <= 16;
      const per = line ? 1 : c.n === 784 ? 28 : Math.ceil(Math.sqrt(c.n)), rowsN = Math.ceil(c.n / per);
      const gap = Math.min(c.images ? (c.n === 1 ? 210 : 104) : line ? 44 : 40, (line ? H * .84 : room) / Math.max(per, rowsN));
      const x = W / 2 - span / 2 + d * gapX, cy = H / 2 + (g - (group.length - 1) / 2) * (S / group.length);
      c.r = Math.max(1, c.images ? gap * .45 : Math.min(line ? 15 : 13, gap * .37)); c.ring = 0;
      c.x = []; c.y = []; c.z = [];
      for (let i = 0; i < c.n; i++) { c.x.push(x); c.y.push(cy + (Math.floor(i / per) - (rowsN - 1) / 2) * gap); c.z.push(((i % per) - (per - 1) / 2) * gap); }
      c.per = per; c.cx = x; c.cy = cy - ((rowsN - 1) / 2) * gap - c.r - 14; c.wide = gapX || W;
      low = Math.max(low, cy + (rowsN / 2) * gap);
    }));
    floor = { x: W / 2, y: low + 34, span };
  }
  function place(W, H) {
    placeAll(W, H);
    for (const c of cols) if (layout() !== "space") c.z = new Array(c.n).fill(0);
  }
  // ---------- cartões da Teia: um por camada, com as etapas dela ----------
  const NARROW = 700, CARD = 176; // largura da tela que muda o arranjo; largura de um cartão
  const visibleSteps = (c) => c.steps.filter((t) => t.kind !== "shape" && t.id !== "output");
  // level 3: curva da ativação. 2: etapas e intervalo de valores. 1: etapas. 0: nome.
  const cardHeight = (c, level) => 44 + (level > 1 && c.values ? 16 : 0) + (level ? visibleSteps(c).reduce((a, t) => a + 18 + (level > 2 && t.curve ? 46 : 0), 0) : 0);
  const byDepth = () => [...cols].sort((a, b) => a.depth - b.depth);
  const pairs = (list) => list.reduce((rows, c, i) => { if (i % 2) rows.at(-1).push(c); else rows.push([c]); return rows; }, []);
  // Celular. No 3D, as camadas da esquerda ficam na coluna da esquerda, para as linhas não se cruzarem.
  function narrowRows() {
    const list = byDepth(), top = Math.ceil(Math.ceil(list.length / 2) / 2) * 2;
    if (layout() !== "space") return pairs(list);
    return [list.slice(0, top), list.slice(top)].flatMap((part) => { const m = Math.ceil(part.length / 2); return pairs(part.slice(0, m).flatMap((c, i) => (part[m + i] ? [c, part[m + i]] : [c]))); });
  }
  const rowHeight = (row) => Math.max(...row.map((c) => cardHeight(c, 3))) + 8;
  // No 3D, `free` é a parte da tela que a rede pode usar, entre os cartões.
  const plainFree = (H) => ({ top: Math.min(96, H * .22), bottom: H - Math.min(46, H * .07) });
  let cardsOn = false, noRoom = false, free = { top: 0, bottom: 0 };
  // Com a câmera movida, os cartões saem da frente e os nomes acompanham as camadas.
  const carded = () => layout() === "radial" || (layout() === "space" && cardsOn && (framed || canvas.clientWidth < NARROW) && cols.some((c) => c.card));
  function placeSpaceCards(W, H) {
    free = plainFree(H); noRoom = false;
    for (const c of cols) c.card = null;
    if (!cardsOn) return;
    if (W < NARROW) {
      const { cy, R } = placeCards(W, H, W * .42);
      free = { top: cy - R - 2, bottom: cy + R + 2 };
      return;
    }
    // Uma camada em cima e a seguinte embaixo, para as linhas ficarem curtas.
    const list = byDepth(), rows = [list.filter((_, i) => i % 2 === 0), list.filter((_, i) => i % 2)], most = rows[0].length;
    const w = Math.min(CARD, (W - 12) / most - 8), tallest = (row, l) => Math.max(0, ...row.map((c) => cardHeight(c, l)));
    const level = [3, 2, 1, 0].find((l) => tallest(rows[0], l) + tallest(rows[1], l) <= H * (H < 460 ? .36 : .54)); // tela baixa: cartões menores, rede maior
    if (w < 146 || level == null) { noRoom = true; $("web-cards").hidden = true; return; } // rede funda demais para cartões: ficam só os nomes
    const at = (c) => project(c.cx, H / 2, 0, HOME, { x: 0, y: 0, k: 1 })[0], x0 = at(list[0]), x1 = at(list.at(-1)), wide = Math.min(W - 150, (x1 - x0) || 1);
    rows.forEach((row, low) => {
      const xs = row.map((c) => W / 2 + ((at(c) - (x0 + x1) / 2) / ((x1 - x0) || 1)) * wide - w / 2);
      xs.forEach((x, i) => { xs[i] = Math.max(x, i ? xs[i - 1] + w + 8 : 10); });
      for (let i = xs.length - 1; i >= 0; i--) xs[i] = Math.min(xs[i], i < xs.length - 1 ? xs[i + 1] - w - 8 : W - w - 10);
      row.forEach((c, i) => { // embaixo, à direita, ficam os botões de zoom
        const h = cardHeight(c, level), under = xs[i] + w > W - 330 ? 54 : 10;
        c.card = { x: xs[i], y: low ? H - under - h : 10, w, h, level, low: !!low };
      });
    });
    free = { top: 14, bottom: H - 14 };
  }
  // Enquadra a rede na vista 3D sem passar por baixo dos cartões.
  function fitSpace(from, W) {
    const v = { x: 0, y: 0, k: 1 }, boxes = cols.map((c) => {
      const b = [Infinity, Infinity, -Infinity, -Infinity];
      for (let i = 0; i < c.n; i++) {
        const [x, y, s] = project(c.x[i], c.y[i], c.z[i], { ...from }, v), r = c.r * s;
        b[0] = Math.min(b[0], x - r); b[1] = Math.min(b[1], y - r); b[2] = Math.max(b[2], x + r); b[3] = Math.max(b[3], y + r);
      }
      return b;
    });
    const [x0, y0, x1, y1] = [0, 1, 2, 3].map((j) => Math[j < 2 ? "min" : "max"](...boxes.map((b) => b[j])));
    // Um nome comprido na saída precisa de lugar à direita.
    const pen = canvas.getContext("2d"); pen.font = "700 20px 'Hanken Grotesk', sans-serif";
    W -= Math.max(0, Math.min(150, ...[Math.max(0, ...cols.filter((c) => c.names && c.n > 1).flatMap((c) => c.names.map((n) => pen.measureText(n).width)))]) - 34);
    const max = Math.min(1.6, (W - 90) / (x1 - x0), (free.bottom - free.top) / (y1 - y0)), mid = (free.top + free.bottom) / 2, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    const place = (k, cy) => ({ k, x: W / 2 - mx * k, y: cy - my * k }), cards = W < NARROW ? [] : cols.filter((c) => c.card).map((c) => c.card);
    if (!cards.length) return place(max, mid);
    const clear = (k, cy) => { const p = place(k, cy), gap = 16; return boxes.every((b) => cards.every((q) => b[0] * k + p.x > q.x + q.w + gap || b[2] * k + p.x + 6 < q.x - gap || b[1] * k + p.y > q.y + q.h + gap || b[3] * k + p.y < q.y - gap)); };
    let fitted = { k: max * .5, cy: mid };
    search: for (let k = max; k > max * .5; k *= .97) for (let d = 0; d <= 130; d += 10) for (const cy of [mid - d, mid + d]) if (cy - ((y1 - y0) / 2) * k > 8 && cy + ((y1 - y0) / 2) * k < free.bottom + 6 && clear(k, cy)) { fitted = { k, cy }; break search; }
    return place(fitted.k, fitted.cy);
  }
  function placeCards(W, H, R = W / 2 - 16) {
    const list = byDepth();
    if (W < NARROW) { // celular: duas colunas de cartões, acima e abaixo do desenho
      const rows = narrowRows(), half = Math.ceil(rows.length / 2), w = (W - 24) / 2;
      let y = 8, cy = 0;
      rows.forEach((row, i) => {
        if (i === half) { cy = y + R + 14; y += 2 * R + 28; }
        row.forEach((c, j) => { c.card = { x: 8 + j * (w + 8), y, w, h: rowHeight(row) - 8, level: 3, low: i >= half }; });
        y += rowHeight(row);
      });
      return { cx: W / 2, cy: cy || y + R + 14, R };
    }
    const half = Math.ceil(list.length / 2);
    [list.slice(0, half), list.slice(half)].forEach((side, right) => {
      const room = H - (right ? 66 : 12) - 12, sum = (l) => side.reduce((a, c) => a + cardHeight(c, l) + 8, -8);
      const level = [3, 2, 1, 0].find((l) => sum(l) <= room) ?? 0, free = Math.max(0, room - sum(level)) / Math.max(1, side.length);
      let y = 12 + free / 2;
      for (const c of side) {
        const h = cardHeight(c, level);
        c.card = y + h <= H - 4 ? { x: right ? W - CARD - 10 : 10, y, w: CARD, h, level } : null; // rede funda demais: sem lugar para este cartão
        y += h + 8 + free;
      }
    });
    return { cx: W / 2, cy: H / 2, R: Math.min(W / 2 - CARD - 26, H / 2 - 16) };
  }
  // No celular, a Teia fica mais alta para caber todos os cartões.
  function fitStage() {
    const el = canvas.parentElement, W = canvas.clientWidth, space = layout() === "space", tall = data && (layout() === "radial" || (space && cardsOn)) && W < NARROW && document.fullscreenElement !== el;
    const height = tall ? `${Math.ceil(narrowRows().reduce((a, row) => a + rowHeight(row), 0) + W * (space ? .84 : 1) + (space ? 44 : 10))}px` : "";
    $("web-cards").hidden = !space || noRoom; cardsButton();
    el.classList.toggle("tall", !!tall);
    if (el.style.height !== height) el.style.height = height;
  }
  function drawCards(ctx, color) {
    const font = "'Hanken Grotesk', sans-serif", pick = lit();
    const fit = (text, room) => short(ctx, text, room);
    ctx.save(); ctx.shadowBlur = 0; ctx.lineJoin = "round";
    const list = cols.filter((c) => c.card), tone = (c) => (!pick || pick.id === c.id || c.on?.some(Boolean) ? 1 : .4);
    for (const c of list) { // linha do cartão até o anel da camada
      const { x, y, w, h } = c.card, [cx, cy] = project(c.cx, c.cy), side = canvas.clientWidth >= NARROW;
      if (layout() === "space") { // até a borda da placa, em cima ou embaixo
        const low = c.card.low, first = low ? c.n - 1 - ((c.n - 1) % c.per) : 0, ends = [first, Math.min(first + c.per, c.n) - 1].map((i) => { const [px, py, s] = project(c.x[i], c.y[i], c.z[i]); return [px, py + (low ? 1 : -1) * (c.r * s * 1.15 + 5)]; });
        const tx = (ends[0][0] + ends[1][0]) / 2, ty = (ends[0][1] + ends[1][1]) / 2, ax = Math.max(x + 14, Math.min(x + w - 14, tx)), ay = low ? y : y + h;
        ctx.globalAlpha = tone(c) * (pick?.id === c.id ? 1 : .75); ctx.strokeStyle = ctx.fillStyle = pick?.id === c.id ? color.ink : color.line; ctx.lineWidth = pick?.id === c.id ? 1.8 : 1.2;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(tx, ty); ctx.stroke(); ctx.beginPath(); ctx.arc(tx, ty, 3.2, 0, 7); ctx.fill();
        continue;
      }
      const ax = side ? (x < cx ? x + w : x) : x + w / 2, ay = side ? y + h / 2 : y < cy ? y + h : y;
      const shared = cols.filter((o) => o.depth === c.depth).length > 1, mid = Math.floor(c.n / 2), d = Math.hypot(ax - cx, ay - cy) || 1, ring = c.ring * view.k;
      const [tx, ty] = shared ? project(c.x[mid], c.y[mid]) : [cx + ((ax - cx) / d) * ring, cy + ((ay - cy) / d) * ring];
      ctx.globalAlpha = tone(c) * (pick?.id === c.id ? 1 : .75); ctx.strokeStyle = ctx.fillStyle = pick?.id === c.id ? color.ink : color.line; ctx.lineWidth = pick?.id === c.id ? 1.8 : 1.2;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(tx, ty); ctx.stroke(); ctx.beginPath(); ctx.arc(tx, ty, 3.2, 0, 7); ctx.fill();
    }
    for (const c of list) {
      const { x, y, w, h, level } = c.card, L = x + 11, R = x + w - 11, chosen = pick?.id === c.id, unit = chosen ? pick.unit : null;
      ctx.globalAlpha = 1; ctx.fillStyle = color.card; ctx.beginPath(); ctx.roundRect(x, y, w, h, 10); ctx.fill();
      ctx.globalAlpha = tone(c); ctx.strokeStyle = chosen ? color.ink : color.edge; ctx.lineWidth = chosen ? 1.8 : 1; ctx.stroke();
      const text = (t, at, f, fill, align = "left") => { ctx.font = `${f} ${font}`; ctx.fillStyle = fill; ctx.textAlign = align; ctx.fillText(t, align === "left" ? L : R, at); };
      ctx.font = `600 13.5px ${font}`;
      text(fit(ctx.measureText(label(c)).width > R - L && c.type !== "Entrada" ? c.id : label(c), R - L), y + 19, "600 13.5px", color.ink);
      text(unit == null ? count(c) : unitText(c, unit), y + 35, "12px", color.soft);
      if (unit != null) text(num(c.values?.[unit]), y + 35, "600 12px", color.ink, "right");
      let at = y + 35;
      if (level > 1 && c.values) { at += 16; text(c.n === 1 ? `média ${num(c.values[0])}` : `de ${num(Math.min(...c.values))} a ${num(Math.max(...c.values))}`, at, "12px", color.soft); }
      if (level) for (const t of visibleSteps(c)) {
        at += 18;
        text(plainName(t.type), at, "600 12px", color.accent);
        const room = R - L - ctx.measureText(plainName(t.type)).width - 7, info = stepText(c, t, unit, true);
        ctx.font = `12px ${font}`;
        if (info) { ctx.fillStyle = color.soft; ctx.textAlign = "right"; ctx.fillText(fit(info, room * 1.2), R, at, room); } // até 20% mais estreito antes de cortar
        if (level > 2 && t.curve) { miniCurve(ctx, c, t, unit, L, at + 6, R - L, 36, color); at += 46; }
      }
    }
    ctx.restore();
  }
  // A curva real da ativação, com um ponto para cada neurônio da camada.
  function miniCurve(ctx, c, t, unit, x, y, w, h, color) {
    const { x: xs, y: ys } = t.curve, x0 = Math.min(0, xs[0]), x1 = Math.max(0, xs.at(-1)), y0 = Math.min(0, ...ys), y1 = Math.max(0, ...ys);
    const X = (v) => x + 3 + ((v - x0) / (x1 - x0 || 1)) * (w - 6), Y = (v) => y + h - 3 - ((v - y0) / (y1 - y0 || 1)) * (h - 6);
    ctx.strokeStyle = color.edge; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, Y(0)); ctx.lineTo(x + w, Y(0)); ctx.moveTo(X(0), y); ctx.lineTo(X(0), y + h); ctx.stroke();
    ctx.strokeStyle = color.accent; ctx.lineWidth = 1.8; ctx.beginPath(); xs.forEach((v, i) => ctx.lineTo(X(v), Y(ys[i]))); ctx.stroke();
    if (!t.exact || !t.before) return; // em convoluções e sequências, o valor mostrado é uma média e não fica na curva
    ctx.fillStyle = color.ink;
    const tone = ctx.globalAlpha, dot = (i, r) => { ctx.beginPath(); ctx.arc(X(t.before[i]), Y(t.after[i]), r, 0, 7); ctx.fill(); };
    ctx.globalAlpha = tone * (unit == null ? .6 : .25);
    for (let i = 0; i < c.n; i++) dot(i, 1.5);
    ctx.globalAlpha = tone;
    if (unit != null) dot(unit, 4);
  }

  function placeAll(W, H) {
    const depth = Math.max(...cols.map((c) => c.depth)) + 1, rows = Array.from({ length: depth }, () => []);
    cols.forEach((c) => rows[c.depth].push(c));
    if (layout() === "space") { placeSpace(W, H, rows); return placeSpaceCards(W, H); }
    if (layout() === "radial") {
      const { cx, cy, R } = placeCards(W, H);
      rows.forEach((group, d) => {
        // A entrada fica no anel externo; a saída fica no centro.
        const r = R * (1 - (d / Math.max(1, depth - 1)) * .8), total = group.reduce((a, c) => a + c.n + 1, 0);
        let at = 0;
        for (const c of group) {
          const gap = (2 * Math.PI * r) / total;
          c.r = Math.max(.8, Math.min(9, gap * .42)); c.ring = r; c.cx = cx; c.cy = cy;
          c.x = []; c.y = [];
          for (let i = 0; i < c.n; i++) {
            const a = ((at + i + .5) / total) * 2 * Math.PI - Math.PI / 2;
            c.x.push(cx + r * Math.cos(a)); c.y.push(cy + r * Math.sin(a));
          }
          at += c.n + 1;
        }
      });
      return;
    }
    const top = W < 640 ? 150 : 62, room = H - top - 14, step = Math.max(STEP, W / depth);
    rows.forEach((group, d) => {
      const slot = room / group.length;
      group.forEach((c, g) => {
        const usable = slot - (group.length > 1 ? 62 : 6), wide = step * .5;
        // Camadas grandes viram um bloco com várias fileiras.
        let per = 1;
        while (per < c.n && (usable / Math.ceil(c.n / per)) < Math.min(c.n > 40 ? 40 : 15, wide / per)) per++;
        if (c.n === 784 && c.type === "Entrada") per = 28;
        const lines = Math.ceil(c.n / per), gap = Math.min(c.images ? 46 : 30, usable / lines, per > 1 ? wide / per : 46);
        c.r = Math.max(.8, Math.min(c.images ? 20 : 11, gap * .42)); c.ring = 0;
        const x0 = (d + .5) * step - ((per - 1) * gap) / 2, y0 = top + g * slot + (group.length > 1 ? 54 : 0) + (usable - (lines - 1) * gap) / 2;
        c.x = []; c.y = [];
        for (let i = 0; i < c.n; i++) { c.x.push(x0 + (i % per) * gap); c.y.push(y0 + Math.floor(i / per) * gap); }
        c.wide = step; c.cx = (d + .5) * step; c.cy = group.length > 1 ? top + g * slot + 40 : top - 16;
      });
    });
  }


  // ---------- desenho ----------
  // 1: só os neurônios. 2: neurônios e linhas.
  function draw(level = 2) {
    queued = Math.max(queued, level);
    if (!asked) { asked = true; requestAnimationFrame(() => { asked = false; paintNow(); }); }
  }
  function paintNow() { const l = queued; queued = 0; if (l && visible) render(l); }
  const lit = () => hover ?? focus;
  function prepare(ctx) {
    const el = ctx.canvas, W = canvas.clientWidth, H = canvas.clientHeight, dpr = Math.min(3, devicePixelRatio || 1);
    const w = Math.round(W * dpr), hh = Math.round(H * dpr);
    if (el.width !== w || el.height !== hh) { el.width = w; el.height = hh; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H); ctx.globalAlpha = 1;
    ctx.translate(view.x, view.y); ctx.scale(view.k, view.k); ctx.lineCap = "round";
  }
  // Ponto de uma ligação, com f de 0 (origem) a 1 (destino).
  const skips = (a, b) => layout() === "columns" && b.depth - a.depth > 1;
  function bend(a, b, x0, y0, x1, y1) {
    const mx = (x1 - x0) / 3;
    return [x0 + mx, x1 - mx, Math.max(y0, y1) + 70 * (b.depth - a.depth) ** .5];
  }
  function point(a, b, i, j, f) {
    const x0 = a.x[i], y0 = a.y[i], x1 = b.x[j], y1 = b.y[j];
    if (!skips(a, b)) return [mix(x0, x1, f), mix(y0, y1, f)];
    const [cx0, cx1, dip] = bend(a, b, x0, y0, x1, y1), g = 1 - f;
    const p = (p0, p1, p2, p3) => g ** 3 * p0 + 3 * g * g * f * p1 + 3 * g * f * f * p2 + f ** 3 * p3;
    return [p(x0, cx0, cx1, x1), p(y0, dip, dip, y1)];
  }
  function chosenLinks(link) {
    const m = link[measure()], n = link.a.length;
    const pick = lit();
    if (pick?.unit != null && [link.from, link.to].includes(pick.id)) {
      const side = link.to === pick.id ? link.b : link.a, out = [];
      for (let i = 0; i < n; i++) if (side[i] === pick.unit) out.push(i);
      return out;
    }
    if (!m) return Array.from({ length: n }, (_, i) => i);
    link.order ??= {};
    link.order[measure()] ??= Array.from({ length: n }, (_, i) => i).sort((a, b) => Math.abs(m[b]) - Math.abs(m[a]));
    const p = $("web-count").value / 100;
    return link.order[measure()].slice(0, Math.ceil(p === 0 ? 0 : Math.exp(Math.log(10) * (1 - p) + Math.log(Math.max(10, n)) * p)));
  }

  function render(level) {
    fitStage();
    const W = canvas.clientWidth, H = canvas.clientHeight, now = performance.now();
    if (!W || !H) return;
    readTokens();
    if (glide) {
      const t = Math.min(1, (now - glide.start) / glide.ms), e = ease(t);
      view = Object.fromEntries(["x", "y", "k"].map((k) => [k, mix(glide.from[k], glide.to[k], e)]));
      if (t === 1) glide = null;
      level = 2;
    }
    if (!data) {
      for (const c of [linksCtx, fxCtx, nodesCtx]) prepare(c);
      if (scene) paintScene(W, H, now, 1);
      nodesCtx.setTransform(canvas.width / W, 0, 0, canvas.height / H, 0, 0);
      nodesCtx.fillStyle = scene ? LIGHT.soft : tokens["ink-2"]; nodesCtx.font = "15px 'Hanken Grotesk', sans-serif"; nodesCtx.textAlign = "center";
      nodesCtx.fillText(message, W / 2, H / 2);
      return;
    }
    const key = [W, H, layout(), graph].join();
    if (key !== size || cols.some((c) => !c.x)) {
      const before = cols.map((c) => c.x && { x: c.x, y: c.y, z: c.z, r: c.r });
      const turned = size && size.split(",").slice(2).join() !== key.split(",").slice(2).join();
      const start = !size || turned || size.split(",")[0] !== String(W);
      size = key; place(W, H); level = 2;
      const space = layout() === "space" ? 1 : 0;
      camFrom = { ...cam }; turnFrom = turn; camTo = space ? { ...HOME } : { yaw: 0, pitch: 0 };
      const still = !turned || !before.every(Boolean) || reduced.matches;
      if (still) { if (start || !space) cam = { ...camTo }; turn = space; if (start) view = home(); }
      else travel(home(), MORPH);
      if (turned && before.every(Boolean) && !reduced.matches) { // a forma mudou: os neurônios andam até o novo lugar
        morphStart = now;
        cols.forEach((c, i) => { c.morph = { from: before[i], to: { x: c.x, y: c.y, z: c.z, r: c.r } }; });
      } else cols.forEach((c) => { c.morph = null; });
    }
    const m = Math.min(1, (now - morphStart) / MORPH), moving = cols.some((c) => c.morph);
    if (moving) {
      const e = m < .5 ? 4 * m ** 3 : 1 - (2 - 2 * m) ** 3 / 2; // sai devagar e chega devagar
      cam = { yaw: mix(camFrom.yaw, camTo.yaw, e), pitch: mix(camFrom.pitch, camTo.pitch, e) }; turn = mix(turnFrom, layout() === "space" ? 1 : 0, e);
      for (const c of cols) if (c.morph) {
        const { from, to } = c.morph;
        c.x = m === 1 ? to.x : to.x.map((x, i) => mix(from.x[i], x, e)); c.y = m === 1 ? to.y : to.y.map((y, i) => mix(from.y[i], y, e)); c.z = m === 1 ? to.z : to.z.map((z, i) => mix(from.z[i], z, e));
        c.r = mix(from.r, to.r, e);
        if (m === 1) c.morph = null;
      }
      level = 2;
    }
    const fade = reduced.matches ? 1 : Math.min(1, (now - valueStart) / FADE);
    if (scene) {
      if (level === 2) sync(now);
      paintScene(W, H, now, ease(fade));
      const text = [W, H, devicePixelRatio, view.x, view.y, view.k, cam.yaw, cam.pitch, turn, version, lastPick, moving && m < 1].join();
      if (text !== painted || ripples.length) { // com a câmera parada, os textos já estão prontos
        painted = ripples.length ? "" : text;
        prepare(nodesCtx); nodesCtx.setTransform(canvas.width / W, 0, 0, canvas.height / H, 0, 0);
        overlay(now, moving && m < 1);
      }
      if (glide || (moving && m < 1)) draw(2); else if (fade < 1 || now - growStart < GROW || ripples.length) draw(1);
      return;
    }
    if (level === 2) renderLinks();
    renderNodes(ease(fade), moving && m < 1);
    if (glide || (moving && m < 1)) draw(2); else if (fade < 1) draw(1);
  }

  // ---------- vista com WebGL2 ----------
  function sync(now) { version++; // envia posições, valores e ligações para a placa de vídeo
    const pick = lit(), key = pick ? `${pick.id},${pick.unit}` : "", changed = key !== lastPick;
    if (changed) { lastPick = key; if (!reduced.matches) growStart = now; }
    for (const c of cols) {
      const linked = pick && focusSet(c);
      const on = Float32Array.from({ length: c.n }, (_, i) => +(!pick || (pick.id === c.id && (pick.unit == null || pick.unit === i)) || linked.has(i)));
      c.was = changed ? c.on ?? on : c.was?.length === c.n ? c.was : on; c.on = on;
    }
    scene.setNodes(cols);
    let shown = 0, total = 0;
    const out = [], flat = layout() === "radial";
    data.links.forEach((link, li) => {
      const a = byId.get(link.from), b = byId.get(link.to), related = !pick || [a.id, b.id].includes(pick.id);
      const far = b.depth - a.depth > 1 && !flat, common = { a: a.id, b: b.id, d0: a.depth, d1: b.depth, curve: flat ? 0 : 1, dip: far ? 95 * (b.depth - a.depth) ** .5 : 0, from: +(pick?.id === b.id) };
      if (link.kind === "group") { // sem peso único por par: uma faixa liga os dois grupos
        const n = 18, d = new Float32Array(n * 8);
        for (let i = 0; i < n; i++) {
          const f = i / (n - 1), p = (c) => [mix(c.x[0], c.x[c.n - 1], f), mix(c.y[0], c.y[c.n - 1], f), mix(c.z[0], c.z[c.n - 1], f)];
          d.set([...p(a), ...p(b), 0, f], i * 8);
        }
        out.push({ ...common, data: d, n, base: related ? 1 : .2, neutral: true, wide: 1, band: Math.max(9, (Math.abs(b.y[b.n - 1] - b.y[0]) + Math.abs(a.y[a.n - 1] - a.y[0])) / n) });
        return;
      }
      total += link.total;
      if (!related) return;
      const m = link[measure()], max = m ? link.max[measure()] || 1 : 1, list = chosenLinks(link), d = new Float32Array(list.length * 8);
      shown += list.length;
      list.forEach((i, j) => { // as mais fortes por último, por cima
        const ia = link.a[i], ib = link.b[i];
        // na vista 3D, a linha encosta na esfera em vez de entrar nela
        d.set([a.x[ia] + (a.pics ? 0 : a.r * turn), a.y[ia], a.z[ia], b.x[ib] - (b.pics ? 0 : b.r * turn), b.y[ib], b.z[ib], m ? m[i] / max : .4, ((i * 37 + li * 11) % 101) / 101], (list.length - 1 - j) * 8);
      });
      out.push({ ...common, data: d, n: list.length, base: Math.min(1, 6 / Math.sqrt(list.length || 1) + .1) * (pick ? 1.25 : 1), neutral: !m, wide: pick ? 1.25 : 1, band: 0 });
    });
    scene.setLinks(out);
    note(shown, total);
  }
  function paintScene(W, H, now, k) {
    const live = !!wave, last = Math.max(0, ...cols.map((c) => c.depth)), dt = now - lastFrame;
    lastFrame = now;
    if (live && !fixed) adapt(dt, now);
    for (const c of cols) c.far = c.x ? project(c.x[0], c.y[0], 0)[3] - c.depth * .001 : 0;
    const back = wave?.stage === "backward", moving = back || wave?.stage === "forward", beat = wave ? Math.sin(Math.PI * wave.v) : 0, stage = wave?.stage;
    const color = back || stage === "loss" ? COLORS.orange : COLORS.blue;
    const flash = (c) => {
      if (!wave) return 0;
      if (moving) { const d = (wave.pos - c.depth) * (back ? -1 : 1); return d < 0 ? Math.max(0, 1 + d / .12) : Math.exp(-d * 4.5); }
      return (stage === "data" && !c.depth) || (stage === "loss" && c.depth === last) || (stage === "optimizer" && c.depth) ? beat : 0;
    };
    const x0 = cols.find((c) => !c.depth)?.cx ?? 0, x1 = cols.find((c) => c.depth === last)?.cx ?? 0;
    scene.draw({ W, H, scale: fixed ? Math.max(2, sharp.dpr) : sharp.steps[level], view, cam: { yaw: cam.yaw, pitch: cam.pitch }, dist: dist(), time: reduced.matches ? 0 : (now / 1000) % 2000,
      cols: data ? cols : [], k, sel: reduced.matches ? 1 : Math.min(1, (now - growStart) / 220), turn: (turn * Math.PI) / 2, grow: reduced.matches ? 2 : ease(Math.min(1, (now - growStart) / GROW)) * 1.13,
      wave: { pos: wave?.pos, dir: moving ? (back ? -1 : 1) : 0, color, ambient: live ? 1 : 0, pulse: stage === "loss" || stage === "optimizer" ? beat : 0, flash },
      floor: floor && turn > .02 && data ? { x: floor.x, y: floor.y, w: floor.span * .5 + W * .75, d: H * 1.5, alpha: turn, sweep: moving ? mix(x0, x1, wave.pos / Math.max(1, last)) : null } : null });
  }
  // Mais pontos quando sobra tempo; menos só quando a lentidão continua. Uma travada isolada não conta.
  function adapt(dt, now) {
    if (dt > 250 || document.hidden) { times = []; return; } // a aba estava parada
    if (sharp.dpr !== Math.min(3, devicePixelRatio || 1)) { sharp = resolution(); level = sharp.start; top = Infinity; times = []; }
    if (times.push(dt) < 90) return;
    const sorted = times.sort((a, b) => a - b), typical = sorted[45], tail = sorted[72];
    times = [];
    if (typical > (level > 1 ? 24 : 42) && level > 0) { top = --level; retry = now + patience; patience = Math.min(patience * 2, 240000); }
    else if (tail < 19 && level < sharp.steps.length - 1 && (level < top || now > retry)) level++;
  }
  function overlay(now, moving) { // textos e anéis, por cima da luz
    const ctx = nodesCtx, font = "'Hanken Grotesk', sans-serif", kind = layout(), pick = lit();
    const ring = (c, i, extra, alpha, width) => {
      const [x, y, s] = project(c.x[i], c.y[i], c.z[i]);
      ctx.globalAlpha = alpha; ctx.lineWidth = width; ctx.beginPath(); ctx.arc(x, y, c.r * s * (c.images ? 1.4 : 1) + extra, 0, 7); ctx.stroke();
    };
    ctx.strokeStyle = LIGHT.ink;
    const p = pick && byId.get(pick.id);
    if (p && pick.unit != null && pick.unit < p.n) ring(p, pick.unit, 4, 1, 2);
    ripples = ripples.filter((r) => now - r.start < RIPPLE && byId.get(r.id)?.n > r.unit);
    for (const r of ripples) for (const lag of [0, .22]) { const t = (now - r.start) / RIPPLE - lag; if (t > 0) ring(byId.get(r.id), r.unit, 4 + ease(Math.min(1, t)) * 90, (1 - Math.min(1, t)) * .7, 2); }
    crosses(ctx, LIGHT.ink);
    if (moving) return;
    ctx.textAlign = "center"; ctx.fillStyle = LIGHT.ink;
    const alpha = (c) => (!pick || pick.id === c.id || c.on?.some(Boolean) ? 1 : .35);
    if (carded()) drawCards(ctx, { ink: LIGHT.ink, soft: LIGHT.soft, line: "#8296b8", accent: "#7db4ff", edge: "#2b3854", card: "#0b1120" });
    else names(ctx, cols.map((c) => {
      const [x, base] = project(c.cx, c.cy);
      const y = kind === "space" ? Math.min(...[0, Math.min(c.per, c.n) - 1].map((i) => { const flat = c.pics ? c.r : 0, [, py, s] = project(c.x[i], c.y[i] - flat, c.z[i] - flat); return py - (flat ? 0 : c.r * s) - 12; })) : base; // acima do canto mais alto da placa
      return { c, x, y, alpha: alpha(c) };
    }), { ink: LIGHT.ink, soft: LIGHT.soft, line: "#5b6b86", accent: "#7db4ff" });
    for (const c of cols) if (c.names && c.r * view.k > 3) {
      const top = c.values ? c.values.indexOf(Math.max(...c.values)) : -1;
      for (let i = 0; i < c.n; i++) {
        const [x, y, s] = project(c.x[i], c.y[i], c.z[i]), best = i === top; // a maior saída fica em destaque
        ctx.globalAlpha = (c.on?.[i] ? 1 : .35) * (best ? 1 : .72); ctx.fillStyle = LIGHT.ink; ctx.font = `${best ? 700 : 500} ${best ? (kind === "radial" ? 15 : 20) : 13}px ${font}`;
        if (kind === "radial") {
          if (c.names[i].length > 3 && c.n > 1) continue;
          if (c.n === 1) { ctx.textAlign = "center"; ctx.fillText(c.names[i], x, y - c.r * s - 8); continue; }
          const [cx, cy] = project(c.cx, c.cy); ctx.textAlign = "center"; ctx.fillText(c.names[i], mix(x, cx, .42), mix(y, cy, .42) + 5);
        } else if (c.n === 1) { // saída binária: a resposta fica embaixo, longe do nome da camada, sem sair da tela
          ctx.textAlign = "center"; const half = ctx.measureText(c.names[i]).width / 2 + 10;
          ctx.fillText(c.names[i], Math.min(x, canvas.clientWidth - half), kind === "space" && !carded() ? y + c.r * s + 24 : y - c.r * s - 12);
        } else { ctx.textAlign = "left"; ctx.fillText(short(ctx, c.names[i], 150), x + c.r * s + 10, y + (best ? 7 : 4.5)); }
      }
    }
    for (const c of cols) if (c.leads && c.r * view.k > 60 && kind === "space") {
      c.leads.forEach((name, i) => { // os nomes seguem a borda esquerda da placa
        const down = ((12 + (i + .5) * ((512 - 24) / c.leads.length)) / 512) * 2 - 1, [x, y, s] = project(c.x[0], c.y[0] + down * c.r, c.z[0] - c.r * .93);
        ctx.globalAlpha = c.on?.[0] ? 1 : .35; ctx.fillStyle = LIGHT.ink; ctx.textAlign = "left";
        ctx.font = `600 ${Math.min(13, ((c.r * s * 2) / c.leads.length) * .8)}px ${font}`; ctx.fillText(name, x, y + 4);
      });
    }
    const used = [];
    for (const c of cols) if (c.tags && !c.names && c.r * view.k > (c.unit ? 5 : 12) && kind !== "radial") {
      const order = Array.from({ length: c.n }, (_, i) => i);
      if (c.unit && c.values) order.sort((a, b) => (c.on?.[b] ?? 0) - (c.on?.[a] ?? 0) || Math.abs(c.values[b]) - Math.abs(c.values[a]));
      for (const i of order) {
        const inside = kind === "space", [x, y, s] = project(c.x[i], c.y[i] - (inside ? c.r * .62 : 0), c.z[i] - (inside ? c.r * .8 : 0));
        if (!inside && c.per > 1) continue;
        ctx.globalAlpha = c.on?.[i] ? 1 : .35; ctx.fillStyle = LIGHT.ink; ctx.font = `600 ${inside ? Math.min(15, Math.max(9, c.r * s * .3)) : 12}px ${font}`;
        if (c.unit) { // nomes compridos: sem lugar, fica só o nome dos que mais pesam
          const size = inside ? 11.5 : 12, right = x + c.r * s * .4 + 6; ctx.font = `600 ${size}px ${font}`;
          const text = short(ctx, c.tags[i], 170), w = ctx.measureText(text).width, box = inside ? [right, y - 9, right + w, y + 6] : [x - c.r * s - 8 - w, y - 8, x - c.r * s - 8, y + 6];
          if (used.some((u) => u[0] < box[2] + 6 && u[2] > box[0] - 6 && u[1] < box[3] + 2 && u[3] > box[1] - 2)) continue;
          used.push(box); ctx.textAlign = "left"; ctx.lineWidth = 3; ctx.strokeStyle = "rgba(5,7,15,.75)"; ctx.lineJoin = "round";
          if (inside) ctx.strokeText(text, box[0], y + 4);
          ctx.fillText(text, box[0], y + 4); continue;
        }
        ctx.textAlign = inside ? "left" : "right"; ctx.fillText(c.tags[i], inside ? x : x - c.r * s - 8, y + 4);
      }
    }
    ctx.globalAlpha = 1; ctx.shadowBlur = 0;
  }

  // Um × em cada neurônio que o dropout desligou neste passo.
  function crosses(ctx, color) {
    ctx.strokeStyle = color; ctx.lineCap = "round";
    for (const c of cols) for (const i of c.off ?? []) {
      const [x, y, s] = project(c.x[i], c.y[i], c.z[i]), r = c.r * s * .5;
      if (r < 1.2) continue;
      ctx.globalAlpha = c.on?.[i] === 0 ? .15 : .85; ctx.lineWidth = Math.min(2, r * .4);
      ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  // Nomes das camadas. Sem espaço ao lado, o nome sobe para uma linha livre em vez de ser cortado.
  function names(ctx, items, color) {
    const W = canvas.clientWidth, font = "'Hanken Grotesk', sans-serif", narrow = W < 640, chosen = lit()?.id, placed = [];
    const wide = (text, f) => { ctx.font = `${f} ${font}`; return ctx.measureText(text).width; };
    for (const it of items) {
      const { c } = it, kinds = narrow ? ["activation", "dropout"] : ["norm", "activation", "dropout"];
      const path = c.id.split("."), digits = /^\d+$/.test(path.at(-1)); // nn.Sequential: só o número não diz nada
      it.name = (narrow && !c.unit && c.type !== "Entrada" && !(digits && path.length < 2) ? path.slice(digits ? -2 : -1).join(".") : label(c));
      if (it.name.length > 34) it.name = `…${it.name.slice(-33)}`; // o fim do nome diz mais que o começo
      it.sub = narrow ? int(c.count) : count(c);
      const steps = c.steps.filter((t) => kinds.includes(t.kind));
      it.steps = [...new Set(steps.map((t) => plainName(t.type)))].join(" · ");
      it.curve = steps.find((t) => t.curve)?.curve;
      it.icon = it.curve ? 20 : 0;
      it.w = Math.max(wide(it.name, "600 13.5px"), wide(it.sub, "12px"), it.steps ? wide(it.steps, "500 12px") + it.icon : 0);
      it.h = it.steps ? 45 : 30;
      it.cx = Math.max(it.w / 2 + 6, Math.min(W - it.w / 2 - 6, it.x));
    }
    const hits = (it, y, pad) => placed.find((p) => Math.abs(p.cx - it.cx) < (p.w + it.w) / 2 + pad && y > p.y - p.h - pad / 2 && y - it.h < p.y + pad / 2);
    for (const it of [...items].sort((a, b) => (b.c.id === chosen) - (a.c.id === chosen) || a.c.depth - b.c.depth)) {
      const { c } = it;
      let y = it.y, p;
      while ((p = hits(it, y, 12))) y = p.y - p.h - 7;
      let lift = it.y - y;
      // Fica na linha anterior enquanto ela servir, para o nome não pular quando a câmera balança.
      if (c.lift != null && c.lift < lift + 60 && c.lift >= lift && !hits(it, it.y - c.lift, 2)) lift = c.lift;
      else if (c.lift < lift && !hits(it, it.y - c.lift, 4)) lift = c.lift;
      it.y -= lift; c.lift = lift;
      if (lift && it.y - it.h < -4) { c.lift = null; continue; } // não há espaço: o nome aparece ao escolher a camada
      placed.push({ cx: it.cx, w: it.w, h: it.h, y: it.y });
    }
    for (const it of items) if (it.c.lift > 6) { // linha fina até a camada, sem passar por cima de outros nomes
      ctx.globalAlpha = it.alpha * .8; ctx.strokeStyle = color.line; ctx.lineWidth = 1; ctx.beginPath();
      let y = it.y + 5;
      const end = it.y + it.c.lift + 6, over = placed.filter((p) => Math.abs(p.cx - it.x) < p.w / 2 + 3 && p.y > y && p.y - p.h < end).sort((a, b) => a.y - b.y);
      for (const p of [...over, { y: 0, h: -end }]) { const stop = Math.min(end, p.y - p.h - 2); if (stop > y) { ctx.moveTo(it.x, y); ctx.lineTo(it.x, stop); } y = Math.max(y, p.y + 5); }
      ctx.stroke();
    }
    ctx.textAlign = "center";
    for (const it of items) {
      if (it.c.lift == null) continue;
      let y = it.y - (it.steps ? 31 : 16);
      const write = (text, f, fill, x = it.cx) => { ctx.font = `${f} ${font}`; ctx.fillStyle = fill; ctx.fillText(text, x, y); y += 15.5; };
      ctx.globalAlpha = it.alpha;
      write(it.name, "600 13.5px", color.ink); write(it.sub, "12px", color.soft);
      if (!it.steps) continue;
      if (it.curve) { // miniatura da curva real da ativação
        const { x: xs, y: ys } = it.curve, x0 = it.cx - (wide(it.steps, "500 12px") + it.icon) / 2, lo = Math.min(...ys), hi = Math.max(...ys);
        ctx.strokeStyle = color.accent; ctx.lineWidth = 1.6; ctx.lineJoin = "round"; ctx.beginPath();
        xs.forEach((v, i) => ctx.lineTo(x0 + ((v - xs[0]) / (xs.at(-1) - xs[0] || 1)) * 14, y - 1 - ((ys[i] - lo) / (hi - lo || 1)) * 8));
        ctx.stroke();
      }
      write(it.steps, "500 12px", color.accent, it.cx + it.icon / 2);
    }
    ctx.globalAlpha = 1;
  }

  function renderLinks() {
    const ctx = linksCtx, pick = lit();
    prepare(ctx);
    if (layout() === "radial") {
      ctx.strokeStyle = tokens.grid; ctx.lineWidth = 1;
      for (const c of cols) { ctx.beginPath(); ctx.arc(c.cx, c.cy, c.ring, 0, 7); ctx.stroke(); }
    }
    let shown = 0, total = 0;
    for (const link of data.links) {
      const a = byId.get(link.from), b = byId.get(link.to), related = !pick || [a.id, b.id].includes(pick.id);
      if (link.kind === "group") {
        // Sem peso único por par: uma faixa liga os dois grupos.
        ctx.globalAlpha = related ? .2 : .05; ctx.fillStyle = ctx.strokeStyle = tokens.axis;
        ctx.beginPath();
        [[a, 0], [b, 0], [b, b.n - 1], [a, a.n - 1]].forEach(([c, i], j) => ctx[j ? "lineTo" : "moveTo"](c.x[i], c.y[i]));
        ctx.closePath(); ctx.fill();
        ctx.lineWidth = 1.5; ctx.globalAlpha = related ? .7 : .15; ctx.stroke();
        continue;
      }
      total += link.total;
      if (!related) continue;
      const m = link[measure()], max = m ? link.max[measure()] || 1 : 1, list = chosenLinks(link);
      shown += list.length;
      const base = Math.min(1, 6 / Math.sqrt(list.length) + .22);
      for (let j = list.length - 1; j >= 0; j--) { // as mais fortes por último, por cima
        const i = list[j], v = m ? m[i] / max : 0, f = Math.abs(v);
        ctx.strokeStyle = m ? (v >= 0 ? tokens.blue : tokens.neg) : tokens.axis;
        ctx.globalAlpha = m ? (.05 + .95 * f) * base : .6;
        ctx.lineWidth = (m ? .4 + 2.2 * f : 1) * (pick ? 1.3 : 1);
        const x0 = a.x[link.a[i]], y0 = a.y[link.a[i]], x1 = b.x[link.b[i]], y1 = b.y[link.b[i]];
        ctx.beginPath(); ctx.moveTo(x0, y0);
        if (skips(a, b)) { // passa por baixo das colunas do meio
          const [cx0, cx1, dip] = bend(a, b, x0, y0, x1, y1);
          ctx.bezierCurveTo(cx0, dip, cx1, dip, x1, y1);
        } else ctx.lineTo(x1, y1);
        ctx.stroke();
      }
    }
    note(shown, total);
  }
  function note(shown, total) {
    const parts = [`${int(shown)} de ${int(total)} ligações na tela.`];
    if (!focus) parts.push(`${layout() === "space" ? "Arraste para girar" : "Arraste para mover"} e use a roda ou dois dedos para aproximar.`);
    parts.push(focus ? "Esc ou clique no fundo para soltar a seleção." : "Aponte para um neurônio para ver as ligações dele. Clique para fixar.");
    if (cols.some((c) => c.images)) parts.push("Em convoluções, cada neurônio é um canal.");
    if (cols.some((c) => c.wave?.w > WAVE_SHOWN / 2 || c.rows?.w > WAVE_SHOWN)) parts.push("As placas mostram o começo da onda; clique em uma para ver a onda inteira.");
    if (data.links.some((l) => l.kind === "group")) parts.push("Faixa cinza: não há um peso único por par.");
    $("web-note").textContent = parts.join(" ");
  }

  // Sem WebGL2, cada mapa vira um canvas pequeno, feito só quando aparece.
  function picture(c, i) {
    if (c.pics === true) c.pics = [];
    return c.pics[i] ??= (() => { const k = document.createElement("canvas"); c.drawn ??= c.wave ? waveImages(c.wave) : c.leads ? tracingImage(c.rows) : c.images; paint(k, c.drawn, i); return k; })();
  }
  function renderNodes(k, moving) {
    const ctx = nodesCtx, pick = lit(), font = "'Hanken Grotesk', sans-serif", { ink, surface, axis } = tokens;
    prepare(ctx);
    for (const c of cols) {
      const linked = pick && focusSet(c);
      for (let i = 0; i < c.n; i++) {
        const v = c.level ? mix(c.before?.[i] ?? c.level[i], c.level[i], k) : null;
        const chosen = pick?.id === c.id && pick.unit === i, on = !pick || chosen || (pick.id === c.id && pick.unit == null) || linked.has(i);
        ctx.globalAlpha = 1;
        ctx.beginPath(); ctx.arc(c.x[i], c.y[i], c.r + (chosen ? 2 : 0), 0, 7);
        ctx.fillStyle = surface; ctx.fill();
        ctx.globalAlpha = on ? 1 : .16;
        if (c.pics && c.r > 5) {
          ctx.save(); ctx.clip(); ctx.imageSmoothingEnabled = false;
          ctx.drawImage(picture(c, i), c.x[i] - c.r, c.y[i] - c.r, c.r * 2, c.r * 2); ctx.restore();
        } else { ctx.fillStyle = v == null ? surface : divColor(v); ctx.fill(); }
        if (c.r > 2.5 || chosen) { ctx.strokeStyle = chosen ? ink : axis; ctx.lineWidth = chosen ? 2.4 : .7; ctx.stroke(); }
        if (c.names && layout() === "radial" && !moving && c.names[i].length < 4) { // do lado de dentro do anel
          ctx.fillStyle = ink; ctx.font = `600 12px ${font}`; ctx.textAlign = "center";
          ctx.fillText(c.names[i], mix(c.x[i], c.cx, .42), mix(c.y[i], c.cy, .42) + 4);
        }
        if (c.names && c.r > 3.5 && layout() === "columns" && !moving) {
          ctx.fillStyle = ink; ctx.font = `13px ${font}`; ctx.textAlign = "left"; ctx.fillText(c.names[i], c.x[i] + c.r + 7, c.y[i] + 4.5);
        }
      }
    }
    ctx.globalAlpha = 1; ctx.textAlign = "center";
    const onScreen = (f) => { ctx.save(); ctx.setTransform(ctx.canvas.width / canvas.clientWidth, 0, 0, ctx.canvas.height / canvas.clientHeight, 0, 0); f(); ctx.restore(); };
    onScreen(() => crosses(ctx, ink));
    if (moving) return;
    if (layout() === "columns") onScreen(() => names(ctx, cols.map((c) => {
      const [x, y] = project(c.cx, c.cy);
      return { c, x, y, alpha: 1 };
    }), { ink, soft: tokens["ink-2"], line: axis, accent: tokens.blue }));
    else onScreen(() => drawCards(ctx, { ink, soft: tokens["ink-2"], line: axis, accent: tokens.blue, edge: tokens.grid, card: surface }));
  }

  // ---------- fluxo animado ----------
  function glow(c, color, strength) {
    if (c.r < 2.5) return;
    fxCtx.fillStyle = color;
    for (let i = 0; i < c.n; i++) {
      fxCtx.globalAlpha = strength * (.12 + .4 * Math.abs(c.level?.[i] ?? .5));
      fxCtx.beginPath(); fxCtx.arc(c.x[i], c.y[i], c.r + 3 + 3 * strength, 0, 7); fxCtx.fill();
    }
  }
  function flow(stage, v, ids = []) {
    if (scene) {
      if (!stage || !visible || !data || !cols[0]?.x) { const was = wave; wave = null; if (was) draw(1); return null; }
      const last = Math.max(...cols.map((c) => c.depth)), back = stage === "backward", at = Math.min(last + .7, v * (last + .7));
      wave = { stage, v, pos: back ? last - at : at };
      queued = Math.max(queued, 1); paintNow(); // já estamos dentro de um quadro: outro pedido desenharia só metade deles
      return stage === "forward" || back ? card(back ? Math.max(0, wave.pos) : Math.min(last, at), back, ids) : null;
    }
    if (!visible || !data || !cols[0]?.x || !tokens.blue) return null;
    prepare(fxCtx);
    if (!stage) return null;
    const ctx = fxCtx, last = Math.max(...cols.map((c) => c.depth)), beat = Math.sin(Math.PI * v);
    if (stage === "data") for (const c of cols.filter((x) => !x.depth)) glow(c, tokens.blue, beat);
    if (stage === "loss") for (const c of cols.filter((x) => x.depth === last)) glow(c, tokens.orange, beat);
    if (stage === "optimizer") for (const c of cols.filter((x) => x.depth)) glow(c, tokens.blue, beat);
    if (stage !== "forward" && stage !== "backward") return null;
    const back = stage === "backward", at = Math.min(last, v * (last + .7)), pos = back ? last - at : at;
    for (const link of data.links) {
      const a = byId.get(link.from), b = byId.get(link.to), f = (pos - a.depth) / (b.depth - a.depth);
      if (f < -.1 || f > 1.1 || (lit() && ![a.id, b.id].includes(lit().id))) continue;
      const m = link.a && link[measure()], max = m ? link.max[measure()] || 1 : 1;
      const list = link.a ? chosenLinks(link).slice(0, 70) : Array.from({ length: 12 }, (_, i) => i);
      for (const i of list) {
        const ia = link.a ? link.a[i] : Math.floor(((i + .5) / 12) * a.n), ib = link.a ? link.b[i] : Math.floor(((i + .5) / 12) * b.n);
        const head = f + (((i * 37) % 17) / 17 - .5) * .16, power = m ? Math.abs(m[i] / max) : .4; // pequeno atraso por ligação
        ctx.strokeStyle = back ? tokens.orange : m ? (m[i] >= 0 ? tokens.blue : tokens.neg) : tokens.axis;
        ctx.lineWidth = 1.6 + 2.4 * power;
        for (let k = 0; k < 3; k++) { // cauda que some aos poucos
          const f0 = head - (back ? -1 : 1) * (k + 1) * .045, f1 = head - (back ? -1 : 1) * k * .045;
          if (Math.min(f0, f1) < 0 || Math.max(f0, f1) > 1) continue;
          ctx.globalAlpha = (.35 + .65 * power) * (1 - k * .3);
          ctx.beginPath(); ctx.moveTo(...point(a, b, ia, ib, f0)); ctx.lineTo(...point(a, b, ia, ib, f1)); ctx.stroke();
        }
      }
    }
    for (const c of cols) { const near = 1 - Math.abs(pos - c.depth) / .35; if (near > 0) glow(c, back ? tokens.orange : tokens.blue, near); }
    return card(pos, back, ids);
  }
  function card(pos, back, ids) { // cartão do grafo que corresponde a esta posição
    const here = Math[back ? "ceil" : "floor"](pos + (back ? -1e-6 : 1e-6)), group = ids.filter((id) => byId.get(nodeCol.get(id))?.depth === here);
    return group[Math.min(group.length - 1, Math.floor(Math.abs(pos - here) * group.length))] ?? null;
  }
  const count = (c) => (c.unit ? `${c.whole > c.count ? `${int(c.count)} de ` : ""}${int(c.whole ?? c.count)} ${(c.whole ?? c.count) === 1 ? c.unit : PLURAL[c.unit] ?? `${c.unit}s`}` : c.index ? `${int(c.n)} de ${int(c.count)}` : `${int(c.count)} ${c.count === 1 ? "neurônio" : "neurônios"}`);
  function focusSet(c) {
    const pick = lit(), out = new Set(), any = pick.unit == null;
    for (const l of data.links) {
      if (l.from !== pick.id && l.to !== pick.id) continue;
      if (!l.a) { // faixa entre grupos: todos participam
        if (l.from === c.id || l.to === c.id) for (let i = 0; i < c.n; i++) out.add(i);
        continue;
      }
      if (l.from === pick.id && l.to === c.id) l.a.forEach((a, i) => (any || a === pick.unit) && out.add(l.b[i]));
      if (l.to === pick.id && l.from === c.id) l.b.forEach((b, i) => (any || b === pick.unit) && out.add(l.a[i]));
    }
    return out;
  }

  // ---------- seleção: um neurônio ou uma coluna inteira (unit null) ----------
  function setFocus(next, quiet = false) {
    focus = next; hover = null;
    if (scene && next?.unit != null && !reduced.matches) ripples.push({ ...next, start: performance.now() });
    $("web-column").value = next?.id ?? "";
    $("web-unit").value = next?.unit != null ? (byId.get(next.id).index?.[next.unit] ?? next.unit) : "";
    if (next && !quiet) onFocus(next.id);
    renderFocus(); draw();
  }
  let panelKey = "";
  function renderFocus() {
    const box = $("neuron");
    box.hidden = !focus || !data || !visible;
    if (box.hidden) { panelKey = ""; return; }
    const c = byId.get(focus.id), unit = focus.unit, one = unit != null;
    const sides = !one ? [] : [["Recebe de", "to", "from", "b", "a"], ["Envia para", "from", "to", "a", "b"]].map(([title, mine, other, me, you]) => {
      const rows = data.links.filter((l) => l[mine] === c.id && l.a).flatMap((l) =>
        l[me].map((u, i) => u === unit && { col: byId.get(l[other]), unit: l[you][i], w: l.w?.[i], s: l.s?.[i], kind: l.kind }).filter(Boolean));
      rows.sort((a, b) => Math.abs(b[measure()] ?? 0) - Math.abs(a[measure()] ?? 0));
      if (!rows.length) return null;
      const top = Math.abs(rows[0][measure()] ?? 0) || 1;
      return h("div", { className: "link-list" }, h("h3", { textContent: title }),
        h("div", { className: "link-row head" }, ...["Mais fortes", "Peso", "Sinal"].map((t) => h("span", { textContent: t }))),
        ...rows.slice(0, 6).map((r) => {
          const v = r[measure()], bar = v == null ? null : h("i", { className: v < 0 ? "neg" : "" });
          if (bar) bar.style.width = `${(Math.abs(v) / top) * 55}%`;
          return h("button", { type: "button", className: "link-row", title: KIND[r.kind], onclick: () => setFocus({ id: r.col.id, unit: r.unit }) },
            h("span", { textContent: `${label(r.col)}, ${unitName(r.col, r.unit)}` }), h("span", { textContent: r.w == null ? "direto" : num(r.w) }), h("span", { textContent: num(r.s) }), bar);
        }));
    }).filter(Boolean);
    const value = c.values?.[unit];
    const parts = [h("div", { className: "panel-head" }, h("h2", { textContent: one ? `${label(c)}, ${unitText(c, unit)}` : label(c) }),
        h("button", { type: "button", className: "icon", textContent: "×", "aria-label": "Soltar a seleção", onclick: () => setFocus(null) })),
      one ? h("p", { className: "value", textContent: num(value) }) : null,
      h("p", { className: "muted", textContent: one ? "Valor na primeira amostra." : `${count(c)}. Clique em um neurônio para ver as ligações dele.` }), one && c.wave ? waveView(c, unit) : one && c.leads ? tracing(c) : null, stepList(c, unit), ...sides,
      h("button", { type: "button", className: "wide", textContent: "Ver a camada em detalhe", onclick: () => onOpen(c.id) })];
    // Guarda o foco do teclado, porque os quadros chegam várias vezes por segundo.
    const at = [...box.querySelectorAll("button")].indexOf(document.activeElement), key = [focus.id, unit].join();
    box.replaceChildren(...parts.filter(Boolean));
    if (at >= 0) (box.querySelectorAll("button")[key === panelKey ? at : 0])?.focus();
    panelKey = key;
  }

  // Todos os eletrodos, com a onda inteira.
  function tracing(c) {
    const m = c.rows, W = 260, row = 17, top = Math.max(Math.abs(m.lo), Math.abs(m.hi)) || 1;
    return h("div", {}, svg("svg", { viewBox: `0 0 ${W} ${row * m.n + 6}`, class: "tracing", role: "img", "aria-label": `Ondas de ${m.n} canais` }, ...c.leads.flatMap((name, k) => {
      const v = waveValues(m, k), mid = 3 + (k + .5) * row, text = svg("text", { x: 0, y: mid + 3.5 }); text.textContent = name;
      return [text, svg("path", { d: `M${v.map((a, i) => `${(30 + (i / (v.length - 1)) * (W - 30)).toFixed(1)},${(mid - (a / top) * row).toFixed(1)}`).join("L")}` })];
    })), h("p", { className: "muted", textContent: `Ondas completas, ${int(m.length)} amostras por canal.` }));
  }
  // A onda inteira de um canal.
  function waveView(c, unit) {
    const v = waveValues(c.wave, unit), top = Math.max(Math.abs(c.wave.lo), Math.abs(c.wave.hi)) || 1, W = 260, H = 96, y = (a) => H / 2 - (a / top) * (H / 2 - 4);
    return h("div", {}, svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "curve", role: "img", "aria-label": `Onda de ${int(c.wave.length)} amostras` },
      svg("line", { class: "base", x1: 0, x2: W, y1: H / 2, y2: H / 2 }), svg("path", { class: "line thin", d: `M${v.map((a, i) => `${((i / (v.length - 1)) * W).toFixed(1)},${y(a).toFixed(1)}`).join("L")}` })),
      h("p", { className: "muted", textContent: `Onda completa, ${int(c.wave.length)} amostras.` }));
  }

  // Ativação, dropout, normalização e pooling: o valor antes e depois de cada etapa.
  function stepText(c, t, unit, brief = false) {
    const one = unit != null, zero = t.after?.filter((v) => v === 0).length;
    if (t.kind === "dropout") {
      if (!t.off) return t.before ? (brief ? "sem efeito" : "sem efeito na inferência") : "";
      if (one) return t.off[unit] > .999 ? (brief ? "desligado" : "desligado neste passo") : t.off[unit] > 0 ? `${Math.round(t.off[unit] * 100)}% ${brief ? "desligado" : "dos valores desligados"}` : t.before[unit] === 0 ? (brief ? "já em zero" : "já estava em zero") : `${num(t.before[unit])} → ${num(t.after[unit])}`;
      const off = t.off.filter((v) => v > .999).length, share = t.off.reduce((a, v) => a + v, 0) / t.off.length;
      return t.exact ? `desligou ${int(off)}${brief ? "/" : " de "}${int(c.n)}` : `desligou ${Math.round(share * 100)}%${brief ? "" : " dos valores"}`;
    }
    if (one && t.after) return t.before ? `${num(t.before[unit])} → ${num(t.after[unit])}` : num(t.after[unit]);
    if (t.std) return brief ? `σ ${t.std.map((v) => num(Number(v.toPrecision(2)))).join("→")}` : `desvio padrão ${num(t.std[0])} → ${num(t.std[1])}`;
    if (t.sizes) return t.sizes.map((d) => d.join("×")).join(brief ? "→" : " → ");
    if (t.kind !== "activation" || !t.zeros) return "";
    return t.exact && zero && !(brief && c.n > 999) ? `${int(zero)}${brief ? "/" : " de "}${int(c.n)} em zero` : `${num(Math.round(t.zeros * 1000) / 10)}% ${brief ? "em zero" : "dos valores em zero"}`;
  }
  function stepList(c, unit) {
    const list = visibleSteps(c), one = unit != null;
    if (!list.length) return null;
    return h("div", { className: "steps" }, h("h3", { textContent: "Etapas da camada" }), ...list.flatMap((t) => [
      h("div", { className: "step" }, h("span", { textContent: plainName(t.type) }), h("span", { textContent: stepText(c, t, unit) })),
      t.curve ? curve(t, one && t.exact && t.before ? unit : null) : null]).filter(Boolean));
  }
  function curve(t, unit) { // valores reais: antes no eixo x, depois no eixo y
    const { x, y } = t.curve, W = 260, H = 96, P = 9, x0 = Math.min(0, x[0]), x1 = Math.max(0, x.at(-1)), y0 = Math.min(0, ...y), y1 = Math.max(0, ...y);
    const X = (v) => P + ((v - x0) / (x1 - x0 || 1)) * (W - 2 * P), Y = (v) => H - P - ((v - y0) / (y1 - y0 || 1)) * (H - 2 * P);
    return svg("svg", { class: "curve", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Curva de ${plainName(t.type)}: antes de ${num(x[0])} a ${num(x.at(-1))}, depois de ${num(Math.min(...y))} a ${num(Math.max(...y))}` },
      svg("line", { class: "base", x1: P, x2: W - P, y1: Y(0), y2: Y(0) }), svg("line", { class: "base", x1: X(0), x2: X(0), y1: P, y2: H - P }),
      svg("polyline", { class: "line", points: x.map((v, i) => `${X(v)},${Y(y[i])}`).join(" ") }),
      ...(unit == null ? [] : [svg("circle", { cx: X(t.before[unit]), cy: Y(t.after[unit]), r: 5.5 })]));
  }

  // ---------- mouse e toque ----------
  const local = (e) => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left - view.x) / view.k, (e.clientY - r.top - view.y) / view.k]; };
  function hit(e) {
    if (!data || !cols[0]?.x) return null;
    if (carded()) {
      const box = canvas.getBoundingClientRect(), mx = e.clientX - box.left, my = e.clientY - box.top;
      const c = cols.find(({ card: k }) => k && mx > k.x && mx < k.x + k.w && my > k.y && my < k.y + k.h);
      if (c) return { id: c.id, unit: null };
    }
    if (scene) {
      const box = canvas.getBoundingClientRect(), mx = e.clientX - box.left, my = e.clientY - box.top;
      let best = null, d = 8, near = 0;
      for (const c of cols) for (let i = 0; i < c.n; i++) {
        const [x, y, s] = project(c.x[i], c.y[i], c.z[i]), q = Math.hypot(x - mx, y - my) - c.r * s;
        if (q < 0 ? d >= 0 || s > near : q < d) { d = q; near = s; best = { id: c.id, unit: i }; } // dentro de dois, vale o da frente
      }
      return best;
    }
    const [x, y] = local(e);
    let best = null, d = Infinity;
    for (const c of cols) for (let i = 0; i < c.n; i++) {
      const q = Math.hypot(c.x[i] - x, c.y[i] - y) - c.r;
      if (q < d) { d = q; best = { id: c.id, unit: i }; }
    }
    return d * view.k < 8 ? best : null;
  }
  const same = (a, b) => a?.id === b?.id && a?.unit === b?.unit;
  function aim(n) { if (!same(n, hover)) { hover = n; draw(); } }
  // Quem move a câmera é só a pessoa: a rede gira no lugar, sem mudar de tamanho.
  const fingers = new Map();
  const grab = (e) => { drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, cam: { ...cam }, pan: e.shiftKey || e.button === 2 || layout() !== "space", moved: false }; };
  const spread = () => { const [a, b] = [...fingers.values()]; return { d: Math.max(20, Math.hypot(a.x - b.x, a.y - b.y)), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; };
  canvas.addEventListener("contextmenu", (e) => { if (layout() === "space") e.preventDefault(); }); // o botão direito desloca
  canvas.addEventListener("pointerdown", (e) => {
    glide = null; fingers.set(e.pointerId, { x: e.offsetX, y: e.offsetY }); canvas.setPointerCapture(e.pointerId);
    if (fingers.size === 1) grab(e); else if (drag) drag.moved = true;
  });
  canvas.addEventListener("pointermove", (e) => {
    if (fingers.size === 2 && fingers.has(e.pointerId)) { // dois dedos: aproximam e deslocam
      const a = spread(); fingers.set(e.pointerId, { x: e.offsetX, y: e.offsetY }); const b = spread();
      view = zoom(b.d / a.d, b.x, b.y); view.x += b.x - a.x; view.y += b.y - a.y; hideTip(); draw(scene ? 1 : 2);
      return;
    }
    if (fingers.has(e.pointerId)) fingers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (drag.moved || Math.hypot(dx, dy) > 4) {
        drag.moved = true; canvas.classList.add("dragging"); unframe();
        if (drag.pan) { view.x = drag.vx + dx; view.y = drag.vy + dy; }
        else cam = { yaw: drag.cam.yaw + dx * .006, pitch: Math.max(-.5, Math.min(1.35, drag.cam.pitch + dy * .005)) };
        hideTip(); draw(scene ? 1 : 2);
      }
      return;
    }
    const n = hit(e);
    canvas.style.cursor = n ? "pointer" : "";
    if (e.pointerType === "mouse") aim(n);
    if (!n || n.unit == null) return hideTip();
    const c = byId.get(n.id);
    showTip(e, num(c.values?.[n.unit]), `${label(c)}, ${unitText(c, n.unit)}${isOff(c, n.unit) ? ", desligado pelo dropout" : ""}`);
  });
  const release = (e, click) => {
    fingers.delete(e.pointerId);
    if (click && drag && !drag.moved && !fingers.size) setFocus(hit(e));
    drag = null;
    if (fingers.size === 1) { // sobrou um dedo: ele volta a girar, sem salto
      const [p] = fingers.values(), box = canvas.getBoundingClientRect();
      grab({ clientX: p.x + box.x, clientY: p.y + box.y }); drag.moved = true;
    } else canvas.classList.remove("dragging");
  };
  canvas.addEventListener("pointerup", (e) => release(e, true));
  canvas.addEventListener("pointercancel", (e) => release(e, false));
  canvas.addEventListener("pointerleave", () => { hideTip(); aim(null); });
  function unframe() { if (framed) { framed = false; cardsButton(); } }
  function zoom(f, x = canvas.clientWidth / 2, y = canvas.clientHeight / 2) {
    unframe();
    const k = Math.max(.1, Math.min(20, view.k * f)), r = k / view.k;
    return { k, x: x - (x - view.x) * r, y: y - (y - view.y) * r };
  }
  function travel(to, ms = 380) { if (reduced.matches) view = to; else glide = { from: view, to, start: performance.now(), ms }; draw(); }
  canvas.addEventListener("wheel", (e) => { // a roda aproxima o desenho; a página não rola junto
    e.preventDefault(); glide = null;
    view = zoom(Math.exp(-Math.max(-240, Math.min(240, e.deltaY * (e.deltaMode ? 33 : 1))) / (e.ctrlKey ? 120 : 420)), e.offsetX, e.offsetY); draw(scene ? 1 : 2);
  }, { passive: false });
  $("web-in").onclick = () => travel(zoom(1.4));
  $("web-out").onclick = () => travel(zoom(1 / 1.4));
  // Mostra a rede inteira. Redes muito fundas ficam menores.
  function home() {
    framed = true; cardsButton();
    if (layout() === "space") {
      return fitSpace(HOME, canvas.clientWidth);
    }
    const W = canvas.clientWidth, H = canvas.clientHeight, depth = Math.max(0, ...cols.map((c) => c.depth)) + 1;
    const narrow = layout() === "columns" && W < 640, k = layout() === "columns" ? Math.min(1, (W - (narrow ? 22 : 0)) / (depth * Math.max(STEP, W / depth))) : 1;
    return { k, x: 0, y: narrow ? Math.max(H * (1 - k) - 8, 0) : (H * (1 - k)) / 2 }; // no celular, o espaço de cima fica para os nomes
  }
  function cardsButton() { $("web-cards").setAttribute("aria-pressed", cardsOn && (framed || canvas.clientWidth < NARROW)); }
  $("web-cards").onclick = () => { cardsOn = $("web-cards").getAttribute("aria-pressed") !== "true"; size = ""; draw(); };
  $("web-fit").onclick = () => { if (layout() === "space") cam = { ...HOME }; travel(home()); };
  const stage = canvas.parentElement;
  $("web-full").hidden = !stage.requestFullscreen;
  $("web-full").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : stage.requestFullscreen());
  document.addEventListener("fullscreenchange", () => { $("web-full").textContent = document.fullscreenElement ? "Sair da tela cheia" : "Tela cheia"; });
  for (const id of ["web-layout", "web-measure"]) for (const b of $(id).children) b.onclick = () => {
    for (const o of $(id).children) o.setAttribute("aria-pressed", o === b);
    if (id === "web-measure") renderFocus(); else if (!scene) travel(home());
    draw();
  };
  $("web-count").oninput = () => draw();
  function typed() {
    const c = byId.get($("web-column").value), raw = $("web-unit").value;
    if (!c) return setFocus(null);
    if (raw === "") return setFocus({ id: c.id, unit: null });
    let unit = +raw;
    if (c.index) unit = c.index.reduce((b, v, i) => (Math.abs(v - unit) < Math.abs(c.index[b] - unit) ? i : b), 0); // o mais próximo mostrado
    setFocus({ id: c.id, unit: Math.max(0, Math.min(c.n - 1, Math.round(unit) || 0)) });
  }
  $("web-column").onchange = () => { $("web-unit").value = ""; typed(); };
  $("web-unit").onchange = typed;
  new ResizeObserver(() => draw()).observe(canvas);

  return {
    draw: () => draw(), flow, fast: () => !!scene && visible,
    show(on) { visible = on; renderFocus(); if (on) draw(); },
    reveal(node) { const id = nodeCol.get(node); if (id) setFocus({ id, unit: null }, true); },
    release() { if (focus) setFocus(null); },
    clear(text) { data = null; graph = ""; message = text; focus = hover = null; renderFocus(); $("web-off").hidden = true; $("web-note").textContent = ""; draw(); },
    update(d, gid, prediction) {
      if (!d) return this.clear("A teia não está disponível para este modelo.");
      data = d;
      const old = byId, labels = d.labels;
      cols = d.columns; byId = new Map(cols.map((c) => [c.id, c])); nodeCol = new Map(cols.flatMap((c) => c.nodes.map((n) => [n, c.id])));
      for (const c of cols) {
        c.n = c.index ? c.index.length : c.count;
        c.max = c.values?.reduce((a, v) => Math.max(a, Math.abs(v)), 0) || 1;
        if (labels && c.nodes.includes("output") && c.n === labels.length) c.names = labels;
        else if (c.tags && c.nodes.includes("output") && c.n > 1 && c.n <= 30) c.names = c.tags; // grupos
        if (c.nodes.includes("output") && c.n === 1 && prediction) c.names = [prediction.limits ? `${prediction.name} ${prediction.value.toFixed(1).replace(".", ",")}` : prediction[0][0]]; // um número ou uma saída binária
        if (d.inputs && c.type === "Entrada" && c.n === d.inputs.length) c.tags = d.inputs;
        if (c.rows && d.inputs?.length === c.rows.n) c.leads = d.inputs;
        if (c.wave || c.leads) c.images ??= true; // a onda ocupa uma placa, como um mapa
        if (c.images) c.pics = true;
        c.off = new Set(Array.from({ length: c.n }, (_, i) => i).filter((i) => c.steps.some((t) => t.off?.[i] > .999)));
        const o = old.get(c.id); // a posição só muda quando o grafo muda
        if (o && gid === graph) for (const k of ["x", "y", "z", "r", "cx", "cy", "ring", "wide", "per", "morph", "on", "was", "lift", "card"]) c[k] = o[k];
        c.level = c.values?.map((v) => (v ?? 0) / c.max);
        c.before = o?.level?.length === c.n ? o.level : null;
      }
      $("web-off").hidden = !cols.some((c) => c.off.size);
      valueStart = performance.now();
      for (const l of d.links) if (l.w) l.max = Object.fromEntries(["w", "s"].map((k) => [k, l[k].reduce((a, v) => Math.max(a, Math.abs(v)), 0)]));
      if (gid !== graph) {
        graph = gid;
        $("web-column").replaceChildren(h("option", { value: "", textContent: "rede inteira" }), ...cols.map((c) => h("option", { value: c.id, textContent: label(c) })));
        if (focus && !(byId.get(focus.id)?.n > (focus.unit ?? 0))) focus = null;
        hover = null;
        $("web-column").value = focus?.id ?? "";
        if (focus?.unit == null) $("web-unit").value = "";
      }
      renderFocus(); draw();
    },
  };
}
