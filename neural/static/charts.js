// Peças de desenho: elementos, mapas de cor, histogramas e linhas.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== "list") el[k] = v;
    else el.setAttribute(k, v);
  }
  el.append(...children.filter((c) => c != null));
  return el;
}

export function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...children);
  return el;
}

export function num(v) {
  if (v == null) return "–";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a < 1e-3 || a >= 1e6) return v.toExponential(1).replace(".", ",");
  return v.toLocaleString("pt-BR", { maximumFractionDigits: a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 4 });
}
export const int = (v) => Math.round(v).toLocaleString("pt-BR");
export const ms = (v) => (v == null ? "–" : v > 0 && v < .01 ? "<0,01 ms" : `${v < 1 ? v.toLocaleString("pt-BR", { maximumFractionDigits: 2 }) : num(v)} ms`);
export function bytes(v) {
  for (const u of ["B", "KB", "MB", "GB"]) {
    if (v < 1024 || u === "GB") return `${num(v)} ${u}`;
    v /= 1024;
  }
}

// ---------- dica ----------
const tip = document.getElementById("tip");
export function showTip(e, value, label) {
  tip.replaceChildren(h("b", { textContent: value }), label);
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(4, Math.min(e.clientX + 12, innerWidth - r.width - 8))}px`;
  tip.style.top = `${e.clientY - r.height - 10 < 4 ? e.clientY + 16 : e.clientY - r.height - 10}px`;
}
export const hideTip = () => { tip.hidden = true; };

// ---------- cores ----------
const root = document.documentElement, themed = [];
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
function ramp(stops) {
  const c = stops.map(rgb), out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const p = (i / 255) * (c.length - 1), k = Math.min(Math.floor(p), c.length - 2);
    for (let j = 0; j < 3; j++) out[i * 3 + j] = c[k][j] + (c[k + 1][j] - c[k][j]) * (p - k);
  }
  return out;
}
let luts;
function setLuts() {
  luts = root.dataset.theme === "dark"
    ? { seq: ramp(["#22272c", "#0f4a96", "#338ced", "#cce3fd"]), div: ramp(["#ffb3b3", "#dc3c3d", "#383d42", "#338ced", "#cce3fd"]) }
    : { seq: ramp(["#eef4fb", "#9dc8f7", "#257de0", "#0e3d7e"]), div: ramp(["#7e1415", "#ec4647", "#e4e6e8", "#338ced", "#0e3d7e"]) };
}
setLuts();
export function onTheme(fn) { themed.push(fn); }
function setTheme(name) { root.dataset.theme = name; setLuts(); themed.forEach((fn) => fn()); }
export function toggleTheme() {
  const name = root.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.neuralTheme = name; } catch { /* sem armazenamento, vale só nesta visita */ }
  setTheme(name);
}

// Cor de um valor entre -1 e 1.
export function divColor(v) {
  const i = Math.round((Math.max(-1, Math.min(1, v)) + 1) * 127.5) * 3;
  return `rgb(${luts.div[i]},${luts.div[i + 1]},${luts.div[i + 2]})`;
}

// Cor de um valor entre 0 e 1, do fraco ao forte.
export function seqColor(v) {
  const i = Math.round(Math.max(0, Math.min(1, v)) * 255) * 3;
  return `rgb(${luts.seq[i]},${luts.seq[i + 1]},${luts.seq[i + 2]})`;
}

const cache = new WeakMap();
function pixels(m) {
  if (!cache.has(m)) cache.set(m, Uint8Array.from(atob(m.data), (c) => c.charCodeAt(0)));
  return cache.get(m);
}
// Mapas como números de -1 a 1, para a placa de vídeo.
export function signed(m) {
  const px = pixels(m), out = new Float32Array(m.w * m.h * m.n);
  for (let i = 0; i < Math.min(out.length, m.count); i++) out[i] = m.lo < 0 ? px[i] / 127.5 - 1 : px[i] / 255;
  return out;
}
// Onda de cada canal como imagem: a altura e a cor são o valor real.
const SIDE = 96;
export const WAVE_SHOWN = 80; // amostras no quadro; mais que isso vira um borrão
export function waveValues(m, k) {
  const px = pixels(m);
  return Array.from({ length: m.w }, (_, i) => m.lo + (px[k * m.w + i] / 255) * (m.hi - m.lo));
}
// Escala comum da camada. Um pico isolado sai do quadro, para o resto continuar visível.
function waveTop(m) {
  const px = pixels(m), count = new Uint32Array(256);
  for (const p of px) count[p]++;
  const v = Array.from(count, (n, p) => [Math.abs(m.lo + (p / 255) * (m.hi - m.lo)), n]).filter(([, n]) => n).sort((a, b) => a[0] - b[0]);
  let left = Math.floor(px.length * .985);
  return v.find(([, n]) => (left -= n) < 0)?.[0] || v.at(-1)?.[0] || 1;
}
const shownPoints = (m, many) => Math.min(m.w, many ? WAVE_SHOWN / 2 : WAVE_SHOWN);
// Ondas como números de -1 a 1, uma linha por canal. A placa de vídeo desenha o traço, nítido em qualquer zoom.
export function waveData(m, many = m.n > 30) {
  const px = pixels(m), w = shownPoints(m, many), top = waveTop(m), widths = [w];
  while (widths.length < 5) widths.push(Math.ceil(widths.at(-1) / 2)); // versões mais lisas, lado a lado
  const wide = widths.reduce((a, b) => a + b), data = new Float32Array(wide * m.n);
  for (let k = 0; k < m.n; k++) for (let i = 0; i < w; i++) data[k * wide + i] = clip((m.lo + (px[k * m.w + i] / 255) * (m.hi - m.lo)) / top);
  for (let k = 0; k < m.n; k++) for (let l = 1, from = k * wide; l < widths.length; from += widths[l - 1], l++) {
    const n = widths[l - 1];
    for (let i = 0; i < widths[l]; i++) data[from + n + i] = (data[from + 2 * i] + data[from + Math.min(n - 1, 2 * i + 1)]) / 2;
  }
  return { data, w, wide, h: m.n, many };
}
const clip = (v) => Math.max(-1, Math.min(1, v));
export function waveImages(m) {
  const out = { n: m.n, w: SIDE, h: SIDE, count: m.n * SIDE * SIDE, lo: -1, hi: 1 }, px = new Uint8Array(out.count).fill(128);
  const top = waveTop(m), small = m.n > 30, wide = small ? 4.2 : 2.4, last = shownPoints(m, small) - 1, pad = 7, mid = (SIDE - 1) / 2;
  for (let k = 0; k < m.n; k++) {
    const v = waveValues(m, k), at = (x) => { const t = Math.max(0, Math.min(1, (x - pad) / (SIDE - 1 - 2 * pad))) * last, i = Math.min(last - 1, Math.floor(t)); return clip((v[i] + (v[i + 1] - v[i]) * (t - i)) / top); };
    for (let x = pad; x < SIDE - pad; x++) {
      const a = at(x - .5), b = at(x + .5), y0 = mid - Math.max(a, b) * (mid - pad), y1 = mid - Math.min(a, b) * (mid - pad), value = (a + b) / 2;
      const tone = 127 * (.68 + .32 * Math.abs(value)) * (value < 0 ? -1 : 1);
      for (let y = Math.floor(y0 - wide); y <= Math.ceil(y1 + wide); y++) {
        const cover = Math.max(0, Math.min(1, wide - Math.max(y0 - y, y - y1, 0)));
        px[(k * SIDE + y) * SIDE + x] = Math.round(128 + tone * cover);
      }
    }
  }
  cache.set(out, px);
  return out;
}
// Traçado de EEG: uma linha por eletrodo, todas em uma só imagem.
export function tracingImage(m) {
  const side = 512, out = { n: 1, w: side, h: side, count: side * side, lo: -1, hi: 1 }, px = new Uint8Array(out.count).fill(128);
  const left = 70, right = side - 14, row = (side - 24) / m.n, top = waveTop(m), wide = 3, last = shownPoints(m, false) - 1;
  for (let k = 0; k < m.n; k++) {
    const v = waveValues(m, k), mid = 12 + (k + .5) * row, at = (x) => { const t = Math.max(0, Math.min(1, (x - left) / (right - left))) * last, i = Math.min(last - 1, Math.floor(t)); return clip((v[i] + (v[i + 1] - v[i]) * (t - i)) / top); };
    for (let x = left; x < right; x++) {
      const a = at(x - .5), b = at(x + .5), y0 = mid - Math.max(a, b) * row * .62, y1 = mid - Math.min(a, b) * row * .62, value = (a + b) / 2;
      const tone = 127 * (.68 + .32 * Math.abs(value)) * (value < 0 ? -1 : 1);
      for (let y = Math.max(0, Math.floor(y0 - wide)); y <= Math.min(side - 1, Math.ceil(y1 + wide)); y++) {
        const cover = Math.max(0, Math.min(1, wide - Math.max(y0 - y, y - y1, 0)));
        if (cover) px[y * side + x] = Math.round(128 + tone * cover);
      }
    }
  }
  cache.set(out, px);
  return out;
}
export function paint(canvas, m, k = 0) {
  const px = pixels(m), lut = m.lo < 0 ? luts.div : luts.seq, size = m.w * m.h;
  if (canvas.width !== m.w || canvas.height !== m.h) { canvas.width = m.w; canvas.height = m.h; }
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(m.w, m.h);
  for (let i = 0; i < size; i++) {
    const at = k * size + i, v = px[at] * 3;
    if (at >= m.count) break;
    img.data[i * 4] = lut[v]; img.data[i * 4 + 1] = lut[v + 1]; img.data[i * 4 + 2] = lut[v + 2]; img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

const LABEL = {
  channels: (m) => `${m.n} de ${m.total} canais`,
  filters: (m) => `${m.n} de ${m.total} filtros, no canal de entrada 0`,
  attention: (m) => `${m.n} de ${m.total} cabeças. Linha: quem olha. Coluna: para onde olha.`,
  matrix: (m) => `Matriz, ${m.h}×${m.w} posições mostradas`,
  vector: (m) => `${int(m.count)} de ${int(m.total)} valores`,
};

// Grade de mapas. Atualiza os canvas existentes para não perder o foco nem piscar.
export function mapsView() {
  const grid = h("div", { className: "maps" }), note = h("span", { className: "muted" });
  const lo = h("span"), hi = h("span"), bar = h("canvas", { width: 256, height: 1 });
  const el = h("div", {}, grid, h("div", { className: "scale" }, lo, bar, hi, note));
  let shape = "";
  const view = { el, map: null, update(m) {
    el.hidden = !m;
    if (!m) return;
    view.map = m;
    const key = [m.kind, m.n, m.w, m.h].join();
    if (key !== shape) {
      shape = key;
      const wide = m.w / m.h;
      const cols = m.n === 1 ? 1 : wide > 4 ? 1 : Math.min(m.n, 8);
      grid.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
      grid.style.maxWidth = m.n === 1 && wide <= 4 ? `${Math.min(300, 300 * Math.max(wide, .4))}px` : `${cols * 110}px`;
      if (cols === 1 && wide > 4) grid.style.maxWidth = "440px";
      grid.replaceChildren(...Array.from({ length: m.n }, (_, k) => {
        const c = h("canvas", { className: "map" });
        c.style.aspectRatio = wide > 4 ? `${Math.min(wide, 20)}` : `${m.w} / ${m.h}`;
        c.addEventListener("pointermove", (e) => {
          const cur = view.map, r = c.getBoundingClientRect();
          const x = Math.min(cur.w - 1, Math.max(0, Math.floor((e.offsetX / r.width) * cur.w)));
          const y = Math.min(cur.h - 1, Math.max(0, Math.floor((e.offsetY / r.height) * cur.h)));
          const at = k * cur.w * cur.h + y * cur.w + x;
          if (at >= cur.count) return hideTip();
          const v = cur.lo + (pixels(cur)[at] / 255) * (cur.hi - cur.lo);
          const what = { channels: `Canal ${k}, `, filters: `Filtro ${k}, `, attention: `Cabeça ${k}, ` }[cur.kind] ?? "";
          showTip(e, `≈ ${num(v)}`, cur.kind === "vector" ? `Posição ${y * cur.w + x}` : `${what}linha ${y}, coluna ${x}`);
        });
        c.addEventListener("pointerleave", hideTip);
        return c;
      }));
    }
    [...grid.children].forEach((c, k) => paint(c, m, k));
    lo.textContent = num(m.lo); hi.textContent = num(m.hi);
    note.textContent = LABEL[m.kind](m);
    const lut = m.lo < 0 ? luts.div : luts.seq, ctx = bar.getContext("2d"), img = ctx.createImageData(256, 1);
    for (let i = 0; i < 256; i++) img.data.set([lut[i * 3], lut[i * 3 + 1], lut[i * 3 + 2], 255], i * 4);
    ctx.putImageData(img, 0, 0);
  } };
  return view;
}

export function histogram() {
  const W = 210, H = 84, svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H + 18}`, role: "img" });
  const el = h("div", { className: "hist" }, h("span", { className: "muted", textContent: "Distribuição dos valores" }), svg);
  return { el, update(d) {
    el.hidden = !d;
    if (!d) return;
    const max = Math.max(...d.counts), step = W / d.counts.length, total = d.counts.reduce((a, b) => a + b, 0);
    svg.setAttribute("aria-label", `Histograma de ${num(d.lo)} a ${num(d.hi)}`);
    svg.replaceChildren(...d.counts.map((c, i) => {
      const y = c ? Math.max(1.5, (c / max) * (H - 6)) : 0, a = d.lo + ((d.hi - d.lo) * i) / d.counts.length;
      const b = d.lo + ((d.hi - d.lo) * (i + 1)) / d.counts.length;
      const g = s("g", {}, s("rect", { class: "hit", x: i * step, y: 0, width: step, height: H }),
        s("rect", { class: "bar", x: i * step + .75, y: H - y, width: step - 1.5, height: y, rx: Math.min(1.5, y / 2) }));
      g.addEventListener("pointermove", (e) => showTip(e, `${num((c / total) * 100)}%`, `De ${num(a)} a ${num(b)}`));
      g.addEventListener("pointerleave", hideTip);
      return g;
    }), s("line", { class: "axis", x1: 0, x2: W, y1: H + .5, y2: H + .5 }));
    const lo = s("text", { x: 0, y: H + 14 }), hi = s("text", { x: W, y: H + 14, "text-anchor": "end" });
    lo.textContent = num(d.lo); hi.textContent = num(d.hi);
    svg.append(lo, hi);
  } };
}

function ticks(lo, hi) {
  const raw = (hi - lo) / 3, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((v) => v >= raw), out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  // As casas decimais seguem o intervalo, para que dois rótulos nunca fiquem iguais.
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const text = (v) => (v && (hi < 1e-3 || Math.abs(v) >= 1e6) ? num(v) : v.toLocaleString("pt-BR", { minimumFractionDigits: Math.min(digits, 6), maximumFractionDigits: Math.min(digits, 6) }));
  return out.map((v) => [v, text(v)]);
}

// Linha com uma série. `points`: [[passo, valor]].
export function lineChart(name) {
  const last = h("b"), note = h("span", { className: "muted" });
  const svg = s("svg", { class: "chart", role: "img", "aria-label": name });
  const el = h("div", { className: "chart-block" },
    h("div", { className: "chart-head" }, h("h3", { textContent: name }), last), svg, note);
  let pts = [], geo = null;
  const cross = s("line", { class: "cross", visibility: "hidden" }), dot = s("circle", { class: "dot", r: 5, visibility: "hidden" });
  svg.addEventListener("pointermove", (e) => {
    if (!geo || !pts.length) return;
    const r = svg.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * geo.W;
    const p = pts.reduce((a, b) => (Math.abs(geo.x(b[0]) - x) < Math.abs(geo.x(a[0]) - x) ? b : a));
    for (const [k, v] of [["x1", geo.x(p[0])], ["x2", geo.x(p[0])], ["y1", 4], ["y2", geo.H], ["visibility", "visible"]]) cross.setAttribute(k, v);
    dot.setAttribute("cx", geo.x(p[0])); dot.setAttribute("cy", geo.y(p[1])); dot.setAttribute("visibility", "visible");
    showTip(e, num(p[1]), `${name}, passo ${int(p[0])}`);
  });
  svg.addEventListener("pointerleave", () => { hideTip(); for (const m of [cross, dot]) m.setAttribute("visibility", "hidden"); });
  const thin = (list) => { // até 300 pontos: cada um é a média de um trecho
    const size = Math.ceil(list.length / 300);
    return size <= 1 ? list : Array.from({ length: Math.ceil(list.length / size) }, (_, i) => {
      const part = list.slice(i * size, (i + 1) * size);
      return [part.at(-1)[0], part.reduce((a, p) => a + p[1], 0) / part.length];
    });
  };
  // ghost: { points, label }, a curva de um treino anterior, para comparar.
  return { el, update(all, ghost) {
    const valid = all.filter((p) => p[1] != null), old = thin((ghost?.points ?? []).filter((p) => p[1] != null));
    last.textContent = all.length ? (all.at(-1)[1] == null ? "NaN" : num(all.at(-1)[1])) : "–";
    if (!valid.length) return;
    const size = Math.ceil(valid.length / 300);
    pts = thin(valid);
    note.textContent = [old.length ? `Linha cinza: ${ghost.label}.` : "", size > 1 ? `Cada ponto é a média de ${size} valores.` : ""].filter(Boolean).join(" ");
    const every = [...pts, ...old];
    const W = Math.max(160, svg.clientWidth || 300), H = 104, L = 44;
    let lo = Math.min(...every.map((p) => p[1])), hi = Math.max(...every.map((p) => p[1]));
    if (lo >= 0 && lo < hi * .6) lo = 0;
    if (lo === hi) { const d = Math.abs(lo) * .1 || 1; lo -= d; hi += d; }
    const x0 = Math.min(...every.map((p) => p[0])), x1 = Math.max(...every.map((p) => p[0]));
    geo = { W, H, x: (v) => L + (x1 > x0 ? (v - x0) / (x1 - x0) : 1) * (W - L - 8), y: (v) => H - ((v - lo) / (hi - lo)) * (H - 8) };
    svg.setAttribute("viewBox", `0 0 ${W} ${H + 18}`);
    svg.style.height = `${H + 18}px`;
    const nodes = [];
    for (const [t, label] of ticks(lo, hi)) {
      const txt = s("text", { x: L - 6, y: geo.y(t) + 4, "text-anchor": "end" });
      txt.textContent = label;
      nodes.push(s("line", { class: "grid", x1: L, x2: W, y1: geo.y(t), y2: geo.y(t) }), txt);
    }
    const a = s("text", { x: L, y: H + 15 }), b = s("text", { x: W - 8, y: H + 15, "text-anchor": "end" });
    a.textContent = x1 > x0 ? `passo ${int(x0)}` : ""; b.textContent = int(x1);
    const end = pts.at(-1);
    const line = (list) => list.map((p, i) => `${i ? "L" : "M"}${geo.x(p[0]).toFixed(1)} ${geo.y(p[1]).toFixed(1)}`).join(""), d = line(pts);
    svg.replaceChildren(...nodes, a, b,
      ...(old.length ? [s("path", { class: "ghost", d: line(old) })] : []),
      s("path", { class: "area", d: `${d}V${H}H${geo.x(pts[0][0]).toFixed(1)}Z` }), s("path", { class: "line", d }),
      s("circle", { class: "dot", r: 5, cx: geo.x(end[0]), cy: geo.y(end[1]) }), cross, dot);
  } };
}
