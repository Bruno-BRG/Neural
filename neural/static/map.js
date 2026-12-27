// Aba "Mapa" dos modelos clássicos: regiões de decisão, acertos, importância e o porquê da resposta.
import { divider } from "./layout.js";
import { h, hideTip, int, num, s, seqColor, showTip } from "./charts.js";

// Cores das classes, em ordem fixa, uma lista para cada tema. A nona classe em diante fica cinza.
const HUES = {
  light: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  dark: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const hue = (i) => (HUES[document.documentElement.dataset.theme === "dark" ? "dark" : "light"][i] ?? css("--axis"));
const percent = (v) => `${num(+(v * 100).toFixed(1))}%`;
const SHARE = /^(acertos|F1|diferentes)/; // notas que são partes de um todo

// A mesma escala de cor vale para o fundo e para os pontos.
const range = (m) => {
  const v = [...(m.heat ?? []), ...(m.points.tag ?? []), ...(m.test?.tag ?? [])].filter((x) => x != null);
  return [Math.min(...v), Math.max(...v)];
};

export function createMap(box) {
  const canvas = h("canvas", { role: "img" }), keys = h("div", { className: "map-keys" }), title = h("h2"), cut = h("p", { className: "muted" });
  const sizer = divider("map");
  const plot = h("div", { className: "map-plot" }, h("div", { className: "panel-head" }, title), h("div", { className: "map-stage" }, canvas), sizer, keys, cut);
  const score = h("div"), why = h("div"), weight = h("div"), side = h("div", { className: "map-side" }, score, why, weight);
  box.replaceChildren(plot, side);
  let data = null, dots = [], on = false;

  function draw() {
    if (!on || !data) return;
    const m = data.map ?? data.curve, W = canvas.clientWidth, H = canvas.clientHeight, dpr = devicePixelRatio || 1;
    if (!m || !W || !H) return;
    canvas.width = W * dpr; canvas.height = H * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr); ctx.font = '12px "Hanken Grotesk", system-ui, sans-serif';
    dots = [];
    if (data.map) drawMap(ctx, m, W, H); else drawCurve(ctx, m, W, H);
  }
  const L = 14, B = 26;
  function frame(ctx, W, H, [name, other]) {
    ctx.fillStyle = css("--ink-2"); ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
    ctx.fillText(name, L + 8 + (W - L - 8) / 2, H - 6);
    ctx.save(); ctx.translate(11, (H - B) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(other, 0, 0); ctx.restore();
  }
  function dot(ctx, x, y, r, fill, label, value) {
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = fill; ctx.fill();
    ctx.lineWidth = 1.5; ctx.strokeStyle = css("--surface"); ctx.stroke();
    dots.push({ x, y, label, value });
  }
  function star(ctx, x, y) { // a amostra atual
    ctx.beginPath();
    for (let i = 0; i < 10; i++) { const r = i % 2 ? 5 : 12, a = -Math.PI / 2 + (i * Math.PI) / 5; ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a)); }
    ctx.closePath(); ctx.fillStyle = css("--ink"); ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = css("--surface"); ctx.stroke();
  }
  function drawMap(ctx, m, W, H) {
    const left = L + 8, [[x0, y0], [x1, y1]] = m.box, X = (v) => left + ((v - x0) / (x1 - x0)) * (W - left), Y = (v) => (H - B) * (1 - (v - y0) / (y1 - y0));
    ctx.save(); ctx.beginPath(); ctx.roundRect(left, 0, W - left, H - B, 8); ctx.clip();
    ctx.fillStyle = css("--raised"); ctx.fillRect(left, 0, W, H);
    const [lo, hi] = m.names ? [0, 1] : range(m), heat = (v) => seqColor(hi > lo ? .12 + .88 * (v - lo) / (hi - lo) : .5);
    if (m.grid) {
      const [gw, gh] = m.grid, cw = (W - left) / (gw - 1), ch = (H - B) / (gh - 1); // cada célula fica em volta do ponto calculado
      for (let r = 0; r < gh; r++) for (let c = 0; c < gw; c++) {
        const i = r * gw + c;
        if (m.cells) { if (m.cells[i] < 0) continue; ctx.globalAlpha = m.sure ? .08 + .42 * Math.max(0, (m.sure[i] - .3) / .7) : .3; ctx.fillStyle = hue(m.cells[i]); }
        else { if (m.heat[i] == null) continue; ctx.globalAlpha = .6; ctx.fillStyle = heat(m.heat[i]); }
        const x = Math.round(left + (c - .5) * cw), y = Math.round((r - .5) * ch);
        ctx.fillRect(x, y, Math.round(left + (c + .5) * cw) - x, Math.round((r + .5) * ch) - y);
      }
      ctx.globalAlpha = 1;
      if (m.cells) { // a fronteira entre duas regiões
        ctx.beginPath();
        for (let r = 0; r < gh; r++) for (let c = 0; c < gw; c++) {
          const v = m.cells[r * gw + c], x = Math.round(left + (c + .5) * cw), y = Math.round((r + .5) * ch);
          if (c + 1 < gw && m.cells[r * gw + c + 1] !== v) { ctx.moveTo(x, y - ch); ctx.lineTo(x, y); }
          if (r + 1 < gh && m.cells[(r + 1) * gw + c] !== v) { ctx.moveTo(x - cw, y); ctx.lineTo(x, y); }
        }
        ctx.lineWidth = 1.5; ctx.strokeStyle = css("--ink-2"); ctx.stroke();
      }
    }
    if (data.near && data.sample) {
      ctx.beginPath();
      for (const [x, y] of data.near) { ctx.moveTo(X(data.sample[0]), Y(data.sample[1])); ctx.lineTo(X(x), Y(y)); }
      ctx.lineWidth = 1.5; ctx.strokeStyle = css("--ink"); ctx.stroke();
    }
    const points = (set, r, where) => set.x.forEach((v, i) => {
      if (v == null || set.y[i] == null) return;
      const tag = set.tag?.[i], x = X(v), y = Y(set.y[i]);
      const fill = tag == null ? css("--ink-2") : m.names ? hue(tag) : heat(tag);
      dot(ctx, x, y, r, fill, where, tag == null ? "sem resposta" : m.names ? m.names[tag] : num(tag));
      if (where === "teste") { ctx.beginPath(); ctx.arc(x, y, 1.5, 0, 7); ctx.fillStyle = css("--surface"); ctx.fill(); }
    });
    points(m.points, 4.5, "treino");
    if (m.test) points(m.test, 5, "teste");
    ctx.lineWidth = 1.5; ctx.strokeStyle = css("--ink");
    for (const i of m.ring ?? []) { ctx.beginPath(); ctx.arc(X(m.points.x[i]), Y(m.points.y[i]), 7.5, 0, 7); ctx.stroke(); }
    ctx.lineWidth = 3;
    for (const [x, y] of m.centers ?? []) { const a = X(x), b = Y(y); ctx.beginPath(); ctx.moveTo(a - 8, b); ctx.lineTo(a + 8, b); ctx.moveTo(a, b - 8); ctx.lineTo(a, b + 8); ctx.stroke(); }
    if (data.sample?.[1] != null) star(ctx, X(data.sample[0]), Y(data.sample[1]));
    ctx.restore();
    frame(ctx, W, H, m.axes);
  }
  function drawCurve(ctx, m, W, H) {
    const left = L + 8, ys = [...m.y, ...m.points.map((p) => p[1])].filter((v) => v != null), a = Math.min(...ys), b = Math.max(...ys), pad = (b - a) * .08 || 1;
    const x0 = m.x[0], x1 = m.x.at(-1), X = (v) => left + ((v - x0) / (x1 - x0)) * (W - left), Y = (v) => (H - B) * (1 - (v - a + pad) / (b - a + 2 * pad));
    ctx.save(); ctx.beginPath(); ctx.roundRect(left, 0, W - left, H - B, 8); ctx.clip();
    ctx.fillStyle = css("--raised"); ctx.fillRect(left, 0, W, H);
    for (const [x, y] of m.points) if (x != null && y != null) dot(ctx, X(x), Y(y), 4, css("--axis"), "exemplo de treino", num(y));
    ctx.beginPath(); m.x.forEach((x, i) => { if (m.y[i] != null) ctx.lineTo(X(x), Y(m.y[i])); });
    ctx.lineWidth = 3; ctx.lineJoin = "round"; ctx.strokeStyle = hue(0); ctx.stroke();
    if (data.sample) {
      const at = m.x.reduce((k, v, i) => (Math.abs(v - data.sample[0]) < Math.abs(m.x[k] - data.sample[0]) ? i : k), 0);
      star(ctx, X(data.sample[0]), Y(m.y[at]));
    }
    ctx.restore(); frame(ctx, W, H, m.axes);
  }
  canvas.addEventListener("pointermove", (e) => {
    const near = dots.reduce((b, d) => { const r = Math.hypot(d.x - e.offsetX, d.y - e.offsetY); return r < b[0] ? [r, d] : b; }, [14, null])[1];
    if (near) showTip(e, near.value, near.label); else hideTip();
  });
  canvas.addEventListener("pointerleave", hideTip);

  const chip = (color, text, className = "") => { const i = h("i", { className }); if (color) i.style.background = color; return h("span", {}, i, text); };
  function renderKeys() {
    const m = data.map, names = m?.names;
    title.textContent = data.curve ? "Curva da resposta" : !m ? "Mapa" : m.grid ? (m.heat ? "Mapa da resposta" : "Regiões de decisão") : "Mapa dos exemplos";
    const extra = m?.names?.length > HUES.light.length;
    keys.replaceChildren(...(names ?? []).slice(0, HUES.light.length).map((n, i) => chip(hue(i), n)), ...(extra ? [chip(css("--axis"), "outras classes")] : []),
      ...(m?.test ? [chip("", "teste", "test")] : []), ...(m?.ring?.length ? [chip("", "vetor de suporte", "ring")] : []), ...(m?.centers ? [chip("", "centro", "plus")] : []),
      ...(data.near ? [chip("", "vizinho que vota", "line")] : []), ...(data.sample ? [chip("", "amostra atual", "star")] : []));
    if (m?.heat) { const v = range(m), i = h("i"); i.style.background = `linear-gradient(90deg, ${[.12, .4, .7, 1].map(seqColor)})`; keys.prepend(h("span", { className: "map-scale" }, num(v[0]), i, num(v[1]))); }
    cut.textContent = !m && !data.curve ? "Este modelo não tem um mapa: a entrada não é uma tabela de números."
      : m?.cut != null ? `O modelo tem mais de duas entradas. O mapa é um corte pelos dois eixos principais, que mostram ${percent(m.cut)} da variação dos dados. Um ponto pode parecer do lado errado.${m.fixed ? " As categorias ficam no valor mais comum." : ""}` : "";
    canvas.setAttribute("aria-label", `${title.textContent}. ${(names ?? []).join(", ")}`);
    canvas.parentElement.hidden = sizer.hidden = !m && !data.curve;
  }
  function bars(list, signed) {
    const top = Math.max(...list.map((r) => Math.abs(r.v))) || 1;
    return list.map((r) => {
      const bar = h("i"), part = Math.abs(r.v) / top;
      if (signed) { bar.style.left = `${r.v < 0 ? 50 - part * 50 : 50}%`; bar.style.width = `${part * 50}%`; bar.className = r.v < 0 ? "neg" : ""; } else bar.style.width = `${part * 100}%`;
      return h("div", { className: "cmp", title: r.name }, h("span", { textContent: r.name }), h("span", { className: `rail${signed ? " signed" : ""}` }, bar), h("span", { textContent: `${signed && r.v > 0 ? "+" : ""}${num(r.v)}` }));
    });
  }
  function renderSide() {
    const d = data.score, w = data.why;
    score.replaceChildren(...(d ? [h("h3", { textContent: "Notas" }),
      h("dl", { className: "stats" }, ...d.notes.map(([k, v]) => h("div", {}, h("dt", { textContent: k }), h("dd", { textContent: v == null ? "–" : SHARE.test(k) ? percent(v) : num(v) })))),
      d.table ? confusion(d) : d.pairs ? pairs(d) : null].filter(Boolean) : []));
    why.replaceChildren(...(w?.list.length ? [h("h3", { textContent: w.target ? `Por que ${w.target}?` : "Por que esta resposta?" }),
      h("p", { className: "muted", textContent: `Quanto a resposta muda se a entrada fica ${w.base}. Azul aumenta, vermelho diminui.` }),
      ...bars(w.list.map(([name, value, v]) => ({ name: value == null ? name : `${name} = ${typeof value === "string" ? value : num(value)}`, v })), true)] : []));
    weight.replaceChildren(...(data.importance?.length ? [h("h3", { textContent: "Importância das entradas" }),
      h("p", { className: "muted", textContent: "Quanto a resposta muda, em média, quando a entrada é embaralhada." }),
      ...bars(data.importance.map(([name, v]) => ({ name, v })))] : []));
  }
  // Linha: a classe certa. Coluna: a resposta do modelo.
  function confusion({ table, labels, set }) {
    const cell = (v, r, c) => {
      const all = table[r].reduce((a, b) => a + b, 0), part = all ? v / all : 0, td = h("td", { textContent: v ? int(v) : "" });
      td.style.background = v ? `color-mix(in srgb, ${r === c ? "var(--blue)" : "var(--neg)"} ${Math.round(12 + part * 60)}%, var(--surface))` : "";
      td.onpointermove = (e) => showTip(e, `${int(v)} (${percent(part)})`, `Certo: ${labels[r]}. Modelo: ${labels[c]}`); td.onpointerleave = hideTip;
      return td;
    };
    return h("div", { className: "confusion" }, h("p", { className: "muted", textContent: `Exemplos de ${set}. Linha: a classe certa. Coluna: a resposta do modelo.` }),
      h("div", {}, h("table", {}, h("thead", {}, h("tr", {}, h("td"), ...labels.map((l) => h("th", { scope: "col", textContent: l, title: l })))),
        h("tbody", {}, ...table.map((row, r) => h("tr", {}, h("th", { scope: "row", textContent: labels[r], title: labels[r] }), ...row.map((v, c) => cell(v, r, c))))))));
  }
  function pairs({ pairs: list, set }) {
    const S = 220, all = list.flat().filter((v) => v != null), lo = Math.min(...all), hi = Math.max(...all), at = (v) => 8 + ((v - lo) / (hi - lo || 1)) * (S - 16);
    const svg = s("svg", { class: "chart pairs", viewBox: `0 0 ${S} ${S}`, role: "img", "aria-label": "Valor certo e resposta do modelo" }, s("line", { class: "cross", x1: 8, y1: S - 8, x2: S - 8, y2: 8 }));
    for (const [a, b] of list) {
      if (a == null || b == null) continue;
      const c = s("circle", { cx: at(a), cy: S - at(b), r: 4 });
      c.addEventListener("pointermove", (e) => showTip(e, num(b), `resposta do modelo; o certo é ${num(a)}`)); c.addEventListener("pointerleave", hideTip);
      svg.append(c);
    }
    return h("div", {}, h("p", { className: "muted", textContent: `Exemplos de ${set}. Horizontal: o valor certo. Vertical: a resposta. Na linha, o modelo acerta.` }), svg);
  }
  new ResizeObserver(draw).observe(canvas.parentElement);
  return {
    show(v) { on = v; draw(); }, draw() { if (data) { renderKeys(); draw(); } },
    update(d) { data = d; if (!d) return; renderKeys(); renderSide(); draw(); },
  };
}
