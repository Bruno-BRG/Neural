// Teia: cada neurônio é um ponto; cada ligação é uma linha com o valor real.
import { divColor, h, hideTip, int, num, paint, showTip } from "./charts.js";

const $ = (id) => document.getElementById(id);
const KIND = {
  weight: "peso", conv: "soma do filtro", gate: "peso da entrada no estado candidato",
  value: "peso do caminho de valor da atenção", embedding: "valor da tabela", identity: "passagem direta",
};

export function createWeb() {
  const canvas = $("web-canvas"), ctx = canvas.getContext("2d");
  let data = null, graph = "", message = "", cols = [], byId = new Map(), nodeCol = new Map();
  let view = { x: 0, y: 0, k: 1 }, focus = null, active = null, backward = false, queued = false, size = "";

  const layout = () => $("web-layout").value;
  const measure = () => $("web-measure").value;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const unitName = (c, i) => int(c.index ? c.index[i] : i);
  const label = (c) => (c.type === "Entrada" || c.id === c.type ? c.type : `${c.type} ${c.id}`);

  // ---------- posições ----------
  function place(W, H) {
    const depth = Math.max(...cols.map((c) => c.depth)) + 1, rows = Array.from({ length: depth }, () => []);
    cols.forEach((c) => rows[c.depth].push(c));
    if (layout() === "radial") {
      const cx = W / 2, cy = H / 2, R = Math.min(W, H) / 2 - 24;
      rows.forEach((group, d) => {
        // A entrada fica no anel externo; a saída fica no centro.
        const r = R * (1 - (d / Math.max(1, depth - 1)) * .84), total = group.reduce((a, c) => a + c.n + 1, 0);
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
    const top = 44, room = H - top - 14, step = Math.max(130, W / depth);
    rows.forEach((group, d) => {
      const slot = room / group.length;
      group.forEach((c, g) => {
        const usable = slot - (group.length > 1 ? 34 : 6), wide = step * .5;
        // Camadas grandes viram um bloco com várias fileiras.
        let per = 1;
        while (per < c.n && (usable / Math.ceil(c.n / per)) < Math.min(c.n > 40 ? 40 : 15, wide / per)) per++;
        if (c.n === 784 && c.type === "Entrada") per = 28;
        const lines = Math.ceil(c.n / per), gap = Math.min(c.images ? 46 : 30, usable / lines, per > 1 ? wide / per : 46);
        c.r = Math.max(.8, Math.min(c.images ? 20 : 11, gap * .42)); c.ring = 0;
        const x0 = (d + .5) * step - ((per - 1) * gap) / 2, y0 = top + g * slot + (group.length > 1 ? 26 : 0) + (usable - (lines - 1) * gap) / 2;
        c.x = []; c.y = [];
        for (let i = 0; i < c.n; i++) { c.x.push(x0 + (i % per) * gap); c.y.push(y0 + Math.floor(i / per) * gap); }
        c.cx = (d + .5) * step; c.cy = group.length > 1 ? top + g * slot + 8 : 16;
      });
    });
  }

  function fit() { view = { x: 0, y: 0, k: 1 }; size = ""; draw(); }

  // ---------- desenho ----------
  function draw() { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; render(); }); } }
  function chosenLinks(link) {
    const m = link[measure()], n = link.a.length;
    if (focus && [link.from, link.to].includes(focus.id)) {
      const side = link.to === focus.id ? link.b : link.a, out = [];
      for (let i = 0; i < n; i++) if (side[i] === focus.unit) out.push(i);
      return out;
    }
    if (!m) return Array.from({ length: n }, (_, i) => i);
    link.order ??= {};
    link.order[measure()] ??= Array.from({ length: n }, (_, i) => i).sort((a, b) => Math.abs(m[b]) - Math.abs(m[a]));
    const p = $("web-count").value / 100;
    return link.order[measure()].slice(0, Math.ceil(p === 0 ? 0 : Math.exp(Math.log(10) * (1 - p) + Math.log(Math.max(10, n)) * p)));
  }

  function render() {
    const W = canvas.clientWidth, H = canvas.clientHeight, dpr = devicePixelRatio || 1;
    if (!W) return;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const ink = css("--ink"), ink2 = css("--ink-2"), axis = css("--axis"), surface = css("--surface");
    const blue = css("--blue"), red = "#dc3c3d", font = "system-ui, sans-serif";
    if (!data) { ctx.fillStyle = ink2; ctx.font = `13px ${font}`; ctx.fillText(message, 4, 20); return; }
    const key = [W, H, layout(), graph].join();
    if (key !== size || cols.some((c) => !c.x)) { size = key; place(W, H); }
    ctx.translate(view.x, view.y); ctx.scale(view.k, view.k);
    ctx.lineCap = "round";
    if (layout() === "radial") {
      ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
      for (const c of cols) { ctx.beginPath(); ctx.arc(c.cx, c.cy, c.ring, 0, 7); ctx.stroke(); }
    }
    let shown = 0, total = 0;
    for (const link of data.links) {
      const a = byId.get(link.from), b = byId.get(link.to);
      const lit = !active || active === (backward ? a.id : b.id);
      const related = !focus || [a.id, b.id].includes(focus.id);
      if (link.kind === "group") {
        // Sem peso único por par: uma faixa liga os dois grupos.
        ctx.globalAlpha = related && lit ? .22 : .06; ctx.fillStyle = axis;
        ctx.beginPath();
        const ends = [[a, 0], [b, 0], [b, b.n - 1], [a, a.n - 1]];
        ends.forEach(([c, i], j) => ctx[j ? "lineTo" : "moveTo"](c.x[i], c.y[i]));
        ctx.closePath(); ctx.fill();
        ctx.lineWidth = 1.5; ctx.strokeStyle = axis; ctx.globalAlpha = related && lit ? .8 : .2; ctx.stroke();
        continue;
      }
      total += link.total;
      if (focus && !related) continue;
      const m = link[measure()], max = m ? link.max[measure()] || 1 : 1;
      const list = chosenLinks(link);
      shown += list.length;
      // As mais fortes por último, para que fiquem por cima.
      const base = Math.min(1, 6 / Math.sqrt(list.length) + .25);
      for (let j = list.length - 1; j >= 0; j--) {
        const i = list[j], v = m ? m[i] / max : 0, f = Math.abs(v);
        ctx.strokeStyle = m ? (v >= 0 ? blue : red) : axis;
        ctx.globalAlpha = (m ? (.06 + .94 * f) * base : .7) * (lit ? 1 : .15);
        ctx.lineWidth = (m ? .4 + 2.2 * f : 1) * (focus ? 1.3 : 1);
        const x0 = a.x[link.a[i]], y0 = a.y[link.a[i]], x1 = b.x[link.b[i]], y1 = b.y[link.b[i]];
        ctx.beginPath(); ctx.moveTo(x0, y0);
        if (layout() === "columns" && b.depth - a.depth > 1) { // passa por baixo das colunas do meio
          const dip = Math.max(y0, y1) + 70 * (b.depth - a.depth) ** .5, mx = (x1 - x0) / 3;
          ctx.bezierCurveTo(x0 + mx, dip, x1 - mx, dip, x1, y1);
        } else ctx.lineTo(x1, y1);
        ctx.stroke();
      }
    }
    for (const c of cols) {
      const linked = focus && focusSet(c);
      ctx.lineWidth = 1;
      for (let i = 0; i < c.n; i++) {
        const v = c.values ? c.values[i] / c.max : null, on = !focus || (focus.id === c.id && focus.unit === i) || linked?.has(i);
        ctx.globalAlpha = on ? 1 : .18;
        ctx.beginPath(); ctx.arc(c.x[i], c.y[i], c.r, 0, 7);
        ctx.fillStyle = surface; ctx.fill();
        if (c.pics && c.r > 5) {
          ctx.save(); ctx.clip(); ctx.imageSmoothingEnabled = false;
          ctx.drawImage(c.pics[i], c.x[i] - c.r, c.y[i] - c.r, c.r * 2, c.r * 2); ctx.restore();
        } else { ctx.fillStyle = v == null ? surface : divColor(v); ctx.fill(); }
        const sel = focus?.id === c.id && focus.unit === i;
        if (c.r > 2.5 || sel) { ctx.strokeStyle = sel ? ink : active === c.id ? (backward ? css("--orange") : blue) : axis; ctx.lineWidth = sel || active === c.id ? 2.2 : .8; ctx.stroke(); }
        if (c.names && c.r > 3.5 && layout() === "columns") {
          ctx.fillStyle = ink; ctx.font = `12px ${font}`; ctx.textAlign = "left"; ctx.fillText(c.names[i], c.x[i] + c.r + 6, c.y[i] + 4);
        }
      }
      ctx.globalAlpha = 1;
      if (layout() === "columns") {
        ctx.textAlign = "center"; ctx.fillStyle = ink; ctx.font = `600 12px ${font}`; ctx.fillText(short(label(c)), c.cx, c.cy);
        ctx.fillStyle = ink2; ctx.font = `11px ${font}`; ctx.fillText(count(c), c.cx, c.cy + 14);
      }
    }
    if (layout() === "radial") { // nomes por cima, com fundo, no topo de cada anel
      ctx.textAlign = "center"; ctx.font = `600 11px ${font}`;
      const seen = new Map();
      for (const c of cols) seen.set(c.depth, [...(seen.get(c.depth) ?? []), c]);
      for (const list of seen.values()) {
        const text = list.map((c) => short(label(c))).join(" · "), w = ctx.measureText(text).width, y = list[0].cy - list[0].ring;
        ctx.globalAlpha = .88; ctx.fillStyle = surface; ctx.fillRect(list[0].cx - w / 2 - 4, y - 8, w + 8, 15);
        ctx.globalAlpha = 1; ctx.fillStyle = ink; ctx.fillText(text, list[0].cx, y + 4);
      }
    }
    ctx.globalAlpha = 1;
    const parts = [`${int(shown)} de ${int(total)} ligações na tela. Azul: positivo. Vermelho: negativo. Linha mais forte: valor maior.`];
    if (cols.some((c) => c.images)) parts.push("Em convoluções, cada neurônio é um canal e mostra o mapa dele.");
    if (data.links.some((l) => l.kind === "group")) parts.push("As faixas cinza ligam grupos sem um peso único por par.");
    $("web-note").textContent = parts.join(" ");
  }
  const short = (t) => (t.length > 20 ? `${t.slice(0, 19)}…` : t);
  const count = (c) => (c.index ? `${int(c.n)} de ${int(c.count)}` : `${int(c.count)} ${c.count === 1 ? "neurônio" : "neurônios"}`);
  function focusSet(c) {
    const out = new Set();
    for (const l of data.links) {
      if (!l.a) continue;
      if (l.from === focus.id && l.to === c.id) l.a.forEach((a, i) => a === focus.unit && out.add(l.b[i]));
      if (l.to === focus.id && l.from === c.id) l.b.forEach((b, i) => b === focus.unit && out.add(l.a[i]));
    }
    return out;
  }

  // ---------- neurônio escolhido ----------
  function setFocus(next) {
    focus = next;
    $("web-column").value = next?.id ?? "";
    $("web-unit").value = next ? (byId.get(next.id).index?.[next.unit] ?? next.unit) : "";
    renderFocus(); draw();
  }
  function renderFocus() {
    const box = $("web-focus");
    if (!focus || !data) return box.replaceChildren();
    const c = byId.get(focus.id), sides = [["Recebe de", "to", "from", "b", "a"], ["Envia para", "from", "to", "a", "b"]];
    const via = c.via.length ? `, depois de ${c.via.join(", ")}` : "";
    const tables = sides.map(([title, mine, other, me, you]) => {
      const rows = data.links.filter((l) => l[mine] === c.id && l.a).flatMap((l) =>
        l[me].map((u, i) => u === focus.unit && { col: byId.get(l[other]), unit: l[you][i], w: l.w?.[i], s: l.s?.[i], kind: l.kind }).filter(Boolean));
      rows.sort((a, b) => Math.abs(b[measure()] ?? 0) - Math.abs(a[measure()] ?? 0));
      if (!rows.length) return null;
      return h("table", {}, h("caption", { textContent: `${title} (${Math.min(8, rows.length)} mais fortes)` }),
        h("tr", {}, ...["Neurônio", "Peso", "Sinal"].map((t) => h("th", { textContent: t, scope: "col" }))),
        ...rows.slice(0, 8).map((r) => h("tr", {}, h("td", {}, h("button", { type: "button", textContent: `${label(r.col)}, ${unitName(r.col, r.unit)}`, title: KIND[r.kind], onclick: () => setFocus({ id: r.col.id, unit: r.unit }) })),
          h("td", { textContent: r.w == null ? KIND[r.kind] : num(r.w) }), h("td", { textContent: num(r.s) }))));
    }).filter(Boolean);
    box.replaceChildren(h("h3", { textContent: `${label(c)}, neurônio ${unitName(c, focus.unit)}: ${num(c.values?.[focus.unit])}` }),
      h("p", { className: "muted", textContent: `Valor na primeira amostra${via}.` }), h("div", { className: "links" }, ...tables));
  }

  // ---------- mouse e toque ----------
  const local = (e) => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left - view.x) / view.k, (e.clientY - r.top - view.y) / view.k]; };
  function hit(e) {
    if (!data || !cols[0]?.x) return null;
    const [x, y] = local(e);
    let best = null, d = Infinity;
    for (const c of cols) for (let i = 0; i < c.n; i++) {
      const q = Math.hypot(c.x[i] - x, c.y[i] - y) - c.r;
      if (q < d) { d = q; best = { id: c.id, unit: i }; }
    }
    return d * view.k < 8 ? best : null;
  }
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (drag.moved || Math.hypot(dx, dy) > 4) { drag.moved = true; canvas.classList.add("dragging"); view.x = drag.vx + dx; view.y = drag.vy + dy; hideTip(); draw(); }
      return;
    }
    const n = hit(e);
    canvas.style.cursor = n ? "pointer" : "";
    if (!n) return hideTip();
    const c = byId.get(n.id);
    showTip(e, num(c.values?.[n.unit]), `${label(c)}, neurônio ${unitName(c, n.unit)}`);
  });
  canvas.addEventListener("pointerup", (e) => { if (drag && !drag.moved) setFocus(hit(e)); drag = null; canvas.classList.remove("dragging"); });
  canvas.addEventListener("pointercancel", () => { drag = null; canvas.classList.remove("dragging"); });
  canvas.addEventListener("pointerleave", hideTip);
  function zoom(f, x = canvas.clientWidth / 2, y = canvas.clientHeight / 2) {
    const k = Math.max(.5, Math.min(20, view.k * f)), r = k / view.k;
    view = { k, x: x - (x - view.x) * r, y: y - (y - view.y) * r }; draw();
  }
  canvas.addEventListener("wheel", (e) => { if (!e.ctrlKey && !e.metaKey) return; e.preventDefault(); zoom(Math.exp(-e.deltaY / 250), e.offsetX, e.offsetY); }, { passive: false });
  $("web-in").onclick = () => zoom(1.4);
  $("web-out").onclick = () => zoom(1 / 1.4);
  $("web-fit").onclick = fit;
  $("web-layout").onchange = fit;
  $("web-measure").onchange = () => { renderFocus(); draw(); };
  $("web-count").oninput = draw;
  function typed() {
    const c = byId.get($("web-column").value), raw = $("web-unit").value;
    if (!c) return setFocus(null);
    let unit = raw === "" ? 0 : +raw;
    if (c.index) unit = c.index.reduce((b, v, i) => (Math.abs(v - unit) < Math.abs(c.index[b] - unit) ? i : b), 0); // o mais próximo mostrado
    setFocus({ id: c.id, unit: Math.max(0, Math.min(c.n - 1, Math.round(unit) || 0)) });
  }
  $("web-column").onchange = () => { $("web-unit").value = ""; typed(); };
  $("web-unit").onchange = typed;
  new ResizeObserver(draw).observe(canvas);

  return {
    draw,
    clear(text) { data = null; graph = ""; message = text; focus = null; $("web-focus").replaceChildren(); $("web-note").textContent = ""; draw(); },
    pulse(node, back) {
      const next = node == null ? null : nodeCol.get(node) ?? null;
      if (next !== active || back !== backward) { active = next; backward = back; draw(); }
    },
    update(d, gid) {
      if (!d) return this.clear("A teia não está disponível para este modelo.");
      data = d;
      const old = byId, labels = d.labels;
      cols = d.columns; byId = new Map(cols.map((c) => [c.id, c])); nodeCol = new Map(cols.flatMap((c) => c.nodes.map((n) => [n, c.id])));
      for (const c of cols) {
        c.n = c.index ? c.index.length : c.count;
        c.max = c.values?.reduce((a, v) => Math.max(a, Math.abs(v)), 0) || 1;
        if (labels && c.nodes.includes("output") && c.n === labels.length) c.names = labels;
        if (c.images) c.pics = Array.from({ length: c.n }, (_, i) => { const k = document.createElement("canvas"); paint(k, c.images, i); return k; });
        const o = old.get(c.id); // a posição só muda quando o grafo muda
        if (o && gid === graph) for (const k of ["x", "y", "r", "cx", "cy", "ring"]) c[k] = o[k];
      }
      for (const l of d.links) if (l.w) l.max = Object.fromEntries(["w", "s"].map((k) => [k, l[k].reduce((a, v) => Math.max(a, Math.abs(v)), 0)]));
      if (gid !== graph) {
        graph = gid;
        $("web-column").replaceChildren(h("option", { value: "", textContent: "todas" }), ...cols.map((c) => h("option", { value: c.id, textContent: label(c) })));
        if (focus && !(byId.get(focus.id)?.n > focus.unit)) focus = null;
        $("web-column").value = focus?.id ?? "";
        if (!focus) $("web-unit").value = "";
      }
      renderFocus(); draw();
    },
  };
}
