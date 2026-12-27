// Tamanho e posição dos painéis. A pessoa arrasta as divisórias e a escolha fica neste navegador.
import { h } from "./charts.js";

const root = document.documentElement, main = document.querySelector("main");
const CENTER = 440, STEP = 16;
const SIDES = {
  left: { min: 190, normal: 286, panel: "graph", name: "Largura do modelo" },
  right: { min: 260, normal: 330, panel: "aside", name: "Largura do painel lateral" },
};
const ROWS = { stage: { min: 220, name: "Altura do desenho" }, map: { min: 220, name: "Altura do mapa" } };
const PARTS = { graph: "Modelo", aside: "Painel lateral", journey: "Andamento do treino", pipeline: "Etapas do passo", player: "Barra do tempo" };

const fresh = () => ({ size: {}, hide: [], closed: [] });
const state = fresh();
try { // um valor estranho no navegador não pode quebrar a tela
  const saved = JSON.parse(localStorage.neuralLayout ?? "{}");
  for (const k of [...Object.keys(SIDES), ...Object.keys(ROWS)]) if (Number.isFinite(saved.size?.[k])) state.size[k] = saved.size[k];
  for (const k of ["hide", "closed"]) if (Array.isArray(saved[k])) state[k] = saved[k].filter((v) => typeof v === "string");
} catch { /* sem armazenamento, vale só nesta visita */ }
function save() { try { localStorage.neuralLayout = JSON.stringify(state); } catch { /* idem */ } }

const hidden = (part) => state.hide.includes(part);
function toggle(list, item, on) { state[list] = state[list].filter((v) => v !== item); if (on) state[list].push(item); }
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const narrow = matchMedia("(max-width: 1180px)"); // aqui o painel lateral fica embaixo
const tallest = () => Math.round(innerHeight * 1.5);

// Larguras que cabem agora. A escolha salva não muda quando a janela encolhe.
function widths() {
  const room = main.clientWidth - 56 - CENTER, right = !hidden("aside") && !narrow.matches, left = !hidden("graph");
  const want = (k) => state.size[k] ?? SIDES[k].normal, out = {};
  out.right = right ? clamp(want("right"), SIDES.right.min, Math.max(SIDES.right.min, room - (left ? SIDES.left.min : 0))) : 0;
  out.left = left ? clamp(want("left"), SIDES.left.min, Math.max(SIDES.left.min, room - out.right)) : 0;
  return out;
}
const most = (k) => Math.max(SIDES[k].min, main.clientWidth - 56 - CENTER - widths()[k === "left" ? "right" : "left"]);

const handles = new Map(), checks = new Map(), folds = new Map();
function apply() {
  root.dataset.hide = state.hide.join(" ");
  const now = widths();
  for (const k of Object.keys(SIDES)) {
    main.style.setProperty(`--${k}`, `${now[k]}px`);
    const el = handles.get(k);
    el.classList.toggle("shut", hidden(SIDES[k].panel));
    el.title = hidden(SIDES[k].panel) ? "Clique para mostrar o painel" : "Arraste para mudar. Dois cliques voltam ao padrão.";
    el.setAttribute("aria-valuemin", 0); el.setAttribute("aria-valuemax", Math.round(most(k))); el.setAttribute("aria-valuenow", Math.round(now[k]));
  }
  for (const [k, { min }] of Object.entries(ROWS)) {
    const v = state.size[k];
    main.classList.toggle(`own-${k}`, v != null);
    if (v == null) main.style.removeProperty(`--${k}`); else main.style.setProperty(`--${k}`, `${clamp(v, min, tallest())}px`);
    const el = handles.get(k);
    if (el) {
      el.setAttribute("aria-valuemin", min); el.setAttribute("aria-valuemax", tallest());
      el.setAttribute("aria-valuenow", Math.round(el.previousElementSibling?.clientHeight || v || min));
    }
  }
  for (const [part, box] of checks) box.checked = !hidden(part);
  for (const [panel, b] of folds) {
    const shut = state.closed.includes(panel.id);
    panel.classList.toggle("closed", shut);
    b.setAttribute("aria-expanded", !shut);
  }
}
function commit() { apply(); save(); }

// Uma divisória. Serve para mouse, dedo e teclado.
export function divider(key) {
  const side = SIDES[key], sign = key === "right" ? -1 : 1;
  const el = h("div", { className: side ? `divider ${key}` : "divider flat", tabIndex: 0 });
  el.setAttribute("role", "separator");
  el.setAttribute("aria-orientation", side ? "vertical" : "horizontal");
  el.setAttribute("aria-label", (side ?? ROWS[key]).name);
  if (!side) el.title = "Arraste para mudar a altura. Dois cliques voltam ao padrão.";
  const size = () => (side ? widths()[key] : el.previousElementSibling.clientHeight);
  const set = (v) => {
    if (side) {
      const shut = v < side.min * .6;
      toggle("hide", side.panel, shut);
      if (!shut) state.size[key] = Math.round(clamp(v, side.min, most(key)));
    } else state.size[key] = Math.round(clamp(v, ROWS[key].min, tallest()));
    apply();
  };
  let from = null;
  el.onpointerdown = (e) => {
    if (e.button || from) return;
    from = { id: e.pointerId, at: side ? e.clientX : e.clientY, size: size(), moved: false };
    el.setPointerCapture(e.pointerId);
    root.classList.add(side ? "sizing-x" : "sizing-y");
  };
  el.onpointermove = (e) => {
    if (e.pointerId !== from?.id) return;
    const d = (side ? e.clientX : e.clientY) - from.at;
    if (!from.moved && Math.abs(d) < 4) return;
    from.moved = true;
    set(from.size + d * sign);
  };
  el.onpointerup = el.onpointercancel = el.onlostpointercapture = (e) => {
    if (e.pointerId !== from?.id) return;
    const click = !from.moved && e.type === "pointerup";
    from = null;
    root.classList.remove("sizing-x", "sizing-y");
    if (click && side && hidden(side.panel)) toggle("hide", side.panel, false);
    commit();
  };
  el.ondblclick = () => { delete state.size[key]; commit(); };
  el.onkeydown = (e) => {
    const step = STEP * (e.shiftKey ? 4 : 1), [less, more] = side ? (sign > 0 ? ["ArrowLeft", "ArrowRight"] : ["ArrowRight", "ArrowLeft"]) : ["ArrowUp", "ArrowDown"];
    if (e.key === less) set(Math.max(size() - step, side ? side.min : 0));
    else if (e.key === more) set(Math.max(size() + step, side ? side.min : 0));
    else if (e.key === "Home") set((side ?? ROWS[key]).min);
    else if (e.key === "End") set(side ? most(key) : tallest());
    else if (e.key === "Enter" && side) toggle("hide", side.panel, !hidden(side.panel));
    else return;
    e.preventDefault(); e.stopPropagation(); // as setas também mudam de quadro
    commit();
  };
  handles.set(key, el);
  return el;
}

export function createLayout() {
  main.append(divider("left"), divider("right"));
  document.querySelector(".web-stage").after(divider("stage"));

  // Cada painel lateral recolhe pelo título.
  for (const panel of document.querySelectorAll("aside > .panel[id]")) {
    const head = panel.querySelector(":scope > .panel-head");
    if (!head) continue; // a seleção na teia monta o próprio título
    const title = head.querySelector("h2"), flip = () => { toggle("closed", panel.id, !state.closed.includes(panel.id)); commit(); };
    const b = h("button", { type: "button", className: "fold-card", title: "Recolher ou abrir", onclick: flip });
    b.setAttribute("aria-label", `Mostrar ${title.textContent}`);
    title.onclick = flip;
    head.prepend(b);
    folds.set(panel, b);
  }

  const menu = document.getElementById("layout");
  menu.querySelector(".menu").prepend(...Object.entries(PARTS).map(([part, name]) => {
    const box = h("input", { type: "checkbox", onchange: () => { toggle("hide", part, !box.checked); commit(); } });
    checks.set(part, box);
    return h("label", {}, box, h("span", { textContent: name }));
  }));
  document.getElementById("layout-reset").onclick = () => { Object.assign(state, fresh()); commit(); };
  addEventListener("pointerdown", (e) => { if (!menu.contains(e.target)) menu.open = false; });
  menu.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || !menu.open) return;
    menu.open = false; menu.querySelector("summary").focus(); e.stopPropagation();
  });
  addEventListener("resize", apply);
  apply();
}
