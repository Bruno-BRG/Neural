// Páginas do site: inicial, entrar e painel.
import { h, num, s } from "/charts.js";

const $ = (id) => document.getElementById(id);
async function call(path, body) {
  const r = await fetch(path, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({ error: "O site não respondeu. Tente de novo." }));
  if (r.status === 401 && $("runs")) location.href = "/entrar";
  if (!r.ok) throw new Error(data.error);
  return data;
}
function fail(id, e) { $(id).textContent = e?.message ?? ""; $(id).hidden = !e; }
const site = await call("/api/site").catch(() => ({}));

// ---------- página inicial ----------
if ($("begin")) {
  $("origin").textContent = location.origin;
  if (site.user) { $("enter").textContent = "Meus treinos"; $("enter").href = $("begin").href = "/painel"; }
  if (site.demo) { $("demo").href = `/r/${encodeURIComponent(site.demo)}/`; $("demo").hidden = false; }
}

// ---------- entrar ou criar conta ----------
if ($("gate")) {
  const form = $("gate");
  let mode = "entrar";
  for (const b of document.querySelectorAll("[data-gate]")) b.onclick = () => {
    mode = b.dataset.gate;
    const fresh = mode === "criar";
    for (const o of document.querySelectorAll("[data-gate]")) o.setAttribute("aria-pressed", o === b);
    $("gate-title").textContent = form.querySelector("button").textContent = fresh ? "Criar conta" : "Entrar";
    $("rule").hidden = !fresh; $("invite").hidden = !fresh || site.open;
    form.elements.password.autocomplete = fresh ? "new-password" : "current-password";
    fail("gate-error");
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    const button = form.querySelector("button");
    button.disabled = true;
    try { await call(`/api/${mode}`, Object.fromEntries(new FormData(form))); location.href = "/painel"; }
    catch (err) { fail("gate-error", err); }
    button.disabled = false;
  };
}

// ---------- painel ----------
if ($("runs")) {
  const STATE = { waiting: "Aguardando o modelo", running: "Treinando", finished: "Concluído", error: "Parou com erro", lost: "Parou de enviar dados", stopped: "Encerrado" };
  const day = new Intl.DateTimeFormat("pt-BR", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  $("who").textContent = site.user;

  const ask = (title, text, yes) => new Promise((done) => {
    $("ask-title").textContent = title; $("ask-text").textContent = text; $("ask-yes").textContent = yes;
    $("ask").showModal();
    $("ask-yes").onclick = () => { done(true); $("ask").close(); };
    $("ask-no").onclick = () => $("ask").close();
    $("ask").onclose = () => done(false);
  });
  async function copy(text, button) {
    const label = button.textContent;
    try { await navigator.clipboard.writeText(text); button.textContent = "Copiado"; }
    catch { button.textContent = "Selecione e copie"; }
    setTimeout(() => { button.textContent = label; }, 1600);
  }
  const act = async (fn) => { try { await fn(); fail("error"); } catch (e) { fail("error", e); } await load(); };

  function spark(run) {
    const p = run.points;
    if (p.length < 2) return h("div");
    const lo = Math.min(...p), hi = Math.max(...p), d = p.map((v, i) => `${(i / (p.length - 1)) * 100},${32 - ((v - lo) / (hi - lo || 1)) * 30}`).join("L");
    return h("div", { className: "spark" }, s("svg", { viewBox: "0 0 100 34", preserveAspectRatio: "none", role: "img", "aria-label": `Histórico de ${run.metric}` }, s("path", { d: `M${d}` })),
      h("span", {}, num(run.last), h("small", { textContent: run.metric })));
  }
  const where = (run) => [run.round > 1 ? `Treino ${run.round}` : "", run.progress?.epoch ? `Época ${run.progress.epoch}${run.progress.epochs ? ` de ${run.progress.epochs}` : ""}` : "", `Passo ${run.step.toLocaleString("pt-BR")}`].filter(Boolean).join(" · ");
  function card(run) {
    const link = `${location.origin}/r/${run.id}/`, live = run.state === "running" || run.state === "waiting";
    const share = h("button", { type: "button", textContent: run.public ? "Público" : "Compartilhar", onclick: () => act(async () => {
      if (run.public) {
        if (await ask("Este treino é público", `Qualquer pessoa com o link vê este treino: ${link}`, "Tornar privado")) await call(`/r/${run.id}/api/public`, { public: false });
      } else if (await ask("Criar um link público?", "Qualquer pessoa com o link vai ver este treino, com a primeira amostra de cada quadro. Só você controla o treino.", "Tornar público")) {
        await call(`/r/${run.id}/api/public`, { public: true });
        navigator.clipboard?.writeText(link).catch(() => {});
      }
    }) });
    return h("article", { className: "panel run-card" },
      h("div", {}, h("h2", {}, h("a", { href: `/r/${run.id}/`, textContent: run.title })),
        h("div", { className: "about muted" }, h("span", { className: `state ${["error", "lost"].includes(run.state) ? "bad" : live && !run.paused ? "run" : ""}`, textContent: live && run.paused ? "Em pausa" : run.control && run.state === "waiting" ? "Pronto para treinar" : STATE[run.state] }),
          h("span", { textContent: where(run) }), h("span", { textContent: day.format(run.created * 1000) }))),
      spark(run),
      h("div", { className: "buttons" }, share, h("button", { type: "button", className: "danger", textContent: "Apagar", onclick: () => act(async () => {
        if (await ask("Apagar este treino?", `Os dados de “${run.title}” saem do site e não voltam.${live ? " O treino continua no seu programa." : ""}`, "Apagar")) await call(`/r/${run.id}/api/delete`, {});
      }) })));
  }
  let shown = "";
  async function load() {
    const { runs } = await call("/api/runs"), now = JSON.stringify(runs.map(({ seen, ...r }) => r));
    if (now === shown) return; // sem mudança, a página não perde o foco do teclado
    const buttons = () => [...$("runs").querySelectorAll("button, a")], at = buttons().indexOf(document.activeElement);
    shown = now;
    $("runs").replaceChildren(...(runs.length ? runs.map(card) : [h("p", { className: "muted", textContent: "Nenhum treino ainda. Conecte o primeiro com os passos abaixo." })]));
    if (at >= 0) buttons()[at]?.focus();
  }
  const tick = async () => { if (!document.hidden && !$("ask").open) await load().then(() => fail("error"), (e) => fail("error", e)); setTimeout(tick, 3000); };

  let key = "";
  const code = () => {
    const u = new URL(location.origin);
    return `!pip install -q "${u.protocol}//neural:${key || "SUA-CHAVE"}@${u.host}/pacote/${site.wheel}"\n\nimport neural\n\nw = neural.watch(model, optimizer,\n                 connect="${location.origin}",\n                 key="${key || "SUA-CHAVE"}")\nwith w:\n    ...                  # o seu treino\n    w.log(loss=loss)`;
  };
  const keyNote = () => {
    $("key-note").textContent = key ? "Copie agora: por segurança, o site não mostra esta chave de novo." : site.has_key ? "Você já tem uma chave. Uma chave nova desliga a antiga." : "A chave liga o seu notebook a esta conta. Não mostre a outras pessoas.";
    $("new-key").textContent = site.has_key ? "Criar outra chave" : "Criar chave";
    $("new-key").classList.toggle("primary", !site.has_key);
    $("key-box").hidden = !key; $("key").textContent = key; $("snippet").textContent = code();
  };
  $("new-key").onclick = async () => {
    if (site.has_key && !await ask("Criar outra chave?", "A chave antiga para de funcionar, também nos treinos ligados agora.", "Criar outra chave")) return;
    act(async () => { key = (await call("/api/chave", {})).key; site.has_key = true; keyNote(); });
  };
  $("copy-key").onclick = (e) => copy(key, e.target);
  $("copy-code").onclick = (e) => copy(code(), e.target);
  $("leave").onclick = async () => { await call("/api/sair", {}).catch(() => {}); location.href = "/"; };
  $("password").onsubmit = async (e) => {
    e.preventDefault();
    try { await call("/api/senha", Object.fromEntries(new FormData(e.target))); e.target.reset(); fail("account-error", { message: "Senha trocada. Os outros aparelhos saíram da conta." }); }
    catch (err) { fail("account-error", err); }
  };
  $("erase").onsubmit = async (e) => {
    e.preventDefault();
    const body = Object.fromEntries(new FormData(e.target));
    if (!await ask("Apagar a conta?", "A conta e todos os treinos saem do site e não voltam.", "Apagar conta")) return;
    try { await call("/api/apagar-conta", body); location.href = "/"; } catch (err) { fail("account-error", err); }
  };
  keyNote(); tick();
}
