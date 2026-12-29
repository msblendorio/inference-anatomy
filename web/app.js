'use strict';
// lingua: quella scelta col pulsante, altrimenti quella del browser. tx(italiano, inglese) sceglie il testo, come in LLM Anatomy
let stored; try { stored = localStorage.getItem("lang"); } catch {}
const LANG = stored || (navigator.language.startsWith("it") ? "it" : "en");
const tx = (it, en) => LANG === "it" ? it : en;
// ---------- utilità ----------
const $ = s => document.querySelector(s);
const SVG = new Set("svg g path rect circle line text polyline".split(" "));
function h(tag, props, ...kids) {
  const e = SVG.has(tag) ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "tip") tip(e, v);
    else if (k === "style") e.style.cssText = v;
    else if (k in e && !SVG.has(tag) && typeof v !== "string") e[k] = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(9).filter(k => k != null && k !== false));
  return e;
}
function tip(e, text) {
  const show = ev => {
    const t = $("#pop"); t.textContent = typeof text === "function" ? text(ev) : text; t.hidden = false;
    const b = e.getBoundingClientRect(), x = ev.clientX ?? b.left + b.width / 2, y = ev.clientY ?? b.bottom;
    t.style.left = Math.max(8, Math.min(x + 14, innerWidth - t.offsetWidth - 8)) + "px";
    t.style.top = (y + 18 + t.offsetHeight > innerHeight ? y - t.offsetHeight - 10 : y + 18) + "px";
  };
  const hide = () => $("#pop").hidden = true;
  for (const n of ["pointermove", "focusin"]) e.addEventListener(n, show);
  for (const n of ["pointerleave", "focusout"]) e.addEventListener(n, hide);
}
/** Come replaceChildren, ma accetta liste annidate e salta i valori vuoti. */
const put = (e, ...kids) => e.replaceChildren(...kids.flat(9).filter(k => k != null && k !== false));
const nf = (d, min = 0) => new Intl.NumberFormat(tx("it-IT", "en-US"), { maximumFractionDigits: d, minimumFractionDigits: min });
const num = (x, d = 0) => nf(d).format(x), fix = (x, d) => nf(d, d).format(x);
const pct = (x, d = 1) => x > 0 && x < .001 ? tx("<0,1%", "<0.1%") : num(x * 100, d) + "%";
const size = b => b >= 1e9 ? fix(b / 1e9, 2) + " GB" : b >= 1e6 ? num(b / 1e6, 1) + " MB" : b >= 1e3 ? num(b / 1e3, 1) + " kB" : num(b) + tx(" byte", " bytes");
const show = s => s.replaceAll("\n", "↵").replaceAll("\t", "⇥");
async function api(path, body = {}) {
  let r;
  try { r = await fetch("/api/" + path, { method: "POST", headers: { "Content-Type": "application/json", "X-Lang": LANG }, body: JSON.stringify(body) }); }
  catch { throw new Error(tx("Il server non risponde: è ancora avviato python3 server.py?", "The server is not responding: is python3 server.py still running?")); }
  const d = await r.json();
  if (!r.ok) throw new Error(d.error);
  return d;
}
const legend = items => h("div", { class: "legend" }, items.map(([c, t]) => h("span", {}, h("i", { style: `background:${c}` }), t)));
const table = (head, rows) => h("div", { class: "scx" }, h("table", {},
  h("thead", {}, h("tr", {}, head.map(c => h("th", { class: c[0] === ">" ? "n" : null, scope: "col" }, c.replace(">", ""))))),
  h("tbody", {}, rows)));
const td = (...k) => h("td", {}, k), tn = (...k) => h("td", { class: "n" }, ...k);
/** Esegue fn mostrando attesa ed errori accanto al pulsante. */
async function busy(btn, msg, fn) {
  const label = btn.textContent; btn.disabled = true; btn.textContent = tx("Calcolo…", "Computing…"); msg.textContent = "";
  try { await fn(); } catch (e) { msg.textContent = e.message; } finally { btn.disabled = false; btn.textContent = label; }
}
const field = (label, input) => h("label", {}, label, input);
const range = (min, max, step, value, on, fmt = v => num(v, 2)) => {
  const out = h("output", { class: "mono" }, fmt(value));
  const i = h("input", { type: "range", min: "" + min, max: "" + max, step: "" + step, oninput: () => { out.textContent = fmt(+i.value); on?.(+i.value); } });
  i.value = value;
  const wrap = h("span", { style: "display:flex;gap:10px;align-items:center" }, i, out);
  Object.defineProperty(wrap, "value", { get: () => +i.value });
  return wrap;
};
const pick = (opts, value, on) => { const s = h("select", { onchange: () => on?.(s.value) }, opts.map(o => Array.isArray(o) ? h("option", { value: "" + o[1] }, o[0]) : h("option", { value: "" + o }, "" + o))); s.value = value; return s; };

// ---------- che cosa significa ogni formato ----------
// strutture da ggml-common.h; composizione dei misti da llama-quantize --dry-run su llama3.2:1b
const QINFO = {
  F32: tx("32 bit in virgola mobile, nessuna compressione. Usato per i tensori piccoli, come le norme.", "32-bit floating point, no compression. Used for small tensors, such as the norms."),
  F16: tx("16 bit in virgola mobile: il riferimento migliore per misurare la perdita.", "16-bit floating point: the best reference for measuring the loss."),
  BF16: tx("16 bit in virgola mobile, con lo stesso intervallo di F32 ma meno cifre precise.", "16-bit floating point, with the same range as F32 but fewer precise digits."),
  Q8_0: tx("8 bit per peso, più una scala ogni 32 pesi: 8,5 bit in tutto. Quasi indistinguibile dal 16 bit.", "8 bits per weight, plus one scale every 32 weights: 8.5 bits in all. Almost indistinguishable from 16-bit."),
  Q6_K: tx("6 bit per peso, in blocchi da 16 riuniti in superblocchi da 256, con le scale compresse a 8 bit: 6,56 bit in tutto. Perdita molto piccola.", "6 bits per weight, in blocks of 16 grouped into super-blocks of 256, with scales compressed to 8 bits: 6.56 bits in all. Very small loss."),
  Q5_K: tx("5 bit per peso, in blocchi da 32 con scala e minimo compressi a 6 bit: 5,5 bit in tutto.", "5 bits per weight, in blocks of 32 with scale and minimum compressed to 6 bits: 5.5 bits in all."),
  Q4_K: tx("4 bit per peso, in blocchi da 32 con scala e minimo compressi a 6 bit: 4,5 bit in tutto.", "4 bits per weight, in blocks of 32 with scale and minimum compressed to 6 bits: 4.5 bits in all."),
  Q3_K: tx("3 bit per peso, in blocchi da 16 con la scala compressa a 6 bit: 3,44 bit in tutto.", "3 bits per weight, in blocks of 16 with the scale compressed to 6 bits: 3.44 bits in all."),
  Q2_K: tx("2 bit per peso, cioè solo 4 valori possibili, in blocchi da 16 con scala e minimo a 4 bit: 2,63 bit in tutto.", "2 bits per weight, so only 4 possible values, in blocks of 16 with 4-bit scale and minimum: 2.63 bits in all."),
  Q4_0: tx("Il formato a 4 bit più semplice: una scala ogni 32 pesi, senza minimo. 4,5 bit in tutto. Veloce da decodificare, ma meno preciso di Q4_K.", "The simplest 4-bit format: one scale every 32 weights, no minimum. 4.5 bits in all. Fast to decode, but less precise than Q4_K."),
  Q4_1: tx("Come Q4_0, ma salva anche il minimo di ogni blocco: 5 bit in tutto.", "Like Q4_0, but also stores the minimum of each block: 5 bits in all."),
  Q5_0: tx("5 bit per peso e una scala ogni 32 pesi: 5,5 bit in tutto.", "5 bits per weight and one scale every 32 weights: 5.5 bits in all."),
  Q5_1: tx("Come Q5_0, ma salva anche il minimo di ogni blocco: 6 bit in tutto.", "Like Q5_0, but also stores the minimum of each block: 6 bits in all."),
  IQ4_XS: tx("4 bit per peso con valori non equidistanti, più fitti vicino allo zero dove sta la maggior parte dei pesi: 4,25 bit in tutto. Più piccolo di Q4_K, più lento da creare.", "4 bits per weight with unevenly spaced values, denser near zero where most weights are: 4.25 bits in all. Smaller than Q4_K, slower to create."),
};
/** I preset non sono un solo formato: danno più bit ai tensori fragili. Quote misurate su llama3.2:1b. */
const PINFO = {
  Q8_0: "", Q6_K: "",
  Q5_K_M: tx("Misto medio (M): Q5_K quasi ovunque, Q6_K per metà di attn_v e ffn_down, i tensori più fragili.", "Medium mix (M): Q5_K almost everywhere, Q6_K for half of attn_v and ffn_down, the most fragile tensors."),
  Q4_K_M: tx("Misto medio (M): Q4_K quasi ovunque, Q6_K per metà di attn_v e ffn_down, i tensori più fragili. Il compromesso più usato.", "Medium mix (M): Q4_K almost everywhere, Q6_K for half of attn_v and ffn_down, the most fragile tensors. The most common compromise."),
  Q4_K_S: tx("Misto piccolo (S): Q4_K quasi ovunque, Q5_K solo per pochi layer di attn_v e ffn_down. Più piccolo di Q4_K_M, un po' meno fedele.", "Small mix (S): Q4_K almost everywhere, Q5_K only for a few layers of attn_v and ffn_down. Smaller than Q4_K_M, slightly less faithful."),
  Q4_0: "",
  IQ4_XS: tx("Nel preset, attn_v resta in Q5_K. Rende al meglio con la imatrix.", "In the preset, attn_v stays in Q5_K. Works best with the imatrix."),
  Q3_K_M: tx("Misto medio (M): Q3_K per la maggior parte dei tensori, Q4_K o Q5_K per attn_v, attn_output e ffn_down.", "Medium mix (M): Q3_K for most tensors, Q4_K or Q5_K for attn_v, attn_output and ffn_down."),
  Q2_K: tx("Nel preset, attn_v sale a Q4_K e ffn_down e attn_output a Q3_K. Di solito la perdita è evidente.", "In the preset, attn_v rises to Q4_K, and ffn_down and attn_output to Q3_K. The loss is usually evident."),
};
const typeInfo = t => QINFO[t.toUpperCase()] || t;
const presetInfo = t => [typeInfo(t.replace(/_[SM]$/, "")), PINFO[t]].filter(Boolean).join("\n\n");
const IMATRIX = tx("imatrix: la matrice di importanza, calcolata su un testo di calibrazione, dice quali pesi arrotondare con più cura.", "imatrix: the importance matrix, computed on a calibration text, tells which weights to round more carefully.");
/** Nome di formato con spiegazione al passaggio del mouse o col tasto Tab. */
const term = (text, info) => h("span", { class: "term", tabindex: "0", tip: info }, text);
const typeTerm = t => term(t, typeInfo(t));

// ---------- stato e navigazione ----------
const ROUTE = { file: [tx("Il file GGUF", "The GGUF file"), fileView], percorso: [tx("Dal prompt al token", "From prompt to token"), pathView], generazione: [tx("La generazione", "Generation"), genView] };
const STUDY = { laboratorio: [tx("Laboratorio", "Lab"), root => labView(root, "lab")], sensibilita: [tx("Sensibilità", "Sensitivity"), root => labView(root, "sens")], microscopio: [tx("Microscopio", "Microscope"), microscope] };
const TABS = { ...ROUTE, ...STUDY };
let models = [], name, file, tick;
const current = () => models.find(m => m.name === name);
async function route() {
  clearTimeout(tick);
  const id = location.hash.slice(1) in TABS ? location.hash.slice(1) : "file";
  const item = ([k, [t]]) => h("a", { href: "#" + k, "data-s": k, "aria-current": k === id && "page" }, t);
  put($("#tabs"), h("div", { class: "route" }, h("p", { class: "gr" }, tx("Il percorso", "The path")), Object.entries(ROUTE).map(item)), h("p", { class: "gr" }, tx("Quantizzazione", "Quantization")), Object.entries(STUDY).map(item));
  const root = h("div", { "data-sch": id }); put($("#view"), root); $("#pop").hidden = true;
  if (scrollY > 100) scrollTo(0, 0);
  try { file = await api("file", { model: name }); await status(); await TABS[id][1](root); } catch (e) { root.append(h("p", { class: "warning", role: "alert" }, e.message)); }
}
async function status() {
  const params = sum(file.tensors, t => t.params), a = file.arch, last = (await api("lab", { model: name })).results.at(-1);
  $("#card").textContent = tx(`${a.name} · ${num(params / 1e6)} milioni di parametri · ${a.layers} layer`, `${a.name} · ${num(params / 1e6)} million parameters · ${a.layers} layers`);
  $("#r-disk").textContent = size(file.bytes); $("#r-bits").textContent = num(sum(file.tensors, t => t.bytes) * 8 / params, 1);
  $("#r-speed").textContent = last ? num(last.ref.tg) + tx(" token/s", " tokens/s") : "–";
}

// ---------- 1. il file ----------
const ROLES = { emb: ["var(--tok)", tx("Embedding e uscita", "Embedding and output")], attn: ["var(--att)", "Attention"], ffn: ["var(--mlp)", "MLP"], altro: ["var(--accent)", tx("Norme e altro", "Norms and other")] };
const role = g => /norm|rope/.test(g) ? "altro" : g.startsWith("attn") ? "attn" : g.startsWith("ffn") ? "ffn" : /embd|output/.test(g) ? "emb" : "altro";
const WHAT = {
  token_embd: tx("Un vettore per ogni token del vocabolario", "One vector per vocabulary token"), output: tx("Dal vettore finale ai punteggi dei token", "From the final vector to the token scores"), attn_q: tx("Query: cosa cerca il token", "Query: what the token looks for"),
  attn_k: tx("Key: cosa offre il token", "Key: what the token offers"), attn_v: tx("Value: l'informazione che passa", "Value: the information it passes on"), attn_output: tx("Ricompone le teste in un solo vettore", "Merges the heads into one vector"),
  ffn_gate: tx("Decide quali neuroni lasciar passare", "Decides which neurons to let through"), ffn_up: tx("Espande il vettore", "Expands the vector"), ffn_down: tx("Lo riporta alla dimensione originale", "Brings it back to the original size"), rope_freqs: tx("Correzione delle frequenze di posizione", "Correction of the position frequencies") };
const sum = (a, f) => a.reduce((s, x) => s + f(x), 0);

async function fileView(root) {
  const f = file, a = f.arch;
  const params = sum(f.tensors, t => t.params), head = Math.min(...f.tensors.map(t => t.offset));
  root.append(h("h2", {}, tx("Un GGUF è un indice seguito da una lunga fila di matrici", "A GGUF is an index followed by a long row of matrices")),
    h("p", {}, tx(`${f.meta["general.name"] || name}: ${num(params / 1e9, 2)} miliardi di parametri in ${size(f.bytes)}, cioè ${num((f.bytes - head) * 8 / params, 1)} bit per peso. ${a.layers} layer identici elaborano vettori di ${num(a.embd)} numeri, con ${a.heads} teste di attenzione`, `${f.meta["general.name"] || name}: ${num(params / 1e9, 2)} billion parameters in ${size(f.bytes)}, or ${num((f.bytes - head) * 8 / params, 1)} bits per weight. ${a.layers} identical layers process vectors of ${num(a.embd)} numbers, with ${a.heads} attention heads`) + (a.kv_heads !== a.heads ? tx(` che condividono ${a.kv_heads} coppie K/V.`, ` sharing ${a.kv_heads} K/V pairs.`) : ".")));
  const parts = [{ label: tx("Header e metadati", "Header and metadata"), bytes: head, tensors: [] }], by = new Map();
  for (const t of [...f.tensors].sort((x, y) => x.offset - y.offset)) {
    const k = t.name.match(/^blk\.(\d+)/); const label = k ? "Layer " + k[1] : t.group;
    if (!by.has(label)) { by.set(label, { label, bytes: 0, tensors: [] }); parts.push(by.get(label)); }
    const p = by.get(label); p.bytes += t.bytes; p.tensors.push(t);
  }
  parts.sort((x, y) => (x.tensors[0]?.offset ?? 0) - (y.tensors[0]?.offset ?? 0));
  const detail = h("div");
  const strip = h("div", { class: "strip" }, parts.map(p => h("button", {
    style: `flex:${p.bytes} 0 2px`, "aria-label": `${p.label}, ${size(p.bytes)}`, "aria-pressed": "false", tip: `${p.label}\n${size(p.bytes)}`,
    onclick: e => { strip.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === e.currentTarget)); if (p.tensors.length) tensors(p); else overview(); } },
    p.tensors.length ? Object.keys(ROLES).map(r => { const b = sum(p.tensors.filter(t => role(t.group) === r), t => t.bytes); return b > 0 && h("span", { style: `flex:${b} 0 0;background:${ROLES[r][0]}` }); })
      : h("span", { style: "flex:1;background:var(--muted)" }))));
  const tensors = p => put(detail, h("h3", {}, p.label), h("p", { class: "note" }, tx(`${p.tensors.length} tensori, ${size(p.bytes)}. `, `${p.tensors.length} tensors, ${size(p.bytes)}. `), h("button", { onclick: overview }, tx("Torna al riepilogo", "Back to the summary"))),
    table([tx("Tensore", "Tensor"), tx("Tipo", "Type"), tx(">Forma", ">Shape"), tx(">Byte", ">Bytes")], p.tensors.map(t => h("tr", {}, td(h("code", {}, t.name)), td(typeTerm(t.type)), tn(t.shape.map(x => num(x)).join(" × ")), tn(size(t.bytes))))));
  const overview = () => {
    const g = Object.entries(Object.groupBy(f.tensors, t => t.group)).map(([k, ts]) => ({ k, ts, b: sum(ts, t => t.bytes) })).sort((x, y) => y.b - x.b);
    put(detail, h("h3", {}, tx("Chi occupa lo spazio", "What takes up the space")), h("p", { class: "note" }, tx("Ogni token generato deve leggere quasi tutti questi byte dalla memoria: per questo la dimensione decide la velocità.", "Every generated token has to read almost all of these bytes from memory: that is why size decides speed.")),
      table([tx("Ruolo", "Role"), tx("A cosa serve", "What it does"), tx("Tipo", "Type"), tx(">Tensori", ">Tensors"), tx(">Parametri", ">Parameters"), tx(">Byte", ">Bytes"), tx(">Quota", ">Share")], g.map(({ k, ts, b }) => h("tr", {}, td(h("code", {}, k)), td(WHAT[k] || ""), td([...new Set(ts.map(t => t.type))].map((x, i) => [i ? ", " : "", typeTerm(x)])), tn(ts.length), tn((p => p < 1e6 ? num(p) : num(p / 1e6, 1) + " M")(sum(ts, t => t.params))), tn(size(b)), tn(pct(b / f.bytes))))));
  };
  overview();
  root.append(h("section", {}, h("h3", {}, tx("La mappa del file, in scala", "The map of the file, to scale")), h("p", { class: "note" }, tx("Da sinistra a destra, nell'ordine su disco. Seleziona un blocco per vedere i suoi tensori.", "Left to right, in the order on disk. Select a block to see its tensors.")), strip, legend([["var(--muted)", tx("Metadati", "Metadata")], ...Object.values(ROLES)])),
    h("section", {}, detail),
    h("section", {}, h("details", {}, h("summary", {}, tx(`Metadati (${Object.keys(f.meta).length} voci, GGUF versione ${f.version})`, `Metadata (${Object.keys(f.meta).length} entries, GGUF version ${f.version})`)),
      table([tx("Chiave", "Key"), tx("Valore", "Value")], Object.entries(f.meta).map(([k, v]) => h("tr", {}, td(h("code", {}, k)), td(h("span", { class: "mono", style: "white-space:pre-wrap;overflow-wrap:anywhere" }, v?.len != null ? tx(`${num(v.len)} elementi: ${v.head.map(x => JSON.stringify(x)).join(", ")}…`, `${num(v.len)} items: ${v.head.map(x => JSON.stringify(x)).join(", ")}…`) : String(v).slice(0, 600)))))))));
}

// ---------- 2. il percorso ----------
async function pathView(root) {
  root.append(h("h2", {}, tx("Dal prompt al token successivo, un layer alla volta", "From the prompt to the next token, one layer at a time")),
    h("p", {}, tx("Il calcolo è rifatto in Python con numpy sui pesi veri del modello, così ogni passaggio intermedio è visibile. Alla fine il risultato viene confrontato con quello di llama.cpp.", "The computation is redone in Python with numpy on the model's real weights, so every intermediate step is visible. At the end the result is compared with llama.cpp.")));
  if (!current().forward) return root.append(h("p", {}, tx("Questa vista supporta le architetture llama, qwen3 e gemma3. Scegli un altro modello in alto.", "This view supports the llama, qwen3 and gemma3 architectures. Choose another model at the top.")));
  const input = h("textarea", { rows: "2", "aria-label": "Prompt" }); input.value = tx("La capitale della Francia è Parigi. La capitale dell'Italia è", "The capital of France is Paris. The capital of Italy is");
  const msg = h("span", { class: "err", role: "alert" }), out = h("div");
  const go = h("button", { class: "primary", onclick: () => busy(go, msg, async () => drawPath(out, await api("forward", { model: name, prompt: input.value }))) }, tx("Esegui il percorso", "Run the path"));
  root.append(input, h("div", { class: "row" }, go, msg), h("p", { class: "note" }, tx("Massimo 48 token. La prima esecuzione carica i pesi e richiede qualche secondo in più.", "48 tokens at most. The first run loads the weights and takes a few seconds longer.")), out);
}

function drawPath(out, r) {
  const T = r.tokens.length, [L, H] = r.attn_shape, attn = Uint8Array.from(atob(r.attn), c => c.charCodeAt(0));
  const at = (l, hd, i, j) => hd >= 0 ? attn[((l * H + hd) * T + i) * T + j] / 255 : sum([...Array(H).keys()], k => attn[((l * H + k) * T + i) * T + j]) / 255 / H;
  let layer = Math.floor(L / 2), hd = -1, focus = T - 1;
  // attenzione
  const canvas = h("canvas", { width: T, height: T, style: `aspect-ratio:1`, role: "img", "aria-label": tx("Matrice di attenzione", "Attention matrix") });
  const cell = ev => { const b = canvas.getBoundingClientRect(), c = v => Math.max(0, Math.min(T - 1, Math.floor(v * T))); return [c((ev.clientY - b.top) / b.height), c((ev.clientX - b.left) / b.width)]; };
  tip(canvas, ev => { if (ev.clientX == null) return ""; const [i, j] = cell(ev); return j > i ? tx("Futuro: non visibile", "Future: not visible") : tx(`${pct(at(layer, hd, i, j))}\n«${show(r.tokens[i].piece)}» guarda «${show(r.tokens[j].piece)}»`, `${pct(at(layer, hd, i, j))}\n“${show(r.tokens[i].piece)}” looks at “${show(r.tokens[j].piece)}”`); });
  canvas.addEventListener("click", ev => { focus = cell(ev)[0]; paint(); });
  const chips = h("div", { class: "chips" }), cap = h("p", { class: "note" });
  const paint = () => {
    const ctx = canvas.getContext("2d"), dark = matchMedia("(prefers-color-scheme: dark)").matches, img = ctx.createImageData(T, T);
    const lo = dark ? [22, 33, 38] : [255, 255, 255], hi = dark ? [224, 96, 156] : [160, 30, 95];
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) { const v = Math.sqrt(at(layer, hd, i, j)), o = (i * T + j) * 4; for (let c = 0; c < 3; c++) img.data[o + c] = j > i ? (dark ? [14, 22, 26] : [237, 241, 242])[c] : lo[c] + (hi[c] - lo[c]) * v; img.data[o + 3] = 255; }
    ctx.putImageData(img, 0, 0);
    put(chips, r.tokens.map((t, j) => h("button", { class: "tok", "aria-pressed": "" + (j === focus), style: `--c:var(--att);--a:${j > focus ? 0 : Math.round(Math.sqrt(at(layer, hd, focus, j)) * 80)}%`, tip: j > focus ? tx("Futuro: non visibile", "Future: not visible") : pct(at(layer, hd, focus, j)), onclick: () => { focus = j; paint(); } }, show(t.piece))));
    cap.textContent = tx(`A cosa guarda «${show(r.tokens[focus].piece)}» nel layer ${layer}, ${hd < 0 ? "media delle teste" : "testa " + hd}. Seleziona un altro token per cambiare punto di vista.`, `What “${show(r.tokens[focus].piece)}” looks at in layer ${layer}, ${hd < 0 ? "average of the heads" : "head " + hd}. Select another token to change the point of view.`);
  };
  const headSel = pick([[tx("Media delle teste", "Average of the heads"), -1], ...Array.from({ length: H }, (_, i) => [tx("Testa ", "Head ") + i, i])], -1, v => { hd = +v; paint(); });
  // logit lens
  const lens = h("div", { class: "scx lens" }, h("table", { style: "width:auto" }, h("thead", {}, h("tr", {}, h("th"), r.tokens.map(t => h("th", { scope: "col" }, show(t.piece).slice(0, 9))))),
    h("tbody", {}, r.lens.map((row, l) => h("tr", {}, h("th", { scope: "row" }, l ? "L" + (l - 1) : "Emb"), row.map((c, i) =>
      h("td", { tip: tx(`${pct(c.p)}  «${show(c.piece)}»\ndopo «${show(r.tokens[i].piece)}», ${l ? "uscita del layer " + (l - 1) : "solo embedding"}`, `${pct(c.p)}  “${show(c.piece)}”\nafter “${show(r.tokens[i].piece)}”, ${l ? "output of layer " + (l - 1) : "embedding only"}`) }, h("div", { style: `background:color-mix(in oklab, var(--pred) ${Math.round(c.p * 55)}%, var(--surface))` }, show(c.piece)))))).reverse())));
  const final = r.lens[L][T - 1].piece; let from = L; while (from > 0 && r.lens[from - 1][T - 1].piece === final) from--;
  // verifica
  const worst = Math.max(...r.top.slice(0, 5).filter(t => t.ref != null).map(t => Math.abs(t.p - t.ref)));
  put(out, 
    h("section", {}, h("h3", {}, tx("1. Il testo diventa token", "1. The text becomes tokens")), h("p", {}, tx("Il modello non vede parole ma numeri. Ogni numero seleziona una riga della matrice ", "The model sees numbers, not words. Each number selects a row of the matrix "), h("code", {}, "token_embd"), "."),
      h("div", { class: "chips" }, r.tokens.map(t => h("span", { class: "tok", tabindex: "0", tip: "ID " + t.id }, show(t.piece))))),
    h("section", {}, h("h3", {}, tx("2. L'attention sposta informazione tra i token", "2. Attention moves information between tokens")), h("p", {}, tx("Ogni token confronta la propria query con le key di quelli precedenti, poi raccoglie i loro value in proporzione. È l'unico punto in cui le posizioni comunicano.", "Each token compares its query with the keys of the earlier ones, then collects their values in proportion. It is the only point where positions communicate.")),
      h("div", { class: "row" }, field("Layer", range(0, L - 1, 1, layer, v => { layer = v; paint(); })), field(tx("Testa", "Head"), headSel)),
      h("div", { class: "cols panel" }, h("div", {}, canvas, h("p", { class: "note" }, tx("Righe: chi guarda. Colonne: chi è guardato. Più intenso, più attenzione (scala a radice quadrata).", "Rows: who looks. Columns: who is looked at. Stronger color means more attention (square-root scale)."))), h("div", {}, cap, chips,
        h("p", { class: "note", style: "margin-top:16px" }, tx("Il primo token spesso raccoglie molta attenzione: fa da deposito quando una testa non ha nulla di utile da cercare.", "The first token often collects a lot of attention: it acts as a resting place when a head has nothing useful to look for."))))),
    h("section", {}, h("h3", {}, tx("3. La risposta emerge salendo di layer", "3. The answer emerges layer after layer")), h("p", {}, tx(`Applicando l'uscita finale dopo ogni layer si vede cosa direbbe il modello se si fermasse lì. Per l'ultimo token, «${show(final)}» diventa la prima scelta ${from ? "dal layer " + (from - 1) : "già dall'embedding"} e non cambia più.`, `Applying the final output after each layer shows what the model would say if it stopped there. For the last token, “${show(final)}” becomes the first choice ${from ? "from layer " + (from - 1) : "right from the embedding"} and no longer changes.`)),
      h("div", { class: "panel" }, lens, h("p", { class: "note" }, tx("Si legge dal basso verso l'alto. Lo sfondo indica la probabilità.", "Read from bottom to top. The background shows the probability.")))),
    h("section", {}, h("h3", {}, tx("4. Quanto aggiunge ogni layer", "4. How much each layer adds")), h("p", {}, tx("Attention e MLP non sostituiscono il vettore: ci sommano una correzione. Qui la lunghezza della correzione rispetto al vettore in ingresso, per l'ultimo token.", "Attention and MLP do not replace the vector: they add a correction to it. Here is the length of the correction relative to the incoming vector, for the last token.")),
      h("div", { class: "panel" }, lines(r.contrib.map((c, i) => ["Layer " + i, c.attn / c.residual, c.ffn / c.residual]), ["Attention", "MLP"]))),
    h("section", {}, h("h3", {}, tx("5. Il vettore finale diventa probabilità", "5. The final vector becomes probabilities")), h("p", {}, tx(`L'ultimo vettore viene confrontato con tutto il vocabolario. Calcolo in numpy: ${num(r.seconds, 1)} s. `, `The last vector is compared with the whole vocabulary. Computed in numpy: ${num(r.seconds, 1)} s. `),
      worst < .02 ? tx(`Scarto massimo da llama.cpp sui primi cinque token: ${num(worst * 100, 2)} punti percentuali.`, `Largest gap from llama.cpp on the top five tokens: ${num(worst * 100, 2)} percentage points.`) : h("strong", { class: "err" }, tx(`Attenzione: lo scarto da llama.cpp arriva a ${num(worst * 100, 1)} punti, i passaggi qui sopra potrebbero non essere fedeli.`, `Warning: the gap from llama.cpp reaches ${num(worst * 100, 1)} points, the steps above may not be faithful.`))),
      table(["Token", ">Numpy", ">llama.cpp"], r.top.map(t => h("tr", {}, td(h("code", {}, show(t.piece))), tn(fix(t.p * 100, 2) + "%"), tn(t.ref == null ? tx("fuori dai primi 10", "outside the top 10") : fix(t.ref * 100, 2) + "%"))))));
  paint();
}

const LC = ["var(--att)", "var(--mlp)"];
function lines(rows, names) {
  const W = 900, Ht = 240, l = 48, b = 28, top = Math.max(...rows.flatMap(r => r.slice(1))), unit = [.05, .1, .25, .5, 1, 2.5, 5, 10, 25].find(u => top / u <= 5) || top / 4, ticks = Array.from({ length: Math.ceil(top / unit) + 1 }, (_, i) => i * unit), max = ticks.at(-1), x = i => l + i * (W - l - 10) / Math.max(1, rows.length - 1), y = v => 10 + (Ht - b - 10) * (1 - v / max);
  const cross = h("line", { y1: 10, y2: Ht - b, stroke: "var(--muted)", visibility: "hidden" }), step = Math.max(1, Math.ceil(rows.length / 14));
  const svg = h("svg", { class: "chart", viewBox: `0 0 ${W} ${Ht}`, role: "img", "aria-label": names.join(tx(" e ", " and ")) + tx(" per layer", " by layer") }, ticks.map(k => h("g", {}, h("line", { x1: l, x2: W - 10, y1: y(k), y2: y(k), stroke: "var(--line)" }), h("text", { x: l - 8, y: y(k) + 4, "text-anchor": "end" }, num(k * 100) + "%"))),
    rows.map((r, i) => i % step === 0 && h("text", { x: x(i), y: Ht - 8, "text-anchor": "middle" }, "" + i)), cross,
    names.map((_, s) => h("polyline", { points: rows.map((r, i) => `${x(i)},${y(r[s + 1])}`).join(" "), fill: "none", stroke: LC[s], "stroke-width": 2, "stroke-linejoin": "round" })));
  const idx = ev => { const bb = svg.getBoundingClientRect(); return Math.max(0, Math.min(rows.length - 1, Math.round(((ev.clientX - bb.left) / bb.width * W - l) / ((W - l - 10) / Math.max(1, rows.length - 1))))); };
  tip(svg, ev => { const r = rows[idx(ev)]; cross.setAttribute("x1", x(idx(ev))); cross.setAttribute("x2", x(idx(ev))); cross.setAttribute("visibility", "visible"); return r[0] + "\n" + names.map((n, s) => `${num(r[s + 1] * 100)}%  ${n}`).join("\n"); });
  svg.addEventListener("pointerleave", () => cross.setAttribute("visibility", "hidden"));
  return h("div", {}, legend(names.map((n, s) => [LC[s], n])), svg, h("details", {}, h("summary", {}, tx("Tabella", "Table")), table(["Layer", ...names.map(n => ">" + n)], rows.map(r => h("tr", {}, td(r[0]), ...r.slice(1).map(v => tn(num(v * 100) + "%")))))));
}

// ---------- 3. la generazione ----------
/** Stesso ordine della richiesta a llama.cpp: top-k, top-p, temperatura. */
function sample(top, { t, k, p }) {
  let c = top.map(([piece, lp]) => ({ piece, before: Math.exp(lp), after: 0 }));
  let kept = c.slice(0, t === 0 ? 1 : k || c.length), tot = sum(kept, x => x.before), acc = 0, n = 0;
  for (const x of kept) { n++; if ((acc += x.before / tot) >= p) break; }
  kept = kept.slice(0, n);
  const z = kept.map(x => t === 0 ? 1 : (x.before / kept[0].before) ** (1 / t)), s = sum(z, x => x);
  kept.forEach((x, i) => x.after = z[i] / s);
  return { list: c, kept: n };
}
async function genView(root) {
  root.append(h("h2", {}, tx("Generare significa scegliere un token, poi ricominciare", "Generating means choosing a token, then starting again")),
    h("p", {}, tx("A ogni passo il modello produce una probabilità per ogni token del vocabolario. Il campionamento decide quali restano in gioco e ne estrae uno.", "At each step the model gives a probability to every token in the vocabulary. Sampling decides which ones stay in play and draws one.")));
  if (!current().generates) return root.append(h("p", {}, tx("Questo è un modello di embedding: produce vettori, non testo. Scegline un altro in alto.", "This is an embedding model: it produces vectors, not text. Choose another one at the top.")));
  const S = { t: .8, k: 40, p: .95 }; let data, sel = 0;
  const input = h("textarea", { rows: "3", "aria-label": "Prompt" }); input.value = tx("Spiega in una frase perché il cielo è blu.", "Explain in one sentence why the sky is blue.");
  const chat = h("input", { type: "checkbox" }); chat.checked = true;
  const n = h("input", { type: "number", min: "1", max: "256", value: "48", style: "width:90px" });
  const msg = h("span", { class: "err", role: "alert" }), out = h("div"), cand = h("div");
  const upd = key => v => { S[key] = v; if (data) candidates(); };
  const go = h("button", { class: "primary", onclick: () => busy(go, msg, async () => { data = await api("generate", { model: name, prompt: input.value, chat: chat.checked, n: +n.value, temperature: S.t, top_k: S.k, top_p: S.p }); sel = 0; draw(); }) }, tx("Genera", "Generate"));
  const candidates = () => {
    const tok = data.tokens[sel]; if (!tok) return;
    const r = sample(tok.top, S), rows = r.list.slice(0, 12), max = Math.max(...rows.map(x => Math.max(x.before, x.after)));
    put(cand, h("h3", {}, tx(`Le alternative per il token ${sel + 1}, «${show(tok.piece)}»`, `The alternatives for token ${sel + 1}, “${show(tok.piece)}”`)),
      h("p", { class: "note" }, tx(`Con questi parametri ${r.kept === 1 ? "resta in gioco un solo token" : `restano in gioco ${r.kept}${r.kept === tok.top.length ? " o più" : ""} token`}. Muovi temperatura, top-k e top-p qui sopra: la distribuzione si aggiorna subito, il testo solo rigenerando.`, `With these settings ${r.kept === 1 ? "only one token stays in play" : `${r.kept}${r.kept === tok.top.length ? " or more" : ""} tokens stay in play`}. Move temperature, top-k and top-p above: the distribution updates at once, the text only when you generate again.`)),
      legend([["var(--muted)", tx("Probabilità del modello", "Model probability")], ["var(--pred)", tx("Dopo il campionamento", "After sampling")]]),
      rows.map(x => h("div", { class: "bar", tabindex: "0", tip: tx(`«${show(x.piece)}»\n${pct(x.before, 2)} dal modello\n${x.after ? pct(x.after, 2) + " dopo il campionamento" : "escluso"}`, `“${show(x.piece)}”\n${pct(x.before, 2)} from the model\n${x.after ? pct(x.after, 2) + " after sampling" : "excluded"}`) }, h("code", {}, show(x.piece)), h("div", { class: "track" }, h("b", { class: "before", style: `width:${x.before / max * 100}%` }), x.after > 0 && h("b", { class: "after", style: `width:${x.after / max * 100}%` })), h("span", { class: "n" }, x.after ? pct(x.after) : tx("escluso", "excluded")))),
      h("p", { class: "note" }, tx("Il calcolo usa i 100 token più probabili.", "The computation uses the 100 most likely tokens.")));
  };
  const draw = () => {
    const t = data.timings, toks = h("div", { class: "chips" });
    const paint = () => { put(toks, data.tokens.map((x, i) => h("button", { class: "tok", style: `--c:var(--pred);--a:${Math.round(x.p * 45)}%`, "aria-pressed": "" + (i === sel), tip: pct(x.p), onclick: () => { sel = i; paint(); candidates(); } }, show(x.piece)))); };
    paint(); candidates();
    put(out, h("section", {}, h("h3", {}, tx("Il testo generato", "The generated text")), h("p", { class: "note" }, tx("Più lo sfondo è intenso, più il modello era sicuro. Seleziona un token per vedere le alternative.", "The stronger the background, the more certain the model was. Select a token to see the alternatives.")), h("div", { class: "panel" }, toks),
        h("details", { style: "margin-top:12px" }, h("summary", {}, tx("Il prompt come lo riceve il modello", "The prompt as the model receives it")), h("pre", { class: "mono", style: "white-space:pre-wrap" }, data.prompt))),
      h("section", {}, cand),
      h("section", {}, h("h3", {}, tx("Due fasi con velocità molto diverse", "Two phases with very different speeds")),
        h("p", {}, tx(`Lettura del prompt: ${num(t.prompt_n)} token in ${num(t.prompt_ms)} ms, ${num(t.prompt_per_second)} token/s. Scrittura: ${num(t.predicted_n)} token in ${num(t.predicted_ms)} ms, ${num(t.predicted_per_second)} token/s.`, `Reading the prompt: ${num(t.prompt_n)} tokens in ${num(t.prompt_ms)} ms, ${num(t.prompt_per_second)} tokens/s. Writing: ${num(t.predicted_n)} tokens in ${num(t.predicted_ms)} ms, ${num(t.predicted_per_second)} tokens/s.`)),
        h("p", {}, tx("In lettura i token del prompt passano insieme, e la GPU lavora a pieno carico. In scrittura ogni token aspetta il precedente e obbliga a rileggere tutti i pesi: conta soprattutto la velocità della memoria. Per questo un modello più piccolo scrive più in fretta.", "When reading, the prompt tokens go through together and the GPU works at full load. When writing, each token waits for the previous one and forces all the weights to be read again: memory speed matters most. That is why a smaller model writes faster."))));
  };
  root.append(input, h("div", { class: "row" }, h("label", { class: "check" }, chat, tx("Usa il formato chat del modello", "Use the model's chat format")), field(tx("Token massimi", "Maximum tokens"), n)),
    h("div", { class: "row knobs" }, field(tx("Temperatura", "Temperature"), range(0, 2, .05, S.t, upd("t"))), field(tx("Top-k (0 = tutti)", "Top-k (0 = all)"), range(0, 100, 1, S.k, upd("k"))), field("Top-p", range(0, 1, .01, S.p, upd("p")))),
    h("div", { class: "row" }, go, msg), out);
  // KV cache
  const a = file.arch, kv = h("p", { class: "verdict next-word" }); let ctx = 4096, bytes = 2;
  const calc = () => { const b = 2 * a.layers * a.kv_heads * a.d_head * bytes; kv.textContent = tx(`${size(b * ctx)} per ${num(ctx)} token, cioè ${size(b)} per ogni token.`, `${size(b * ctx)} for ${num(ctx)} tokens, or ${size(b)} per token.`); };
  calc();
  root.append(h("section", {}, h("h3", {}, tx("La KV cache: memoria in cambio di tempo", "The KV cache: memory in exchange for time")), h("p", {}, tx("Key e value dei token già letti vengono conservati, così ogni nuovo token calcola solo i propri. Senza cache, a ogni passo andrebbe riletto tutto il testo.", "The keys and values of tokens already read are kept, so each new token computes only its own. Without the cache, the whole text would have to be read again at every step.")),
    h("div", { class: "row" }, field(tx("Contesto", "Context"), range(9, Math.max(9, Math.floor(Math.log2(a.ctx || 4096))), 1, 12, v => { ctx = 2 ** v; calc(); }, v => num(2 ** v))), field(tx("Precisione della cache", "Cache precision"), pick([["F16", 2], ["Q8_0", 1.0625], ["Q4_0", .5625]], 2, v => { bytes = +v; calc(); }))), kv,
    h("p", { class: "note" }, tx(`2 × ${a.layers} layer × ${a.kv_heads} teste K/V × ${a.d_head} dimensioni × byte per numero`, `2 × ${a.layers} layers × ${a.kv_heads} K/V heads × ${a.d_head} dimensions × bytes per number`) + (a.name === "gemma3" ? tx(". Stima per eccesso: in gemma3 quasi tutti i layer usano una finestra scorrevole più corta.", ". This is an overestimate: in gemma3 almost all layers use a shorter sliding window.") : "."))));
}

// ---------- 4. la quantizzazione ----------
const GROUPS = ["token_embd", "output", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"], LOW = ["q8_0", "q6_K", "q5_K", "q4_K", "q3_K", "q2_K"];
const PRESETS = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_XS", "Q3_K_M", "Q2_K"];
const isSens = v => v.type === "Q8_0" && !v.imatrix && Object.keys(v.overrides).length === 1;
const label = v => v.type + (v.imatrix ? " + imatrix" : "") + Object.entries(v.overrides).map(([g, t]) => ` ${g}=${t}`).join("");
const speed = v => v.tg / v.ref.tg;
/** Più veloce tra chi rispetta il limite; a parità di velocità (entro il rumore) vince il più fedele. */
function best(vs, limit) {
  const ok = vs.filter(v => v.kld <= limit); if (!ok.length) return null;
  const top = ok.reduce((a, b) => speed(b) > speed(a) ? b : a);
  return ok.filter(v => v.tg + v.tg_sd >= (top.tg - top.tg_sd) * v.ref.tg / top.ref.tg).reduce((a, b) => b.kld < a.kld ? b : a);
}

/** Comandi completi per rifare la variante fuori dall'app. */
const recipe = (v, path) => [v.imatrix && `llama-imatrix -m ${path} -f data/calibration.txt -o imatrix.gguf -c 512 --chunks 100 --no-ppl`,
  v.cmd.replace("modello.gguf", path), `ollama show --modelfile ${name} | sed 's|^FROM .*|FROM ./variante.gguf|' > Modelfile`,
  `ollama create ${name.split("/").at(-1).split(":")[0]}-variante -f Modelfile`].filter(Boolean).join("\n").replaceAll("variante", tx("variante", "variant"));

async function labView(page, part) {
  const f = file, root = h("div"), sens = h("div");
  if (!current().generates) return page.append(h("h2", {}, TABS[part === "lab" ? "laboratorio" : "sensibilita"][0]), h("p", {}, tx("Le misure di qualità richiedono un modello che genera testo: scegline un altro in alto. Il microscopio funziona comunque.", "Quality measurements need a model that generates text: choose another one at the top. The microscope works anyway.")));

  let state = await api("lab", { model: name }), limit = .05, low = "q2_K";
  const src = f.type, lossy = !/^(F|BF|Q8)/.test(src);
  // scelta varianti
  const im = h("input", { type: "checkbox" });
  const boxes = PRESETS.map(t => { const c = h("input", { type: "checkbox", value: t }); c.checked = ["Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"].includes(t); return c; });
  const base = pick(PRESETS, "Q4_K_M"); tip(base, () => presetInfo(base.value));
  const present = new Set(f.tensors.map(t => t.group.replace(/_exps$/, "")));
  const groups = GROUPS.filter(g => present.has(g)), over = Object.fromEntries(groups.map(g => { const s = pick([[tx("come la base", "same as base"), ""], ...LOW.map(x => [x, x])], ""); tip(s, () => `${g}: ${WHAT[g]}` + (s.value ? "\n\n" + typeInfo(s.value) : "")); return [g, s]; }));
  const msg = h("p", { class: "err", role: "alert" }), prog = h("div"), res = h("div"), bars = h("div");
  const lowSel = pick(["q4_K", "q3_K", "q2_K"], low, v => { low = v; draw(); }); tip(lowSel, () => typeInfo(lowSel.value));
  const runBtns = [];
  const start = async variants => { msg.textContent = ""; try { await api("lab/run", { model: name, variants }); poll(); } catch (e) { msg.textContent = e.message; msg.scrollIntoView({ block: "center" }); } };
  const btn = (text, get, cls) => { const b = h("button", { class: cls, onclick: () => start(get()) }, text); runBtns.push(b); return b; };
  root.append(h("h2", {}, tx("Meno bit per peso, più token al secondo. Fino a che punto?", "Fewer bits per weight, more tokens per second. How far can you go?")),
    h("p", {}, tx("Quantizzare significa scrivere ogni peso con meno bit. Il modello diventa più piccolo, quindi più veloce da leggere, ma ogni peso si sposta un po'. L'obiettivo è la versione più veloce che risponde ancora come l'originale.", "Quantizing means writing each weight with fewer bits. The model gets smaller, so it is faster to read, but every weight shifts a little. The goal is the fastest version that still answers like the original.")),
    h("p", {}, tx("Ogni variante viene creata davvero dal modello, cronometrata sulla tua GPU e confrontata con l'originale sullo stesso testo. La differenza si misura con la divergenza KL: zero vuol dire probabilità identiche, token per token.", "Each variant is really built from the model, timed on your GPU and compared with the original on the same text. The difference is measured with the KL divergence: zero means identical probabilities, token by token.")),
    h("p", { class: "note" }, lossy ? tx(`Attenzione: questo modello è già in ${src}. La perdita è misurata rispetto a questa versione, non al modello originale, e requantizzare somma errori. Per uno studio pulito usa una sorgente F16 o Q8_0, per esempio llama3.2:1b.`, `Warning: this model is already in ${src}. The loss is measured against this version, not the original model, and requantizing adds up errors. For a clean study use an F16 or Q8_0 source, for example llama3.2:1b.`) : tx(`Il riferimento è il file di Ollama in ${src}`, `The reference is the Ollama file in ${src}`) + (src === "Q8_0" ? tx(", molto vicino all'originale a 16 bit ma non identico.", ", very close to the 16-bit original but not identical.") : ".")),
    h("div", { class: "panel" }, h("div", { class: "row", style: "margin-top:0" }, boxes.map(c => h("label", { class: "check", tip: presetInfo(c.value) }, c, h("span", { class: "term" }, c.value)))),
      h("label", { class: "check" }, im, tx("Usa la matrice di importanza (imatrix): protegge i pesi più attivi su un testo di calibrazione. File grande uguale, di solito più fedele", "Use the importance matrix (imatrix): it protects the weights that are most active on a calibration text. Same file size, usually more faithful")),
      h("div", { class: "row" }, btn(tx("Misura le varianti scelte", "Measure the selected variants"), () => boxes.filter(c => c.checked).map(c => ({ type: c.value, imatrix: im.checked })), "primary")),
      h("details", {}, h("summary", {}, tx("Componi una ricetta mista", "Build a mixed recipe")), h("p", { class: "note", style: "margin-top:10px" }, tx("Parti da un formato e cambia i bit di singoli gruppi di tensori. La scheda Sensibilità indica dove conviene risparmiare.", "Start from a format and change the bits of single tensor groups. The Sensitivity tab shows where saving pays off.")),
        h("div", { class: "row" }, field("Base", base), groups.map(g => field(g, over[g]))),
        btn(tx("Misura la ricetta", "Measure the recipe"), () => [{ type: base.value, imatrix: im.checked, overrides: Object.fromEntries(groups.filter(g => over[g].value).map(g => [g, over[g].value])) }]))),
    part === "lab" && prog, part === "lab" && msg, res);
  sens.append(h("h2", {}, tx("Quali tensori sopportano meno bit?", "Which tensors can take fewer bits?")), h("p", {}, tx("Tutto il modello resta in Q8_0 tranne un gruppo alla volta. Le barre mostrano quanto cambia il comportamento per ogni 100 MB risparmiati: corta vuol dire che lì conviene tagliare.", "The whole model stays in Q8_0 except one group at a time. The bars show how much the behavior changes for every 100 MB saved: a short bar means that is a good place to cut.")),
    h("div", { class: "row" }, field(tx("Porta il gruppo a", "Take the group to"), lowSel), btn(tx("Analizza la sensibilità", "Analyze the sensitivity"), () => groups.map(g => ({ type: "Q8_0", imatrix: false, overrides: { [g]: low } })), "primary")), part === "sens" && prog, part === "sens" && msg, bars);
  page.append(part === "lab" ? root : sens);

  const draw = () => {
    const vs = state.results.filter(v => !isSens(v)).sort((a, b) => a.kld - b.kld), sv = state.results.filter(v => isSens(v) && Object.values(v.overrides)[0] === low);
    if (!vs.length) put(res, h("p", { class: "note", style: "margin-top:16px" }, tx("Ancora nessuna misura per questo modello. Una variante di un modello da 1 miliardo di parametri richiede circa 15 secondi.", "No measurements for this model yet. One variant of a 1-billion-parameter model takes about 15 seconds.")));
    else {
      const verdict = h("p", { class: "verdict next-word" }), chart = h("div"), tab = h("div");
      const update = () => {
        const b = best(vs, limit);
        put(verdict, (b ? [h("strong", {}, label(b)), speed(b) - 1 > .03 ? tx(` è la scelta: ${num(speed(b), 2)} volte la velocità dell'originale e ${num((1 - b.bytes / b.ref.bytes) * 100)}% di memoria in meno. Il token preferito coincide nel ${num(b.same_top, 1)}% dei casi.`, ` is the pick: ${num(speed(b), 2)} times the speed of the original and ${num((1 - b.bytes / b.ref.bytes) * 100)}% less memory. The preferred token is the same in ${num(b.same_top, 1)}% of cases.`) : tx(" rispetta il limite, ma non è più veloce dell'originale: tieni l'originale.", " is within the limit, but no faster than the original: keep the original.")] : [tx("Nessuna variante misurata rispetta questo limite. Alzalo, prova un formato con più bit o attiva la imatrix.", "No measured variant is within this limit. Raise it, try a format with more bits or turn on the imatrix.")]));
        put(chart, scatter(vs, limit, b));
        put(tab, table([tx("Variante", "Variant"), tx(">Dimensione", ">Size"), tx(">Scrittura (token/s)", ">Writing (tokens/s)"), tx(">Rispetto all'originale", ">Versus original"), tx(">Lettura (token/s)", ">Reading (tokens/s)"), tx(">GB letti/s", ">GB read/s"), ">KL", tx(">Perplessità", ">Perplexity"), tx(">Stesso primo token", ">Same top token")], [
          h("tr", {}, td(tx("Originale, ultima misura", "Original, latest measurement")), ...(({ bytes, tg, tg_sd, pp, ppl }) => [tn(size(bytes)), tn(`${num(tg, 1)} ± ${num(tg_sd, 1)}`), tn("1×"), tn(num(pp)), tn(num(bytes * tg / 1e9)), tn("0"), tn(num(ppl, 2)), tn("100%")])(vs.reduce((a, v) => v.at > a.at ? v : a).ref)),
          ...vs.map(v => h("tr", { class: v === b ? "pick" : null }, td(term(label(v), [presetInfo(v.type), v.imatrix && IMATRIX, Object.entries(v.overrides).map(([g, t]) => `${g}: ${typeInfo(t)}`).join("\n"), v.cmd].filter(Boolean).join("\n\n"))), tn(size(v.bytes)), tn(`${num(v.tg, 1)} ± ${num(v.tg_sd, 1)}`), tn(fix(speed(v), 2) + "×"), tn(num(v.pp)), tn(num(v.bytes * v.tg / 1e9)), tn(fix(v.kld, 4)), tn(`${v.dlnppl >= 0 ? "+" : ""}${num((Math.exp(v.dlnppl) - 1) * 100, 1)}%`), tn(num(v.same_top, 1) + "%")))]),
          b && h("p", { style: "margin-top:16px" }, tx("Per ricreare la variante scelta e aggiungerla a Ollama, dalla cartella del progetto:", "To rebuild the chosen variant and add it to Ollama, from the project folder:")), b && h("pre", { class: "panel mono scroll", style: "margin:0" }, recipe(b, state.path)));
      };
      const lim = range(-3, 0, .05, Math.log10(limit), v => { limit = 10 ** v; update(); }, v => num(10 ** v, 3));
      put(res, h("div", { style: "margin-top:28px" }, h("div", { class: "row" }, field(tx("Perdita massima accettata (divergenza KL)", "Maximum accepted loss (KL divergence)"), lim)), verdict, h("div", { class: "panel" }, chart),
        h("p", { class: "note", style: "margin-top:14px" }, tx("Se i GB letti al secondo restano simili tra le varianti, il collo di bottiglia è la memoria: la velocità cresce solo riducendo i byte. Quando calano, una parte del tempo se ne va in calcoli e decodifica: per questo un file grande un terzo non è tre volte più veloce.", "If the GB read per second stay similar across variants, memory is the bottleneck: speed grows only by cutting bytes. When they drop, part of the time goes into computing and decoding: that is why a file one third the size is not three times faster.")), tab,
        h("p", { class: "note" }, tx("KL e perplessità sono misurate su 16 blocchi da 512 token di testo enciclopedico in inglese: su altre lingue o compiti la perdita può essere diversa.", "KL and perplexity are measured on 16 blocks of 512 tokens of English encyclopedic text: on other languages or tasks the loss may differ."))));
      update();
    }
    const per = sv.map(v => { const g = Object.keys(v.overrides)[0], saved = savedBytes(v, f, g); return { g, v, saved, cost: v.kld / (saved / 1e8) }; }).sort((a, b) => a.cost - b.cost);
    const max = Math.max(...per.map(p => p.cost), 1e-9);
    put(bars, (per.length ? [h("div", { class: "panel" }, per.map(p => h("div", { class: "bar", tabindex: "0", tip: tx(`${fix(p.cost, 4)} KL ogni 100 MB\n${fix(p.v.kld, 4)} KL in totale\n${size(p.saved)} risparmiati`, `${fix(p.cost, 4)} KL per 100 MB\n${fix(p.v.kld, 4)} KL in total\n${size(p.saved)} saved`) }, h("code", {}, p.g), h("div", { class: "track" }, h("b", { style: `width:${p.cost / max * 100}%;background:var(--tint)` })), h("span", { class: "n" }, fix(p.cost, 4))))),
      table([tx("Gruppo", "Group"), tx(">KL totale", ">Total KL"), tx(">Risparmio", ">Saving"), tx(">KL ogni 100 MB", ">KL per 100 MB"), tx(">Stesso primo token", ">Same top token")], per.map(p => h("tr", {}, td(h("code", {}, p.g)), tn(fix(p.v.kld, 4)), tn(size(p.saved)), tn(fix(p.cost, 4)), tn(num(p.v.same_top, 1) + "%"))))] : [h("p", { class: "note" }, tx("Nessuna analisi per questo livello.", "No analysis for this level yet."))]));
  };
  const progress = () => {
    const j = state.job; runBtns.forEach(b => b.disabled = j.running);
    put(prog, (j.running ? [h("div", { class: "panel" }, h("p", {}, tx(`${tx(...j.step)}${j.model !== name ? ` (${j.model})` : ""}. ${j.done} di ${j.total} completate.`, `${tx(...j.step)}${j.model !== name ? ` (${j.model})` : ""}. ${j.done} of ${j.total} done.`)), h("progress", { max: "" + j.total, value: "" + j.done }),
      h("div", { class: "row" }, h("button", { onclick: () => api("lab/cancel") }, tx("Interrompi", "Stop")), h("p", { class: "note" }, tx("Per misure affidabili non usare altre applicazioni pesanti.", "For reliable measurements, do not use other heavy applications."))))] : j.error && j.model === name ? [h("p", { class: "err", role: "alert" }, tx("Prova interrotta. ", "Test interrupted. ") + tx(...j.error))] : []));
  };
  const poll = async () => {
    clearTimeout(tick); const n = JSON.stringify(state.results);
    try { state = await api("lab", { model: name }); } catch (e) { msg.textContent = e.message; return; }
    if (!page.isConnected) return;
    if (JSON.stringify(state.results) !== n) draw();
    progress(); if (state.job.running) tick = setTimeout(poll, 1000);
  };
  draw(); progress(); if (state.job.running) poll();
}

function scatter(vs, limit, b) {
  const W = 900, Ht = 380, l = 60, bt = 44, r = 120, xs = vs.map(speed), x0 = Math.min(.95, ...xs) - .05, x1 = Math.max(1.1, ...xs) + .05;
  const lo = Math.floor(Math.log10(Math.min(limit, ...vs.map(v => Math.max(v.kld, 1e-4))))), hi = Math.ceil(Math.log10(Math.max(limit, ...vs.map(v => v.kld))) + .001);
  const x = v => l + (v - x0) / (x1 - x0) * (W - l - r), y = v => 28 + (hi - Math.log10(Math.max(v, 10 ** lo))) / (hi - lo) * (Ht - bt - 28);
  const kind = v => Object.keys(v.overrides).length ? 3 : v.imatrix ? 2 : 1, taken = [[l, y(limit) - 3, W - r - l, 6], ...vs.map(v => [x(speed(v)) - 6, y(v.kld) - 6, 12, 12])], xt = [], st = x1 - x0 > 1.2 ? .25 : .1;
  for (let v = Math.ceil(x0 / st) * st; v <= x1 + 1e-9; v += st) xt.push(v);
  const place = v => { const w = v.type.length * 7.4, px = x(speed(v)), py = y(v.kld);
    for (const [dx, dy] of [[11, 4], [-11 - w, 4], [-w / 2, -12], [-w / 2, 22]]) { const q = [px + dx, py + dy - 11, w, 14]; if (q[0] > l && !taken.some(t => q[0] < t[0] + t[2] && t[0] < q[0] + q[2] && q[1] < t[1] + t[3] && t[1] < q[1] + q[3])) { taken.push(q); return [q[0], py + dy]; } } return null; };
  const labels = new Map([...vs].sort((p, q) => (q === b) - (p === b)).map(v => [v, place(v)])); // prima la scelta; chi non trova posto resta in tabella
  const kinds = [...new Set(vs.map(kind))].sort(), names = { 1: tx("Formato standard", "Standard format"), 2: tx("Con imatrix", "With imatrix"), 3: tx("Ricetta mista", "Mixed recipe") };
  return h("div", {}, kinds.length > 1 && legend(kinds.map(k => [`var(--s${k})`, names[k]])), h("svg", { class: "chart", viewBox: `0 0 ${W} ${Ht}`, role: "img", "aria-label": tx("Velocità e perdita di qualità delle varianti; i valori sono nella tabella sotto", "Speed and quality loss of the variants; the values are in the table below") },
    Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i)).map(v => h("g", {}, h("line", { x1: l, x2: W - r, y1: y(v), y2: y(v), stroke: "var(--line)" }), h("text", { x: l - 8, y: y(v) + 4, "text-anchor": "end" }, num(v, 4)))),
    xt.map(v => h("text", { x: x(v), y: Ht - bt + 20, "text-anchor": "middle" }, num(v, 2) + "×")),
    h("text", { x: W - r, y: Ht - 4, "text-anchor": "end" }, tx("Velocità di scrittura rispetto all'originale →", "Writing speed versus the original →")), h("text", { x: l + 4, y: 14 }, tx("↑ Divergenza KL (scala logaritmica)", "↑ KL divergence (logarithmic scale)")),
    h("line", { x1: l, x2: W - r, y1: y(limit), y2: y(limit), stroke: "var(--muted)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }), h("text", { x: W - r + 8, y: y(limit) + 4 }, tx(`Limite ${num(limit, 3)}`, `Limit ${num(limit, 3)}`)),
    vs.map(v => { const p = labels.get(v), cx = x(speed(v)), cy = y(v.kld), ok = v.kld <= limit; return h("g", { tabindex: "0", tip: tx(`${label(v)}\n${fix(speed(v), 2)}× la velocità (${num(v.tg, 1)} token/s)\nKL ${fix(v.kld, 4)}\n${size(v.bytes)}`, `${label(v)}\n${fix(speed(v), 2)}× the speed (${num(v.tg, 1)} tokens/s)\nKL ${fix(v.kld, 4)}\n${size(v.bytes)}`) },
      h("circle", { cx, cy, r: 14, fill: "transparent" }), v === b && h("circle", { cx, cy, r: 10, fill: "none", stroke: "var(--text)", "stroke-width": 2 }), h("circle", { cx, cy, r: 6, fill: `var(--s${kind(v)})`, stroke: "var(--surface)", "stroke-width": 2, opacity: ok ? 1 : .45 }), p && h("text", { x: p[0], y: p[1], class: ok ? "ink" : null, "font-weight": v === b ? 600 : null }, v.type)); })));
}

/** Quantizzazione a blocchi semplificata: una scala per blocco (più un minimo se asimmetrica). */
function quantize(w, bits, block, asym) {
  const out = new Float32Array(w.length), grids = [];
  for (let s = 0; s < w.length; s += block) {
    const b = w.slice(s, s + block), lo = Math.min(...b), hi = Math.max(...b), top = 2 ** (bits - 1) - 1;
    const step = (asym ? (hi - lo) / (2 ** bits - 1) : Math.max(-lo, hi) / top) || 1, zero = asym ? lo : 0;
    b.forEach((v, i) => out[s + i] = Math.round((v - zero) / step) * step + zero);
    grids.push(asym ? Array.from({ length: 2 ** bits }, (_, k) => lo + k * step) : Array.from({ length: 2 * top + 1 }, (_, k) => (k - top) * step));
  }
  const err = Math.sqrt(w.reduce((a, v, i) => a + (v - out[i]) ** 2, 0) / w.reduce((a, v) => a + v * v, 0));
  return { out, grids, err, bpw: bits + (asym ? 32 : 16) / block };
}

async function microscope(root) {
  const f = file; let d, bits = 4, block = 32, asym = false, at = 0;
  const ts = f.tensors.filter(t => t.shape.length === 2 && t.params > 1e5 && /^blk\.(0|\d*[05])\.|embd|^output/.test(t.name)).map(t => t.name);
  const msg = h("p", { class: "err", role: "alert" }), view = h("div");
  const load = async t => { msg.textContent = ""; try { d = await api("weights", { model: name, tensor: t }); at = 0; draw(); } catch (e) { msg.textContent = e.message; } };
  const draw = () => {
    if (!d) return;
    const q = quantize(d.sample, bits, block, asym), w = d.sample.slice(at, at + 32), o = q.out.slice(at, at + 32), g = q.grids[Math.floor(at / block)];
    const lim = Math.max(...w.map(Math.abs), ...[...o].map(Math.abs)) * 1.1, W = 900, Ht = 260, l = 60, x = i => l + 14 + i * (W - l - 24) / 31, y = v => Ht / 2 - v / lim * (Ht / 2 - 8);
    const errs = [2, 3, 4, 5, 6, 8].map(b => [b, quantize(d.sample, b, block, asym)]);
    put(view, h("p", { class: "verdict next-word" }, tx(`${num(q.bpw, 2)} bit per peso, errore medio del ${num(q.err * 100, 1)}%.`, `${num(q.bpw, 2)} bits per weight, average error ${num(q.err * 100, 1)}%.`)),
      h("div", { class: "panel" }, legend([["var(--s1)", tx("Peso originale", "Original weight")], ["var(--s2)", tx("Peso quantizzato", "Quantized weight")]]), h("svg", { class: "chart", viewBox: `0 0 ${W} ${Ht}`, role: "img", "aria-label": tx("32 pesi reali prima e dopo la quantizzazione", "32 real weights before and after quantization") },
        g.length <= 64 && g.filter(v => Math.abs(v) <= lim).map(v => h("line", { x1: l, x2: W, y1: y(v), y2: y(v), stroke: "var(--line)" })), [lim / 1.1, 0, -lim / 1.1].map(v => h("text", { x: l - 8, y: y(v) + 4, "text-anchor": "end" }, num(v, 3))),
        w.map((v, i) => h("g", { tabindex: "0", tip: tx(`${num(v, 5)}  originale\n${num(o[i], 5)}  quantizzato`, `${num(v, 5)}  original\n${num(o[i], 5)}  quantized`) }, h("rect", { x: x(i) - 13, y: 0, width: 26, height: Ht, fill: "transparent" }), h("line", { x1: x(i), x2: x(i), y1: y(v), y2: y(o[i]), stroke: "var(--muted)", "stroke-width": 1.5 }), h("circle", { cx: x(i), cy: y(o[i]), r: 5.5, fill: "var(--s2)", stroke: "var(--surface)", "stroke-width": 2 }), h("circle", { cx: x(i), cy: y(v), r: 4, fill: "var(--s1)", stroke: "var(--surface)", "stroke-width": 1 })))),
        h("p", { class: "note" }, tx("Le linee orizzontali sono gli unici valori disponibili. ", "The horizontal lines are the only values available. ")), h("button", { onclick: () => { at = (at + 32) % (d.sample.length - 32); draw(); } }, tx("Altri 32 pesi", "Another 32 weights"))),
      h("div", { class: "cols", style: "margin-top:20px" }, h("div", {}, h("h3", {}, tx("Ogni bit in più riduce circa a metà l'errore", "Each extra bit cuts the error roughly in half")), table([tx(">Bit", ">Bits"), tx(">Bit per peso", ">Bits per weight"), tx(">Errore medio", ">Average error")], errs.map(([b, e]) => h("tr", { class: b === bits ? "pick" : null }, tn(b), tn(num(e.bpw, 2)), tn(fix(e.err * 100, 1) + "%")))), f.type === "Q8_0" && h("p", { class: "note" }, tx("A 8 bit l'errore può essere zero: questi pesi arrivano da un file Q8_0, già arrotondato allo stesso modo.", "At 8 bits the error can be zero: these weights come from a Q8_0 file, already rounded in the same way."))),
        h("div", {}, h("h3", {}, tx("Come sono distribuiti i pesi", "How the weights are distributed")), histogram(d), h("p", { class: "note" }, tx(`Quasi tutti sono vicini a zero, ma il più grande vale ${num(d.max / d.std, 1)} deviazioni standard. In un blocco un solo valore estremo allarga la scala e peggiora tutti gli altri: ecco perché i blocchi sono piccoli.`, `Almost all are close to zero, but the largest is ${num(d.max / d.std, 1)} standard deviations away. In a block, a single extreme value stretches the scale and makes all the others worse: that is why blocks are small.`)))));
  };
  root.append(h("h2", {}, tx("Che cosa succede a un peso quando perde bit", "What happens to a weight when it loses bits")), h("p", {}, tx("I pesi vengono divisi in blocchi. Per ogni blocco si salva una scala, e ogni peso diventa un piccolo intero che la moltiplica. È una versione semplificata del metodo: i formati K e IQ di llama.cpp comprimono anche le scale e cercano arrotondamenti migliori.", "Weights are split into blocks. Each block stores a scale, and every weight becomes a small integer that multiplies it. This is a simplified version of the method: llama.cpp's K and IQ formats also compress the scales and search for better roundings.")),
    h("div", { class: "row" }, field(tx("Tensore", "Tensor"), pick(ts, ts.find(t => /ffn_down/.test(t)) || ts[0], load)), field(tx("Bit", "Bits"), range(2, 8, 1, bits, v => { bits = v; draw(); })), field(tx("Pesi per blocco", "Weights per block"), pick([16, 32, 64, 256, 1024], 32, v => { block = +v; draw(); })),
      h("label", { class: "check" }, h("input", { type: "checkbox", onchange: e => { asym = e.target.checked; draw(); } }), tx("Salva anche il minimo (asimmetrica)", "Also store the minimum (asymmetric)"))), msg, view);
  await load(ts.find(t => /ffn_down/.test(t)) || ts[0]);
}
function histogram(d) {
  const max = Math.max(...d.hist), n = d.hist.length, W = 420, Ht = 130, tot = sum(d.hist, x => x), w = W / n;
  return h("svg", { class: "histo", viewBox: `0 0 ${W} ${Ht + 20}`, role: "img", "aria-label": tx("Istogramma dei pesi", "Histogram of the weights") }, d.hist.map((c, i) => h("rect", { x: i * w + .5, y: Ht - c / max * Ht, width: w - 1, height: c / max * Ht, fill: "var(--s1)", tip: tx(`${pct(c / tot)}\nintorno a ${num((i + .5) / n * 2 * d.lim - d.lim, 4)}`, `${pct(c / tot)}\naround ${num((i + .5) / n * 2 * d.lim - d.lim, 4)}`) })),
    h("line", { x1: 0, x2: W, y1: Ht, y2: Ht, stroke: "var(--muted)" }), h("text", { x: 0, y: Ht + 16 }, num(-d.lim, 3)), h("text", { x: W / 2, y: Ht + 16, "text-anchor": "middle" }, "0"), h("text", { x: W, y: Ht + 16, "text-anchor": "end" }, num(d.lim, 3)));
}
/** Byte risparmiati portando un gruppo dal Q8_0 al tipo ridotto (bit per peso dei formati K). */
const BPW = { q8_0: 8.5, q6_K: 6.5625, q5_K: 5.5, q4_K: 4.5, q3_K: 3.4375, q2_K: 2.625 };
const savedBytes = (v, f, g) => sum(f.tensors.filter(t => t.group.replace(/_exps$/, "") === g), t => t.params) * (BPW.q8_0 - BPW[v.overrides[g]]) / 8;

// ---------- avvio ----------
document.documentElement.lang = LANG;
if (LANG === "en") for (const e of document.querySelectorAll("[data-en],[data-en-title],[data-en-label]")) {
  if (e.dataset.en) e.textContent = e.dataset.en;
  if (e.dataset.enTitle) e.title = e.dataset.enTitle;
  if (e.dataset.enLabel) e.setAttribute("aria-label", e.dataset.enLabel);
}
$("#lang").lang = tx("en", "it");
$("#lang").onclick = () => { try { localStorage.setItem("lang", tx("en", "it")); } catch {} location.reload(); };
(async () => {
  try {
    models = await api("models");
    const ok = models.filter(m => m.gguf);
    if (!ok.length) throw new Error(tx("Nessun modello GGUF trovato in Ollama. Scaricane uno, per esempio: ollama pull llama3.2:1b", "No GGUF model found in Ollama. Download one, for example: ollama pull llama3.2:1b"));
    let saved; try { saved = localStorage.model; } catch {}
    name = (ok.find(m => m.name === saved) || ok.find(m => m.forward && m.type === "Q8_0") || ok[0]).name;
    $("#model").append(h("optgroup", { label: "GGUF" }, ok.map(m => h("option", { value: m.name }, `${m.name} (${m.type})`))), h("optgroup", { label: tx("Non GGUF", "Not GGUF") }, models.filter(m => !m.gguf).map(m => h("option", { disabled: true }, m.name))));
    $("#model").value = name;
    $("#model").onchange = e => { name = e.target.value; try { localStorage.model = name; } catch {} route(); };
    addEventListener("hashchange", route);
    route();
  } catch (e) { $("#view").append(h("p", { class: "err" }, e.message)); }
})();
