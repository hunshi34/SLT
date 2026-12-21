// ---- worked example (paper): arrays = spans SLT replaces with one latent vector, strings = tokens it writes out
const TRACE = [["She"," needs"," "],"1",["6","*."],["7","5","="],"1","2",[" gift"," bags"],[" So"," she"," will"," spend"," "],["1","2","*","2"],"=$","2","4"];
const trace = document.getElementById("trace");
const el = (t, c, s) => { const e = document.createElement(t); if (c) e.className = c; if (s !== undefined) e.textContent = s; return e; };
const vis = s => s.trim() === "" ? "␣" : s.trim();
const TOTAL = TRACE.reduce((a, x) => a + (typeof x === "string" ? 1 : x.length), 0), FOLDED = TRACE.length;
document.getElementById("n-cot").textContent = TOTAL + " steps";
document.getElementById("n-slt").textContent = FOLDED + " steps";
document.getElementById("m-slt").style.width = (FOLDED / TOTAL * 100) + "%";
function draw(mode) {
  trace.dataset.mode = mode; trace.replaceChildren();
  TRACE.forEach((x, i) => {
    let node;
    if (typeof x === "string") node = el("span", "tok", vis(x));
    else if (mode === "cot") { node = el("span", "grp"); x.forEach(t => node.append(el("span", "tok", vis(t)))); }
    else {
      const was = x.join("").trim(); node = el("span", "vec"); node.tabIndex = 0;
      node.setAttribute("aria-label", "one latent vector standing for: " + was);
      const bars = el("span", "bars-ic"); [9, 15, 7, 13, 10].forEach(h => { const b = el("i"); b.style.height = h + "px"; bars.append(b); });
      node.append(bars, el("span", "was", was));
    }
    node.style.animationDelay = (i * 22) + "ms"; trace.append(node);
  });
  document.querySelectorAll(".seg button").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === mode));
}
document.querySelectorAll(".seg button").forEach(b => b.addEventListener("click", () => draw(b.dataset.mode)));
draw("slt");

// ---- Table 1 of the paper: [name, [acc, len] x (GSM8k, GSM-Hard, SVAMP, MultiArith, average)]
const T = {
  "Llama-3.2-1B": [
    ["No CoT", [21.23,0],[5.00,0],[43.70,0],[41.67,0],[27.65,0]],
    ["Explicit CoT", [53.49,77.89],[13.40,89.25],[63.40,39.18],[97.20,42.20],[56.87,62.13]],
    ["Coconut", [24.24,6],[5.49,6],[40.70,6],[52.55,6],[30.74,6]],
    ["CoLaR-2", [17.23,37.85],[3.86,42.00],[34.40,20.21],[70.18,19.33],[31.40,29.84]],
    ["SLT (SFT)", [43.72,30.50],[10.36,40.50],[59.04,14.71],[95.00,13.33],[52.02,24.75]],
    ["SLT", [46.47,32.09],[11.52,43.35],[61.60,13.88],[96.67,14.18],[54.07,25.87]]],
  "Qwen3-4B": [
    ["No CoT", [38.44,0],[14.18,0],[72.90,0],[93.33,0],[54.71,0]],
    ["Explicit CoT", [82.18,85.20],[50.23,117.30],[84.20,36.80],[100,40.90],[79.15,70.05]],
    ["Coconut", [30.90,6],[7.42,6],[50.60,6],[66.30,6],[38.80,6]],
    ["CoLaR-2", [50.67,42.73],[12.71,50.40],[54.72,28.44],[84.90,26.55],[50.70,37.03]],
    ["RoT", [37.80,32],[14.10,32],[72.70,32],[97.20,32],[55.40,32]],
    ["TokenSkip", [74.32,45.40],[39.17,76.33],[81.00,20.37],[99.40,20.43],[73.47,40.06]],
    ["SLT (SFT)", [63.84,38.84],[29.72,64.49],[76.20,15.90],[95.00,17.69],[66.19,34.23]],
    ["SLT", [75.28,38.36],[35.10,63.90],[81.10,14.75],[99.44,15.70],[72.73,33.17]]]
};
const full = document.getElementById("full");
full.innerHTML = `<thead><tr><th scope="col">Method</th>${["GSM8k","GSM-Hard","SVAMP","MultiArith","Average"].map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead>` +
  Object.entries(T).map(([m, rows]) => `<tbody><tr class="group"><th scope="rowgroup" colspan="6">${m}</th></tr>` + rows.map(([n, ...c]) =>
    `<tr${n === "SLT" ? ' class="ours"' : ""}><th scope="row">${n}</th>${c.map(([a, l]) => `<td>${a.toFixed(2)} / ${l.toFixed(2)}</td>`).join("")}</tr>`).join("") + "</tbody>").join("");

// ---- accuracy-length scatter; drawn at the container's real width so labels keep their size
const NS = "http://www.w3.org/2000/svg";
const sv = (p, t, a, s) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (s !== undefined) e.textContent = s; p.append(e); return e; };
const SIDE = { "Llama-3.2-1B": { "No CoT": "below", "Explicit CoT": "left" }, "Qwen3-4B": { "Explicit CoT": "left", "SLT": "left", "CoLaR-2": "below" } };
function scatter(id, model, y0, y1) {
  const box = document.getElementById(id), W = box.clientWidth, H = Math.round(Math.min(340, Math.max(270, W * .72))), m = { l: 42, r: 12, t: 12, b: 46 }, X1 = 80;
  box.replaceChildren(); const s = sv(box, "svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "group", "aria-label": `${model}: average accuracy against average reasoning length` });
  const x = v => m.l + v / X1 * (W - m.l - m.r), y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  for (let v = y0; v <= y1; v += 10) { sv(s, "line", { class: "grid", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }); sv(s, "text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v + "%"); }
  for (let v = 0; v <= X1; v += 20) sv(s, "text", { x: x(v), y: H - m.b + 20, "text-anchor": "middle" }, v);
  sv(s, "text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, "average reasoning length (tokens)");
  const tip = el("div", "tip"); box.append(tip);
  for (const [n, ...c] of T[model].filter(r => r[0] !== "SLT (SFT)").sort((a, b) => (a[0] === "SLT") - (b[0] === "SLT"))) {
    const [a, l] = c[4], px = x(l), py = y(a), ours = n === "SLT", side = (SIDE[model] || {})[n] || "right";
    const g = sv(s, "g", { tabindex: 0, class: ours ? "ours" : "", role: "img", "aria-label": `${n}: ${a}% accuracy, ${l} tokens` });
    sv(g, "circle", { cx: px, cy: py, r: 22, fill: "transparent" }); if (ours) sv(g, "circle", { class: "halo", cx: px, cy: py, r: 18 }); sv(g, "circle", { class: "pt", cx: px, cy: py, r: ours ? 9 : 6 });
    const pos = side === "left" ? [px - (ours ? 24 : 13), py + 5, "end"] : side === "below" ? [Math.max(px, m.l + 2), py + 23, px < m.l + 20 ? "start" : "middle"] : [px + (ours ? 24 : 13), py + 5, "start"];
    sv(g, "text", { class: "lab", x: pos[0], y: pos[1], "text-anchor": pos[2] }, n);
    const show = () => { tip.textContent = `${n}: ${a}%, ${l} tokens`; tip.style.left = Math.min(Math.max(px, 95), W - 95) + "px"; tip.style.top = py + "px"; tip.classList.add("show"); }, hide = () => tip.classList.remove("show");
    g.addEventListener("pointerenter", show); g.addEventListener("pointerleave", hide); g.addEventListener("focus", show); g.addEventListener("blur", hide);
  }
}
let lastW = 0;
const charts = () => { const w = document.getElementById("chart-llama").clientWidth; if (w === lastW) return; lastW = w; scatter("chart-llama", "Llama-3.2-1B", 20, 60); scatter("chart-qwen", "Qwen3-4B", 30, 90); };
charts(); addEventListener("resize", charts);

document.getElementById("copy").addEventListener("click", async e => {
  const b = e.currentTarget, pre = document.getElementById("bib");
  try { await navigator.clipboard.writeText(pre.textContent); b.textContent = "Copied"; }
  catch { getSelection().selectAllChildren(pre); b.textContent = "Selected, press copy"; }
  setTimeout(() => b.textContent = "Copy BibTeX", 2000);
});
