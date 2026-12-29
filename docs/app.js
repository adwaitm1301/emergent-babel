"use strict";
const D = window.BABEL, C = D.core, $ = id => document.getElementById(id);
const pct = x => x == null ? "n/a" : (100 * x).toFixed(1) + "%";
const LETTERS = "ABCDE", word = w => w.map(i => LETTERS[i]).join("");

function icon(o) {
  const color = ["red", "green", "blue"][Math.floor(o / 3)];
  const body = ['<circle cx="12" cy="12" r="9"/>', '<rect x="4" y="4" width="16" height="16" rx="1"/>',
    '<path d="M12 3 22 20H2Z"/>'][o % 3];
  return `<svg viewBox="0 0 24 24" fill="var(--${color})" role="img" aria-label="${D.objects[o]}">${body}</svg>`;
}

/* One small line chart: series = [{name, color, y: []}], shared x. */
function lineChart(el, x, series, opt = {}) {
  const W = Math.max(260, el.clientWidth), H = opt.h || 260, L = 44, R = 12, T = 10, B = 40, n = x.length;
  const max = opt.max || 1;
  const px = i => L + (W - L - R) * (opt.even ? (n > 1 ? i / (n - 1) : .5) : (x[i] - x[0]) / (x[n - 1] - x[0]));
  const py = v => T + (H - T - B) * (1 - v / max);
  let s = "";
  for (let k = 0; k <= 4; k++) {
    const v = max * k / 4;
    s += `<line x1="${L}" x2="${W - R}" y1="${py(v)}" y2="${py(v)}" stroke="var(--line)"/>` +
      `<text x="${L - 8}" y="${py(v) + 4}" text-anchor="end">${opt.plain ? +v.toFixed(2) : Math.round(v * 100) + "%"}</text>`;
  }
  if (!opt.plain) s += `<line x1="${L}" x2="${W - R}" y1="${py(D.chance)}" y2="${py(D.chance)}" stroke="var(--muted)" stroke-dasharray="2 4"/>`;
  const ticks = opt.even ? x.map((_, i) => i) : (W < 420 ? [0, .5, 1] : [0, .25, .5, .75, 1]).map(f => Math.round(f * (n - 1)));
  ticks.forEach(i => s += `<text x="${px(i)}" y="${H - B + 18}" text-anchor="middle">${opt.labels ? opt.labels[i] : x[i].toLocaleString("en")}</text>`);
  s += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${opt.xlabel || ""}</text>`;
  for (const g of series) {
    const pts = g.y.map((v, i) => v == null ? null : [px(i), py(v)]).filter(Boolean);
    s += `<polyline fill="none" stroke="${g.color}" stroke-width="2" stroke-linejoin="round" points="${pts.map(p => p.join()).join(" ")}"/>`;
    if (opt.even) pts.forEach(p => s += `<circle cx="${p[0]}" cy="${p[1]}" r="4.5" fill="${g.color}" stroke="var(--bg)" stroke-width="2"/>`);
  }
  s += `<line class="cross" y1="${T}" y2="${H - B}" stroke="var(--muted)" visibility="hidden"/>`;
  const legend = series.length > 1 ? `<div class="legend">${series.map(g => `<span><i style="background:${g.color}"></i>${g.name}</span>`).join("")}</div>` : "";
  el.innerHTML = legend + `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${opt.label || "chart"}">${s}</svg>`;
  const svg = el.querySelector("svg"), cross = svg.querySelector(".cross"), tip = $("tip");
  svg.onpointermove = e => {
    const b = svg.getBoundingClientRect(), mx = (e.clientX - b.left) / b.width * W;
    let i = 0;
    for (let k = 1; k < n; k++) if (Math.abs(px(k) - mx) < Math.abs(px(i) - mx)) i = k;
    cross.setAttribute("x1", px(i)); cross.setAttribute("x2", px(i)); cross.setAttribute("visibility", "visible");
    tip.hidden = false;
    tip.textContent = `${opt.xlabel || ""}: ${opt.labels ? opt.labels[i] : x[i].toLocaleString("en")}\n` +
      series.map(g => `${g.name}: ${opt.plain ? g.y[i] ?? "n/a" : pct(g.y[i])}`).join("\n");
    tip.style.left = Math.max(4, Math.min(innerWidth - tip.offsetWidth - 8, e.clientX + 14)) + "px";
    tip.style.top = Math.max(4, e.clientY - tip.offsetHeight - 10) + "px";
  };
  svg.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
}

/* 1. Dictionary */
const nPairs = C.cross.length;
for (const id of ["pair", "from", "to"])
  $(id).innerHTML = Array.from({ length: nPairs }, (_, i) => `<option value="${i}">${i + 1}</option>`).join("");
$("time").max = C.round.length - 1;
function drawDict() {
  const t = +$("time").value, p = +$("pair").value, code = C.codes[t][p];
  const words = code.map(word);
  $("dict").innerHTML = words.map((w, o) => {
    const shared = words.filter(v => v === w).length > 1;
    return `<div class="card">${icon(o)}<div class="word${shared ? " shared" : ""}">${t ? w : "??"}</div></div>`;
  }).join("");
  $("clock").textContent = `round ${C.round[t].toLocaleString("en")}`;
  lineChart($("learn"), C.round, [{ name: `pair ${p + 1}`, color: "var(--s1)", y: C.acc.map((a, i) => i <= t ? a[p] : null) }],
    { xlabel: "rounds played", label: "accuracy over time", h: 300 });
}
let timer = null;
function stop() { clearInterval(timer); timer = null; $("play").textContent = "Play"; }
$("play").onclick = () => {
  if (timer) return stop();
  const s = $("time");
  if (+s.value === +s.max) s.value = 0;
  $("play").textContent = "Pause";
  timer = setInterval(() => { s.value = +s.value + 1; drawDict(); if (+s.value === +s.max) stop(); }, 90);
};
$("time").oninput = () => { stop(); drawDict(); };
$("pair").onchange = drawDict;

/* 2. Dialects */
function drawMix() {
  const a = +$("from").value, b = +$("to").value, code = C.codes[C.codes.length - 1][a];
  $("mixacc").textContent = pct(C.cross[a][b]);
  $("mixnote").textContent = a === b ? "accuracy with its own partner" : "accuracy with a stranger (pure guessing is 11.1%)";
  $("swap").textContent = a === b ? "Swap in a stranger" : "Bring the partner back";
  const cell = o => `${icon(o)}${D.objects[o]}`;
  $("mix").innerHTML = "<table><thead><tr><th>Sender sees</th><th>Says</th><th>Receiver's top guess</th><th></th></tr></thead><tbody>" +
    code.map((w, o) => {
      const g = C.guess[b][w[0] * 5 + w[1]];
      return `<tr><td>${cell(o)}</td><td class="word">${word(w)}</td><td>${cell(g)}</td><td>${g === o ? "✓ right" : "✗ wrong"}</td></tr>`;
    }).join("") + "</tbody></table>";
}
$("swap").onclick = () => {
  const a = +$("from").value, same = a === +$("to").value;
  $("to").value = same ? (a + 1 + Math.floor(Math.random() * (nPairs - 1))) % nPairs : a;
  drawMix();
};
$("from").onchange = $("to").onchange = drawMix;

/* 3. Variants. STORIES (stories.js) says which numbers each tab plots. */
const COLORS = ["var(--s1)", "var(--s2)", "var(--s3)"];
let current = 0;
$("tabs").innerHTML = STORIES.map((s, i) => `<button role="tab" id="tab${i}" aria-controls="panel">${s.tab}</button>`).join("");
const rows = s => D.variants[s.variant].filter(s.keep || (() => true));
function drawVariant(i) {
  current = i;
  const s = STORIES[i], rs = rows(s);
  STORIES.forEach((_, k) => { $("tab" + k).setAttribute("aria-selected", k === i); $("tab" + k).tabIndex = k === i ? 0 : -1; });
  $("panel").setAttribute("aria-labelledby", "tab" + i);
  $("story").textContent = s.text;
  const xs = [...new Set(rs.map(s.x))];
  lineChart($("final"), xs, s.lines.map((l, k) => ({
    name: l.name, color: COLORS[k],
    y: xs.map(x => { const r = rs.find(r => s.x(r) === x && (!l.of || l.of(r))); return r ? r.final[l.key] : null; })
  })), { even: true, labels: xs, xlabel: s.xlabel, plain: s.plain, max: s.max, label: s.tab });
  $("finalcap").textContent = s.caption;
  $("setting").innerHTML = rs.map((r, k) => `<option value="${k}">${r.setting}</option>`).join("");
  $("setting").value = s.start || 0;
  drawCurve();
  const keys = Object.keys(NAMES).filter(k => rs.some(r => r.final[k] != null));
  $("table").innerHTML = `<table><thead><tr><th>Setting</th>${keys.map(k => `<th>${NAMES[k]}</th>`).join("")}</tr></thead><tbody>` +
    rs.map(r => `<tr><td>${r.setting}</td>${keys.map(k => `<td>${r.final[k] == null ? "n/a" : PLAIN.has(k) ? r.final[k].toFixed(2) : pct(r.final[k])}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}
function drawCurve() {
  const s = STORIES[current], r = rows(s)[+$("setting").value];
  const keys = ["acc_honest", "acc_lying", "eve"].filter(k => r.curves[k]);
  if (!r.curves.acc_honest) keys.unshift("acc");
  lineChart($("curve"), r.round, keys.map((k, i) => ({ name: NAMES[k], color: COLORS[i], y: r.curves[k] })),
    { xlabel: s.time || "rounds played", label: r.setting });
}
$("setting").onchange = drawCurve;
STORIES.forEach((_, i) => $("tab" + i).onclick = () => drawVariant(i));
$("tabs").onkeydown = e => {
  const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (d) { drawVariant((current + d + STORIES.length) % STORIES.length); $("tab" + current).focus(); }
};

$("time").value = $("time").max;
drawDict(); drawMix(); drawVariant(0);
let width = innerWidth;
addEventListener("resize", () => {
  if (innerWidth === width) return;
  width = innerWidth;
  const keep = $("setting").value;
  drawDict(); drawVariant(current);
  $("setting").value = keep; drawCurve();
});
