// Builds Floor_Level_Localization.pptx from the experiment CSVs in the repo root.
//   cd presentation && npm install && node build_deck.js
// Re-run after `python main.py 100 --seed 42 && python run_analysis.py` so the charts match the data.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(__dirname, "Floor_Level_Localization.pptx");

// ---------- data ----------
function readCsv(name) {
  const [head, ...lines] = fs.readFileSync(path.join(ROOT, name), "utf8").trim().split(/\r?\n/);
  const keys = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [keys[i], v])));
}
const num = (x) => parseFloat(x);
const mean = (rows, k) => rows.reduce((s, r) => s + num(r[k]), 0) / rows.length;
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;

const sweep = readCsv("simulation_results.csv");
const noiseRatio = readCsv("noise_ratio_sweep.csv");
const runtime = readCsv("runtime_benchmark.csv");
const dwell = readCsv("dwell_sweep.csv");
const mismatch = readCsv("model_mismatch.csv");
const dropout = readCsv("dropout_by_floor_type.csv");

const tier = (n) => sweep.filter((r) => r.Noise_Level === n);
const high = tier("high");
const medium = tier("medium");
const S = {
  trials: sweep[0].Trials,
  cells: sweep.length,
  vitHigh: mean(high, "Vit_Timestep_Acc"),
  naiveHigh: mean(high, "Naive_Timestep_Acc"),
  postHigh: mean(high, "Post_Timestep_Acc"),
  greedyHigh: mean(high, "Greedy_Timestep_Acc"),
  vitMed: mean(medium, "Vit_Timestep_Acc"),
  naiveMed: mean(medium, "Naive_Timestep_Acc"),
  postMed: mean(medium, "Post_Timestep_Acc"),
  naiveValidHigh: mean(high, "Naive_Phys_Valid"),
  naiveJumps: ["low", "medium", "high"].map((n) => mean(tier(n), "Naive_Illegal_Jumps_Per_100")),
  postValidHigh: mean(high, "Post_Phys_Valid"),
};
const Tmax = Math.max(...runtime.map((r) => +r.Trip_Length));
const rt = (mode) =>
  runtime.filter((r) => r.Emission_Mode === mode && +r.Trip_Length === Tmax).sort((a, b) => a.Floor_Count - b.Floor_Count);
const rtPre = rt("precomputed");
const rtFull = rt("full");
const endToEnd = rtFull.map((r) => num(r.Viterbi_over_Naive));
const denseMax = rtPre[rtPre.length - 1];

// ---------- theme ----------
// Chart/series colors are the colorblind-validated palette used by the repo's figures
// (Viterbi blue, Naive orange, Greedy green, Posterior yellow) so slides and figures agree.
const THEME = {
  name: "Floor Localization",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2631", lt1: "FFFFFF", dk2: "4A5866", lt2: "EEF2F5",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "EDA100",
    accent5: "C0392B", accent6: "5B6B7A", hlink: "2A78D6", folHlink: "5B6B7A",
  },
};
const HEX = THEME.colors;
const DEC = { Viterbi: HEX.accent1, Naive: HEX.accent2, Greedy: HEX.accent3, Posterior: HEX.accent4 };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "Floor-Level Localization with HMMs and Viterbi Decoding";
pres.author = "Levi Cheptoyek, Cornelius Mulyokela";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;
const MX = 0.6; // side margin

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.2, w: 9.2, h: 1.9, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 4.3, w: 9.2, h: 1.0, fontSize: 18, color: "C9D3DC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.6, w: 10, h: 1.2, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 3.95, w: 10, h: 1.0, fontSize: 18, color: "C9D3DC", valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - 1.1, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: "9AA7B3", align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.45, w: W - 2 * MX, h: 0.95, fontSize: 36, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 6.2, w: 8, h: 0.45, fontSize: 16, color: "C9D3DC", valign: "middle", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX, h: 0.95, fontSize: 32, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Floor-Level Localization  ·  Cheptoyek & Mulyokela  ·  CSCI 311", options: { x: MX, y: 6.95, w: 7, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: W - 1.1, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});

// ---------- helpers ----------
let shapeId = 0;
const nm = (s) => `${s}-${++shapeId}`;

function contentSlide(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}

// "Level badge" motif: a circular garage-level sign (P1, P2, ...).
function badge(slide, x, y, d, label, fill, opts = {}) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: nm("badge") });
  slide.addText(label, {
    x, y, w: d, h: d, align: "center", valign: "middle", margin: 0, isTextBox: true,
    fontSize: opts.fontSize || Math.round(d * 22), bold: true, color: opts.color || C.background1,
    fontFace: THEME.headFontFace, objectName: nm("badge-label"),
  });
}

function card(slide, x, y, w, h, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: opts.fill || C.background2 }, line: { color: opts.fill || C.background2 },
    objectName: nm("card"),
  });
}

function text(slide, t, o) {
  slide.addText(t, { isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 15, objectName: nm("text"), ...o });
}

// Simple math markup: "δ_t(j)" -> subscripted runs. "_x" / "^x" sub/superscript one char,
// "_{..}" / "^{..}" a group, "\\_" a literal underscore.
function math(str, base = {}) {
  const runs = [];
  let buf = "";
  for (let i = 0; i < str.length; i++) {
    if (str[i] === "\\" && str[i + 1] === "_") {
      buf += "_";
      i += 1;
    } else if (str[i] === "_" || str[i] === "^") {
      const kind = str[i] === "_" ? "subscript" : "superscript";
      if (buf) runs.push({ text: buf, options: { ...base } });
      buf = "";
      let sub;
      if (str[i + 1] === "{") {
        const end = str.indexOf("}", i);
        sub = str.slice(i + 2, end);
        i = end;
      } else {
        sub = str[i + 1];
        i += 1;
      }
      runs.push({ text: sub, options: { ...base, [kind]: true } });
    } else buf += str[i];
  }
  if (buf) runs.push({ text: buf, options: { ...base } });
  return runs;
}

function bullets(items, base = {}) {
  return items.map((t, i) => ({
    text: t,
    options: { bullet: { indent: 16 }, paraSpaceAfter: 8, breakLine: i < items.length - 1, ...base },
  }));
}

function stat(slide, x, y, w, value, label, color) {
  text(slide, value, { x, y, w, h: 0.85, fontSize: 44, bold: true, color: color || C.accent1, fontFace: THEME.headFontFace, valign: "bottom" });
  text(slide, label, { x, y: y + 0.9, w, h: 0.7, fontSize: 14, color: C.text2 });
}

const CHART_BASE = () => ({
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  catAxisTitleColor: HEX.dk2, valAxisTitleColor: HEX.dk2,
  catAxisTitleFontSize: 12, valAxisTitleFontSize: 12,
  catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt",
  valGridLine: { color: "DDE3E8", size: 0.5 },
  catGridLine: { style: "none" },
  catAxisLineColor: "B8C2CB", valAxisLineShow: false,
  legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.dk1,
  titleFontFace: "+mn-lt", titleColor: HEX.dk1, titleFontSize: 13,
});
const lineSeries = (names, labels, getter) =>
  names.map((n) => ({ name: n, labels, values: getter(n) }));

// ======================================================================
// 1. Title
// ======================================================================
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Which floor am I on?", { placeholder: "title" });
s.addText("Sequence-aware floor localization: HMM + Viterbi decoding vs. per-step baselines", { placeholder: "body" });
text(s, "Levi Cheptoyek  ·  Cornelius Mulyokela\nCSCI 311 Algorithms Analysis  ·  Fall 2026", {
  x: MX, y: 5.6, w: 8, h: 0.8, fontSize: 14, color: "9AA7B3",
});
[["P5", 0.95], ["P4", 0.95], ["P3", 0.95], ["P2", 0.95], ["P1", 0.95]].forEach(([lab, d], i) => {
  badge(s, 10.85, 0.75 + i * 1.18, d, lab, i === 2 ? HEX.accent4 : "2E3B46", { color: i === 2 ? HEX.dk1 : "FFFFFF" });
});
s.addNotes(
  "[Levi] We want to know which level of a parking garage a car is on, at every moment of a trip, from noisy phone-style sensors. " +
  "Our project is an algorithm comparison: what do you gain by reasoning over the whole sequence of readings instead of one reading at a time, and what does it cost?"
);

// ======================================================================
// 2. Problem and question
// ======================================================================
s = contentSlide("The problem: a floor label for every timestep", "Introduction");
const colW = 5.9;
[
  ["Input", "T noisy readings o_t = (pressure, GPS strength, turn count, dropout flag), plus a model of how floors change and how sensors behave."],
  ["Output", "A floor sequence q_1 … q_T with each q_t ∈ {1, …, F}."],
  ["Preconditions", "Floors change by at most one level per step (banded transitions); the decoder knows π, A and the sensor model (relaxed later in the mismatch study)."],
].forEach(([h, b], i) => {
  const y = 1.55 + i * 1.75;
  card(s, MX, y, colW, 1.5);
  text(s, h, { x: MX + 0.3, y: y + 0.2, w: colW - 0.6, h: 0.4, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
  s.addText(math(b, { fontSize: 14, color: C.text2 }), { x: MX + 0.3, y: y + 0.62, w: colW - 0.6, h: 0.8, margin: 0, valign: "top", isTextBox: true, objectName: nm("io") });
});
const qx = 7.1;
text(s, "Our algorithmic question", { x: qx, y: 1.55, w: 5.6, h: 0.45, fontSize: 20, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
[
  ["1", "Information", "What does sequence-aware decoding use that per-step decoding ignores?"],
  ["2", "Cost", "What extra computation does that information require?"],
  ["3", "Benefit", "Under which conditions does the extra cost buy a meaningful gain?"],
].forEach(([n, h, b], i) => {
  const y = 2.25 + i * 1.5;
  badge(s, qx, y, 0.7, n, HEX.accent1, { fontSize: 18 });
  text(s, h, { x: qx + 0.95, y: y - 0.02, w: 4.6, h: 0.4, fontSize: 17, bold: true });
  text(s, b, { x: qx + 0.95, y: y + 0.4, w: 4.6, h: 0.8, fontSize: 14, color: C.text2 });
});
s.addNotes(
  "[Levi] Inputs and outputs. The key precondition is the banded transition structure: a car cannot jump two levels in one step. " +
  "Everything we report answers the three questions on the right, which came directly from our instructor's feedback on the proposal."
);

// ======================================================================
// 3. Simulation
// ======================================================================
s = contentSlide("A controlled simulator, not a garage deployment", "Introduction");
// Level stack diagram
const levels = [5, 4, 3, 2, 1];
levels.forEach((f, i) => {
  const y = 1.55 + i * 0.95;
  const roof = f === 5;
  card(s, MX, y, 5.5, 0.8, { fill: roof ? "DCEBFA" : C.background2 });
  badge(s, MX + 0.15, y + 0.1, 0.6, `P${f}`, roof ? HEX.accent1 : HEX.accent6, { fontSize: 14 });
  text(s, `${(1013.25 - 0.36 * (f - 1)).toFixed(2)} hPa`, { x: MX + 1.0, y: y + 0.22, w: 1.6, h: 0.4, fontSize: 14, bold: true });
  text(s, roof ? "GPS 0.85 · open sky" : "GPS 0.10 · covered", { x: MX + 2.7, y: y + 0.22, w: 2.7, h: 0.4, fontSize: 14, color: C.text2 });
});
text(s, "−0.36 hPa per floor (3 m); only pressure separates indoor levels", { x: MX, y: 6.35, w: 5.6, h: 0.35, fontSize: 12, italic: true, color: C.text2 });
const sx = 6.75;
text(s, "Generative model", { x: sx, y: 1.55, w: 6, h: 0.4, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
s.addText(
  bullets([
    "Hidden floor follows a banded Markov chain (stay ≈ 0.7, ±1 floor otherwise)",
    "Pressure, GPS and turn count drawn from truncated Gaussians around each floor's mean",
    "GPS dropout: i.i.d. per step (D = 1) or fixed-length bursts (D = 3, 5)",
  ]),
  { x: sx, y: 2.0, w: 6, h: 1.9, fontSize: 15, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: nm("sim-bullets") }
);
text(s, "Experimental grid", { x: sx, y: 4.05, w: 6, h: 0.4, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
const grid = [
  ["Floors F", "3, 5, 8"], ["Trip length T", "20, 50, 100"], ["Dropout rate", "0, 0.3, 0.6"],
  ["Burst length D", "1, 3, 5"], ["Noise tier", "low, medium, high"],
];
s.addTable(
  grid.map(([a, b]) => [
    { text: a, options: { bold: true, color: C.text1 } },
    { text: b, options: { color: C.text2 } },
  ]),
  { x: sx, y: 4.5, w: 6, colW: [2.2, 3.8], fontSize: 13, rowH: 0.3, border: { type: "none" }, margin: [0, 0, 0, 0], objectName: nm("grid-table") }
);
text(s, `${S.cells} distinct cells × ${S.trials} seeded trials (seed 42)`, { x: sx, y: 6.15, w: 6, h: 0.35, fontSize: 14, bold: true, color: C.accent1 });
s.addNotes(
  "[Levi] Simulated data lets us vary one factor at a time, which is what the algorithmic comparison needs. " +
  "Notice that GPS only distinguishes the roof from covered levels; only pressure tells indoor levels apart. That design choice explains our dropout result later. " +
  "Conclusions are about the algorithms under these assumptions, not about a real garage."
);

// ======================================================================
// 4. Four decoders
// ======================================================================
pres.addSection({ title: "Algorithms" });
s = contentSlide("Four decoders: how much context does each use?", "Algorithms");
const decs = [
  ["Naive snap", DEC.Naive, "argmax_j b_j(o_t) at each step", ["Current reading only", "No transition model"], "O(TF)"],
  ["Greedy", DEC.Greedy, "best next floor from the previous choice", ["Uses A, online", "Never revises a choice"], "O(T + F)"],
  ["Viterbi", DEC.Viterbi, "most likely whole path (MAP)", ["Uses A + all readings", "Dynamic programming"], "O(TF) banded\nO(TF²) dense"],
  ["Posterior", DEC.Posterior, "most likely floor at each step given all readings", ["Forward-backward", "Can break A"], "O(TF) banded"],
];
const dw = (W - 2 * MX - 3 * 0.3) / 4;
decs.forEach(([name, col, idea, pts, cost], i) => {
  const x = MX + i * (dw + 0.3);
  card(s, x, 1.55, dw, 4.1);
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.85, w: 0.42, h: 0.42, fill: { color: col }, line: { color: col }, objectName: nm("dot") });
  text(s, name, { x: x + 0.85, y: 1.83, w: dw - 1.0, h: 0.45, fontSize: 20, bold: true, fontFace: THEME.headFontFace, valign: "middle" });
  s.addText(math(idea, { fontSize: 14, italic: true, color: C.text2 }), { x: x + 0.3, y: 2.5, w: dw - 0.6, h: 0.95, margin: 0, valign: "top", isTextBox: true, objectName: nm("idea") });
  s.addText(bullets(pts), { x: x + 0.3, y: 3.5, w: dw - 0.6, h: 1.3, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: nm("pts") });
  text(s, "Time", { x: x + 0.3, y: 4.5, w: dw - 0.6, h: 0.3, fontSize: 12, color: C.text2 });
  text(s, cost, { x: x + 0.3, y: 4.8, w: dw - 0.6, h: 0.8, fontSize: 18, bold: true, color: C.text1 });
});
text(s, "Left to right, each decoder adds information or optimization that the one before it lacks. Comparing neighbors isolates what each addition is worth.", {
  x: MX, y: 5.95, w: W - 2 * MX, h: 0.6, fontSize: 15, italic: true, color: C.text2,
});
s.addNotes(
  "[Cornelius] The professor asked what the sequence-aware method uses that the baseline doesn't. We added two middle points to answer that precisely. " +
  "Greedy knows the transition model but commits immediately, so comparing it with Viterbi isolates the value of global optimization. " +
  "Posterior decoding uses the same information as Viterbi but optimizes a different objective: expected correct timesteps instead of the single most likely path."
);

// ======================================================================
// 5. Viterbi recurrence + pseudocode
// ======================================================================
s = contentSlide("Viterbi: best path into each floor, one step at a time", "Algorithms");
card(s, MX, 1.55, 6.0, 4.95);
text(s, "Recurrence (log space)", { x: MX + 0.3, y: 1.75, w: 5.4, h: 0.4, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
const eqBase = { fontSize: 17, color: C.text1, fontFace: THEME.headFontFace };
[
  ["δ_1(j) = log π_j + log b_j(o_1)", 2.35],
  ["δ_t(j) = log b_j(o_t) + max_{i ∈ N(j)} [ δ_{t−1}(i) + log A_{ij} ]", 2.95],
  ["ψ_t(j) = the i that achieved the max", 3.75],
  ["q*_T = argmax_j δ_T(j),  q*_t = ψ_{t+1}(q*_{t+1})", 4.3],
].forEach(([eq, y]) => {
  s.addText(math(eq, eqBase), { x: MX + 0.3, y, w: 5.5, h: 0.65, margin: 0, valign: "top", isTextBox: true, objectName: nm("eq") });
});
s.addText(
  math("N(j) = { i : A_{ij} > 0 }. Banded A ⇒ only i ∈ {j−1, j, j+1}, so |N(j)| ≤ 3.", { fontSize: 14, color: C.text2, italic: true }),
  { x: MX + 0.3, y: 5.3, w: 5.4, h: 0.9, margin: 0, valign: "top", isTextBox: true, objectName: nm("nj") }
);
const code = [
  "VITERBI(π, A, b, o[1..T])",
  "  for j in 1..F:",
  "    δ[1][j] ← log π[j] + log b[j](o[1])",
  "  for t in 2..T:",
  "    for j in 1..F:",
  "      i* ← argmax over i in N(j) of",
  "             δ[t−1][i] + log A[i][j]",
  "      δ[t][j] ← δ[t−1][i*] + log A[i*][j]",
  "                + log b[j](o[t])",
  "      ψ[t][j] ← i*",
  "  q[T] ← argmax_j δ[T][j]",
  "  for t in T−1 down to 1:",
  "    q[t] ← ψ[t+1][q[t+1]]",
  "  return q",
].join("\n");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.95, y: 1.55, w: 5.78, h: 4.95, rectRadius: 0.08, fill: { color: C.text1 }, line: { color: C.text1 }, objectName: nm("code-bg") });
text(s, code, { x: 7.2, y: 1.8, w: 5.35, h: 4.5, fontSize: 14, fontFace: "Courier New", color: "E6EDF3" });
s.addNotes(
  "[Cornelius] delta-t-of-j is the log-probability of the best path that ends on floor j at time t. " +
  "To extend it by one step we only need the best path into each possible previous floor, plus one transition and one emission. " +
  "Psi remembers which previous floor won, so at the end we backtrack. Because the garage only allows moves of one floor, N(j) has at most three members."
);

// ======================================================================
// 6. Hand-worked trellis
// ======================================================================
s = contentSlide("Hand-worked example: observations Low → High → Mid", "Algorithms");
const deltas = [
  { 1: 0.42, 2: 0.06, 3: 0.01 },
  { 1: 0.0336, 2: 0.0168, 3: 0.0072 },
  { 1: 0.005376, 2: 0.007056, 3: 0.001512 },
];
const obsLab = ["t = 1 · Low", "t = 2 · High", "t = 3 · Mid"];
const gx = [1.2, 3.85, 6.5];
const gy = { 3: 1.95, 2: 3.35, 1: 4.75 };
const R = 0.55; // node radius
const center = (t, f) => [gx[t] + R, gy[f] + R];
function arrow(t1, f1, t2, f2, color, dash, width) {
  const [x1, y1] = center(t1, f1);
  const [x2, y2] = center(t2, f2);
  const len = Math.hypot(x2 - x1, y2 - y1);
  const ux = (x2 - x1) / len, uy = (y2 - y1) / len;
  const ax = x1 + ux * (R + 0.04), ay = y1 + uy * (R + 0.04);
  const bx = x2 - ux * (R + 0.08), by = y2 - uy * (R + 0.08);
  s.addShape(pres.shapes.LINE, {
    x: ax, y: Math.min(ay, by), w: bx - ax, h: Math.abs(by - ay) || 0.001, flipV: by < ay,
    line: { color, width, dashType: dash, endArrowType: "triangle" }, objectName: nm("arrow"),
  });
}
// Naive path 1 -> 3 -> 2 (dashed orange), Viterbi path 1 -> 2 -> 2 (solid blue)
arrow(0, 1, 1, 3, DEC.Naive, "dash", 2.5);
arrow(1, 3, 2, 2, DEC.Naive, "dash", 2.5);
arrow(0, 1, 1, 2, DEC.Viterbi, "solid", 3.5);
arrow(1, 2, 2, 2, DEC.Viterbi, "solid", 3.5);
[0, 1, 2].forEach((t) => {
  text(s, obsLab[t], { x: gx[t] - 0.2, y: 1.45, w: 1.5, h: 0.35, fontSize: 13, bold: true, align: "center", color: C.text2 });
  [3, 2, 1].forEach((f) => {
    const onV = [1, 2, 2][t] === f;
    const fill = onV ? HEX.accent1 : C.background2;
    s.addShape(pres.shapes.OVAL, { x: gx[t], y: gy[f], w: 2 * R, h: 2 * R, fill: { color: fill }, line: { color: onV ? HEX.accent1 : "C9D3DC", width: 1 }, objectName: nm("node") });
    text(s, deltas[t][f].toPrecision(3).replace(/0+$/, "").replace(/\.$/, ""), {
      x: gx[t], y: gy[f], w: 2 * R, h: 2 * R, align: "center", valign: "middle", fontSize: 13, bold: true,
      color: onV ? C.background1 : C.text1,
    });
  });
});
[3, 2, 1].forEach((f) => text(s, `Floor ${f}`, { x: MX - 0.1, y: gy[f] + 0.35, w: 0.75, h: 0.4, fontSize: 12, color: C.text2 }));
s.addText(math("Node value = δ_t(j), the probability of the best path ending there", { fontSize: 12, italic: true, color: C.text2 }), { x: 1.2, y: 6.05, w: 6.5, h: 0.35, margin: 0, valign: "top", isTextBox: true, objectName: nm("caption") });
const kx = 8.7;
[
  ["Viterbi", "[1, 2, 2]", "valid, highest-probability path", DEC.Viterbi, "solid"],
  ["Naive", "[1, 3, 2]", "jumps two floors at t = 2", DEC.Naive, "dash"],
  ["Greedy", "[1, 1, 1]", "commits to floor 1 and cannot revise", DEC.Greedy, "solid"],
].forEach(([n, p, d, col, dash], i) => {
  const y = 1.75 + i * 1.45;
  s.addShape(pres.shapes.LINE, { x: kx, y: y + 0.22, w: 0.6, h: 0, line: { color: col, width: 3, dashType: dash }, objectName: nm("key") });
  text(s, `${n}  ${p}`, { x: kx + 0.8, y, w: 3.8, h: 0.45, fontSize: 18, bold: true });
  text(s, d, { x: kx + 0.8, y: y + 0.45, w: 3.8, h: 0.4, fontSize: 14, color: C.text2 });
});
text(s, "Every δ value matches the hand calculation (asserted in test_hand_worked.py).", { x: kx, y: 6.05, w: 4.1, h: 0.6, fontSize: 12, italic: true, color: C.text2 });
s.addNotes(
  "[Cornelius] Three floors, three observations. At t=2 the reading says High, so naive snaps to floor 3, which is an impossible jump from floor 1. " +
  "Viterbi keeps the best path into each floor: floor 2 at t=2 is reached from floor 1 with probability 0.42 x 0.2 x 0.2 = 0.0168. " +
  "At t=3 the best final value is floor 2 (0.007056); backtracking gives 1, 2, 2. Greedy stays on floor 1 because each local step favors staying."
);

// ======================================================================
// 7. Termination and correctness
// ======================================================================
pres.addSection({ title: "Analysis" });
s = contentSlide("Why Viterbi terminates and why its answer is optimal", "Analysis");
const cw = (W - 2 * MX - 2 * 0.3) / 3;
[
  ["Termination", [
    "Initialization: F iterations",
    "Recursion: (T−1) × F × |N(j)| iterations, every loop over a finite set",
    "Backtracking: T−1 steps",
    "No loop depends on the data, so it always stops",
  ]],
  ["Correctness (induction on t)", [
    "Invariant: δ_t(j) is the best log-score of any path ending on floor j at time t",
    "Base: t = 1 is just π_j b_j(o_1)",
    "Step: the best path to j at t ends with a best path to some i at t−1 (optimal substructure; the Markov score is a sum)",
    "Backtracking follows ψ, so it returns that path",
  ]],
  ["Pruning to |N(j)| ≤ 3 is safe", [
    "Skipped states have A_{ij} = 0 ⇒ log A_{ij} = −∞, so they can never win the max",
    "Only valid when A is banded: our first version pruned anyway and returned a wrong path in 183 of 300 dense tests",
    "Now checked automatically (HMM.is\\_banded)",
  ]],
].forEach(([h, pts], i) => {
  const x = MX + i * (cw + 0.3);
  card(s, x, 1.55, cw, 3.9);
  text(s, h, { x: x + 0.3, y: 1.75, w: cw - 0.6, h: 0.45, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
  s.addText(
    pts.flatMap((p, k) => {
      const runs = math(p, { fontSize: 14, color: C.text1 });
      runs[0].options = { ...runs[0].options, bullet: { indent: 14 }, paraSpaceAfter: 6 };
      if (k < pts.length - 1) runs[runs.length - 1].options = { ...runs[runs.length - 1].options, breakLine: true };
      return runs;
    }),
    { x: x + 0.3, y: 2.3, w: cw - 0.6, h: 3.05, margin: 0, valign: "top", isTextBox: true, objectName: nm("proof") }
  );
});
stat(s, MX, 5.55, 2.2, "0", "", HEX.accent3);
s.addText(math("mismatches against exhaustive search over all F^T paths on 800 random HMMs (banded, dense, and dense mode), in test\\_correctness.py", { fontSize: 15, color: C.text1 }),
  { x: MX + 1.0, y: 5.85, w: 11, h: 0.6, margin: 0, valign: "middle", isTextBox: true, objectName: nm("stat-label") });
s.addNotes(
  "[Cornelius] Termination is easy: every loop runs over a fixed, finite range. " +
  "Correctness is an induction on t with the invariant that delta-t-of-j is the best score of any path ending at j. " +
  "The third card is the one we want to be honest about: restricting predecessors is only correct because skipped transitions have probability zero. " +
  "Our original code restricted them even for non-banded matrices, and brute-force testing found it. Now every variant is checked against brute force."
);

// ======================================================================
// 8. Complexity
// ======================================================================
s = contentSlide("Cost: the same Big-O, very different constants", "Analysis");
const ops = [
  [{ text: "Decoder", options: { bold: true } }, { text: "Emission evals", options: { bold: true } }, { text: "Transition checks", options: { bold: true } }, { text: "Space", options: { bold: true } }],
  ["Naive", "TF", "0", "O(T)"],
  ["Viterbi (banded)", "TF", "(T−1)(3F−2)", "O(TF)"],
  ["Viterbi (dense)", "TF", "(T−1)F²", "O(TF)"],
  ["Posterior", "TF", "2 × banded", "O(TF)"],
];
s.addTable(ops, {
  x: MX, y: 1.55, w: 6.0, colW: [1.9, 1.35, 1.65, 1.1], fontSize: 13, color: HEX.dk1, rowH: 0.42,
  border: { type: "solid", pt: 0.5, color: "DDE3E8" }, fill: { color: "FFFFFF" }, margin: [0.04, 0.08, 0.04, 0.08],
  objectName: nm("ops-table"),
});
s.addText(
  bullets([
    "Counts are exact (asserted in tests); timings only support them",
    `Decoder work alone: Viterbi ≈ ${Math.round(Math.min(...rtPre.map((r) => num(r.Viterbi_over_Naive))))}–${Math.round(Math.max(...rtPre.map((r) => num(r.Viterbi_over_Naive))))}× naive, flat in F (both O(TF))`,
    `End to end: only ${Math.min(...endToEnd).toFixed(2)}–${Math.max(...endToEnd).toFixed(2)}× naive, because evaluating TF emissions dominates both`,
    `Dense O(TF²) is ${num(denseMax.Dense_over_Banded).toFixed(1)}× slower than banded at F = ${denseMax.Floor_Count}`,
  ]),
  { x: MX, y: 3.9, w: 6.0, h: 2.6, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: nm("cost-bullets") }
);
const Fs = rtPre.map((r) => String(r.Floor_Count));
s.addChart(pres.charts.LINE, [
  { name: "Naive", labels: Fs, values: rtPre.map((r) => num(r.Naive_ms)) },
  { name: "Viterbi (banded)", labels: Fs, values: rtPre.map((r) => num(r.Viterbi_ms)) },
  { name: "Viterbi (dense)", labels: Fs, values: rtPre.map((r) => num(r.Viterbi_Dense_ms)) },
], {
  x: 6.95, y: 1.45, w: 5.8, h: 5.1, ...CHART_BASE(),
  chartColors: [DEC.Naive, DEC.Viterbi, "C0392B"], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 7,
  valAxisLogScaleBase: 10, valAxisLabelFormatCode: "0.0#",
  showTitle: true, title: `Decoder-only time per trip, T = ${Tmax} (log scale)`,
  showCatAxisTitle: true, catAxisTitle: "Floors F", showValAxisTitle: true, valAxisTitle: "ms per trip",
  showLegend: true, legendPos: "b", objectName: nm("runtime-chart"),
});
s.addNotes(
  "[Cornelius] Both naive and banded Viterbi are O(TF). We count operations exactly, and the tests assert the formulas. " +
  "With emissions precomputed, Viterbi's own work is a constant factor above naive, and that factor does not grow with F. " +
  "End to end, the expensive part is evaluating the Gaussian emission densities, which both algorithms must do T times F times, so Viterbi is only about a third slower. " +
  "The red line is textbook dense Viterbi: its gap grows linearly with F, which is what the banded structure saves."
);

// ======================================================================
// 9. Section: results
// ======================================================================
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Results" });
s.addText("What the experiments show", { placeholder: "title" });
s.addText(`${S.cells} sweep cells × ${S.trials} trials, plus four targeted experiments (200 paired trials each)`, { placeholder: "body" });
["P3", "P2", "P1"].forEach((lab, i) => badge(s, 11.0, 1.9 + i * 1.18, 0.95, lab, i === 0 ? HEX.accent1 : "2E3B46"));
s.addNotes("[Levi] Now the evidence. Every number is a mean over seeded Monte Carlo trials; the report gives 95% confidence intervals, which are all within about one percentage point.");

// ======================================================================
// 10. Accuracy vs noise
// ======================================================================
s = contentSlide("Sequence decoding pulls ahead as sensors get noisier", "Results");
const ratios = noiseRatio.map((r) => r.Noise_Ratio);
s.addChart(pres.charts.LINE,
  lineSeries(["Viterbi", "Posterior", "Greedy", "Naive"], ratios, (n) => noiseRatio.map((r) => num(r[`${n}_Acc`]))),
  {
    x: MX, y: 1.45, w: 7.6, h: 5.1, ...CHART_BASE(),
    chartColors: [DEC.Viterbi, DEC.Posterior, DEC.Greedy, DEC.Naive], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    valAxisMinVal: 0.2, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%",
    showTitle: true, title: "Timestep accuracy (F = 5, T = 100)",
    showCatAxisTitle: true, catAxisTitle: "Pressure noise ÷ one floor of pressure (σ ÷ 0.36 hPa)",
    showValAxisTitle: true, valAxisTitle: "Timestep accuracy",
    showLegend: true, legendPos: "b", objectName: nm("noise-chart"),
  });
const rx = 8.65;
stat(s, rx, 1.5, 4.1, `+${(100 * (S.vitHigh - S.naiveHigh)).toFixed(0)} pp`, `Viterbi over naive in the high-noise sweep cells (${pct(S.vitHigh)} vs ${pct(S.naiveHigh)})`, HEX.accent1);
stat(s, rx, 3.15, 4.1, `+${(100 * (S.postHigh - S.vitHigh)).toFixed(1)} pp`, "Posterior over Viterbi on per-step accuracy, the metric posterior decoding optimizes", "B07800");
stat(s, rx, 4.8, 4.1, pct(S.greedyHigh, 0), `Greedy at high noise, about naive's ${pct(S.naiveHigh, 0)}: knowing A is not enough without lookahead`, HEX.accent3);
s.addNotes(
  "[Levi] At low noise every method is near-perfect, so there is nothing to gain. As noise approaches one floor's worth of pressure, naive collapses and Viterbi holds up. " +
  "Posterior decoding is slightly better than Viterbi on per-step accuracy. That's expected from theory: it maximizes the expected number of correct steps. " +
  "Greedy has the same model as Viterbi but no lookahead, and it ends up no better than naive at high noise. So the gain comes from optimizing over the whole sequence."
);

// ======================================================================
// 11. Physical validity
// ======================================================================
s = contentSlide("Per-step decoding produces impossible paths", "Results");
stat(s, MX, 1.6, 3.6, pct(S.naiveValidHigh), "of naive paths are fully valid at high noise", HEX.accent2);
stat(s, MX, 3.3, 3.6, S.naiveJumps[2].toFixed(0), "illegal jumps (|Δ floor| > 1) per 100 steps for naive at high noise", HEX.accent2);
stat(s, MX, 5.0, 3.6, "100%", "valid for Viterbi and greedy, by construction, not by luck", HEX.accent1);
s.addChart(pres.charts.BAR, [
  { name: "Naive illegal jumps per 100 steps", labels: ["Low", "Medium", "High"], values: S.naiveJumps.map((v) => +v.toFixed(2)) },
], {
  x: 4.8, y: 1.45, w: 7.95, h: 5.1, barDir: "col", ...CHART_BASE(),
  chartColors: [DEC.Naive], showLegend: false, barGapWidthPct: 80,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelColor: HEX.dk1, dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
  showTitle: true, title: "Naive: illegal floor jumps per 100 steps, by noise tier",
  showCatAxisTitle: true, catAxisTitle: "Noise tier", objectName: nm("jumps-chart"),
});
s.addNotes(
  "[Levi] Viterbi's 100% validity is a structural guarantee: it can only follow transitions with nonzero probability. We don't count it as an experimental win. " +
  "The measurable part is how badly naive breaks the constraint: at high noise almost every naive path contains an impossible jump. " +
  `Posterior decoding can break it in principle, but in our runs ${pct(S.postValidHigh)} of its high-noise paths were valid.`
);

// ======================================================================
// 12. Dwell time
// ======================================================================
s = contentSlide("The longer cars stay on a floor, the more Viterbi gains", "Results");
const dwLabels = dwell.filter((r) => r.Noise_Level === "medium").map((r) => `${num(r.Expected_Dwell_Steps).toFixed(r.Expected_Dwell_Steps.includes(".") && !r.Expected_Dwell_Steps.endsWith(".0") ? 1 : 0)}`);
s.addChart(pres.charts.BAR, ["medium", "high"].map((n) => ({
  name: `${n[0].toUpperCase()}${n.slice(1)} noise`, labels: dwLabels,
  values: dwell.filter((r) => r.Noise_Level === n).map((r) => num(r.Vit_minus_Naive_pp)),
})), {
  x: MX, y: 1.45, w: 7.6, h: 5.1, barDir: "col", ...CHART_BASE(),
  chartColors: [HEX.accent1, "1C4F8C"], barGapWidthPct: 60,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelColor: HEX.dk1, dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt",
  showTitle: true, title: "Viterbi − naive accuracy (percentage points)",
  showCatAxisTitle: true, catAxisTitle: "Expected steps spent on a floor, 1 / (1 − P(stay))",
  showLegend: true, legendPos: "b", objectName: nm("dwell-chart"),
});
s.addText(
  bullets([
    "Naive ignores A, so its accuracy barely moves",
    "Viterbi pools every reading from a floor visit, so longer visits mean more evidence",
    "Our default simulator changes floor every ~3–4 steps: close to the least favorable case for Viterbi",
  ]),
  { x: 8.65, y: 1.6, w: 4.1, h: 4.6, fontSize: 16, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: nm("dwell-bullets") }
);
s.addNotes(
  "[Cornelius] This answers 'under what conditions'. We vary how sticky floors are, with the decoder's model matched. " +
  "The benefit roughly triples as dwell time grows, because the sequence model can average over a whole floor visit. Real parking trips probably sit on the right of this chart, but that's an assumption, not something we measured."
);

// ======================================================================
// 13. Model mismatch
// ======================================================================
s = contentSlide("When the model is wrong, the advantage shrinks", "Results");
const mmHigh = mismatch.filter((r) => r.Mismatch === "transition (high noise)");
const stayLabels = mmHigh.map((r) => r.Decoder_Setting.replace("stay=", ""));
s.addChart(pres.charts.LINE,
  lineSeries(["Viterbi", "Posterior", "Greedy", "Naive"], stayLabels, (n) => mmHigh.map((r) => num(r[`${n}_Acc`]))),
  {
    x: MX, y: 1.45, w: 7.6, h: 5.1, ...CHART_BASE(),
    chartColors: [DEC.Viterbi, DEC.Posterior, DEC.Greedy, DEC.Naive], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisLabelFormatCode: "0%",
    showTitle: true, title: "High noise; true P(stay) = 0.70",
    showCatAxisTitle: true, catAxisTitle: "P(stay) assumed by the decoder",
    showValAxisTitle: true, valAxisTitle: "Timestep accuracy",
    showLegend: true, legendPos: "b", objectName: nm("mismatch-chart"),
  });
const mm = (t, d) => mismatch.find((r) => r.Mismatch === "noise" && r.True_Setting === t && r.Decoder_Setting === d);
const lowHigh = mm("low", "high");
s.addText(
  bullets([
    "Viterbi loses accuracy under every wrong model we tried",
    "It still beats naive in every case with medium or high true noise",
    `Exception: true noise low, decoder assumes high → Viterbi ${pct(num(lowHigh.Viterbi_Acc), 0)} vs naive ${pct(num(lowHigh.Naive_Acc), 0)}. Over-estimating noise makes it over-trust A`,
    "Greedy collapses when A is too sticky: it can never undo an early choice",
  ]),
  { x: 8.65, y: 1.6, w: 4.1, h: 4.9, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: nm("mm-bullets") }
);
s.addNotes(
  "[Levi] Everything so far gave the decoder the simulator's true parameters. Here we deliberately give it the wrong transition matrix or the wrong noise level. " +
  "Viterbi degrades gracefully and usually still beats naive. The one failure: if sensors are actually precise but the decoder thinks they're noisy, it trusts its transition model too much and does worse than naive."
);

// ======================================================================
// 14. Dropout
// ======================================================================
s = contentSlide("GPS dropout: how long it's out matters, not how", "Results");
const dm = dropout.filter((r) => r.Noise_Level === "medium");
const d0 = dm.find((r) => r.GPS_Dropout_Rate === "0.0");
const d1 = dm.find((r) => r.GPS_Dropout_Rate === "1.0");
s.addChart(pres.charts.BAR, [
  { name: "GPS always available", labels: ["Roof steps", "Indoor steps"], values: [num(d0.Viterbi_Roof_Acc), num(d0.Viterbi_Indoor_Acc)] },
  { name: "GPS never available", labels: ["Roof steps", "Indoor steps"], values: [num(d1.Viterbi_Roof_Acc), num(d1.Viterbi_Indoor_Acc)] },
], {
  x: MX, y: 2.0, w: 6.2, h: 4.6, barDir: "col", ...CHART_BASE(),
  chartColors: [HEX.accent1, "9CC3EE"], barGapWidthPct: 60,
  valAxisMinVal: 0.5, valAxisMaxVal: 1.04, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0%",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0%", dataLabelColor: HEX.dk1, dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt",
  showTitle: false, showLegend: true, legendPos: "b", objectName: nm("dropout-chart"),
});
text(s, "Viterbi accuracy, medium noise", { x: MX, y: 1.6, w: 6.2, h: 0.4, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
const burst = dm.find((r) => r.GPS_Dropout_Rate === "0.3" && r.GPS_Dropout_Duration === "5");
const iid = dm.find((r) => r.GPS_Dropout_Rate === "0.6" && r.GPS_Dropout_Duration === "1");
const ex = 7.25;
text(s, "Same coverage, same accuracy", { x: ex, y: 1.6, w: 5.5, h: 0.45, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
[[burst, "5-step bursts, p = 0.3"], [iid, "i.i.d. single steps, p = 0.6"]].forEach(([r, lab], i) => {
  const y = 2.2 + i * 1.3;
  card(s, ex, y, 5.5, 1.1);
  text(s, lab, { x: ex + 0.3, y: y + 0.15, w: 3.2, h: 0.4, fontSize: 15, bold: true });
  text(s, `${pct(num(r.Effective_Dropout_Frac), 0)} of steps without GPS`, { x: ex + 0.3, y: y + 0.58, w: 3.2, h: 0.4, fontSize: 13, color: C.text2 });
  text(s, pct(num(r.Viterbi_Acc)), { x: ex + 3.6, y: y + 0.15, w: 1.7, h: 0.8, fontSize: 28, bold: true, color: C.accent1, align: "right", valign: "middle", fontFace: THEME.headFontFace });
});
s.addText(
  bullets([
    "GPS only separates the roof from covered floors, so dropout mostly costs roof accuracy",
    "Each dropout step is just an uninformative GPS reading, so burst shape has no separate effect",
  ]),
  { x: ex, y: 4.95, w: 5.5, h: 1.6, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: nm("dropout-bullets") }
);
s.addNotes(
  "[Levi] The professor asked us to vary dropout duration. In the main sweep it barely changed the averages, and this experiment explains why. " +
  "Losing GPS entirely costs about six points on roof steps but under two on indoor steps, because only pressure tells indoor floors apart. " +
  "And when two settings leave GPS out for the same fraction of the trip, bursty or not, accuracy is the same: what matters is coverage."
);

// ======================================================================
// 15. Tradeoffs and limitations
// ======================================================================
pres.addSection({ title: "Conclusion" });
s = contentSlide("Tradeoffs and limitations", "Conclusion");
const tw = (W - 2 * MX - 0.3) / 2;
[
  ["Sequence decoding is worth it when…", HEX.accent1, [
    "Readings are ambiguous (noise near one floor's worth of pressure)",
    "Floors persist for several steps",
    "The model is roughly right",
    "Physically valid paths matter (Viterbi guarantees them)",
  ]],
  ["…and less attractive when", HEX.accent2, [
    "Sensors already separate floors (every method ≈ 100%)",
    "Floor changes are rapid and unpredictable",
    "The decoder over-estimates noise",
    "Only per-step accuracy matters: posterior decoding does slightly better",
  ]],
].forEach(([h, col, pts], i) => {
  const x = MX + i * (tw + 0.3);
  card(s, x, 1.55, tw, 3.15);
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.8, w: 0.36, h: 0.36, fill: { color: col }, line: { color: col }, objectName: nm("dot") });
  text(s, h, { x: x + 0.8, y: 1.76, w: tw - 1.1, h: 0.45, fontSize: 18, bold: true, fontFace: THEME.headFontFace, valign: "middle" });
  s.addText(bullets(pts), { x: x + 0.3, y: 2.4, w: tw - 0.6, h: 2.2, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: nm("tradeoff") });
});
text(s, "Limitations", { x: MX, y: 4.95, w: 6, h: 0.4, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
s.addText(
  bullets([
    "Simulated sensors only; no real garage traces, so no claims about deployed accuracy",
    "No barometric drift, floor-independent GPS dropout, discrete timesteps",
    "Model parameters are given, not learned (Baum-Welch would be the next step)",
  ]),
  { x: MX, y: 5.4, w: W - 2 * MX, h: 1.35, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: nm("limits") }
);
s.addNotes(
  "[Cornelius] Summarizing the tradeoff. Our conclusions are about algorithm behavior under the stated simulation assumptions. " +
  "The biggest missing pieces for a real system would be pressure drift and learning the model from data."
);

// ======================================================================
// 16. Conclusion
// ======================================================================
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Conclusion" });
s.addText("Answers to our three questions", { placeholder: "title" });
s.addText("github.com/LevronC/Floor---Level-Localization", { placeholder: "body" });
const aw = (W - 2 * MX - 2 * 0.3) / 3;
[
  ["1", "Information", "Viterbi adds the transition model and every other reading. The gain comes from optimizing the whole path, not just from knowing A."],
  ["2", "Cost", `Same O(TF) as naive when A is banded, about ${Math.min(...endToEnd).toFixed(1)}× the time end to end. A dense A would cost O(TF²).`],
  ["3", "Benefit", `Up to +${(100 * (S.vitHigh - S.naiveHigh)).toFixed(0)} pp at high noise and growing with dwell time. Smaller under a wrong model; none when sensors are precise.`],
].forEach(([n, h, b], i) => {
  const x = MX + i * (aw + 0.3);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.7, w: aw, h: 3.0, rectRadius: 0.08, fill: { color: "2E3B46" }, line: { color: "2E3B46" }, objectName: nm("answer") });
  badge(s, x + 0.3, 2.0, 0.7, n, HEX.accent4, { fontSize: 18, color: HEX.dk1 });
  text(s, h, { x: x + 1.2, y: 2.12, w: aw - 1.5, h: 0.45, fontSize: 20, bold: true, color: "FFFFFF", fontFace: THEME.headFontFace });
  text(s, b, { x: x + 0.3, y: 3.0, w: aw - 0.6, h: 1.55, fontSize: 16, color: "E6EDF3" });
});
text(s, "Questions?", { x: MX, y: 5.3, w: 6, h: 0.55, fontSize: 24, bold: true, color: "FFFFFF", fontFace: THEME.headFontFace });
s.addNotes(
  "[Both] Information: the transition model plus all readings, used through global optimization. Cost: linear in T and F for a banded garage, about a third more time in practice. " +
  "Benefit: large when readings are ambiguous and floors persist, smaller when the model is wrong. Happy to take questions on the recurrence, the proof, or the simulator."
);

// ---------- write + theme colors ----------
async function applyThemeColors(file) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const p = "ppt/theme/theme1.xml";
  let xml = await zip.file(p).async("string");
  const slot = (k) => `<a:${k}><a:srgbClr val="${THEME.colors[k]}"/></a:${k}>`;
  const order = ["dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3", "accent4", "accent5", "accent6", "hlink", "folHlink"];
  xml = xml.replace(/<a:clrScheme[^>]*>[\s\S]*?<\/a:clrScheme>/, `<a:clrScheme name="${THEME.name}">${order.map(slot).join("")}</a:clrScheme>`);
  xml = xml.replace(/(<a:theme[^>]*\sname=")[^"]*(")/, `$1${THEME.name}$2`);
  zip.file(p, xml);
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyThemeColors(OUT);
  console.log(`Wrote ${OUT}`);
})();
