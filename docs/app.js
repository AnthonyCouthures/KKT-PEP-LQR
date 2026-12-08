/* Interactive companion of "Exact worst-case analysis of finite-horizon LQR via performance
 * estimation". Plain JavaScript, no dependencies, works from a web server or from the disk.
 *
 * The SDPs are not solved here: the page shows the stored worst cases of the paper's sweeps
 * (docs/data/*.js, written by `python -m kkt_pep.web`). The closed forms of the paper and the
 * Riccati recursion are computed in the browser (ports of kkt_pep/closed_forms.py and lqr.py).
 *
 * Use: <link rel="stylesheet" href="app.css"> <div id="kkt-pep-app"></div> <script src="app.js"></script>.
 * The data is read from data/ next to this file; a ?v=... on the script URL is passed on to the data files
 * (cache busting). Colors are CSS variables (see app.css), so a host site can theme the explorer.
 */
"use strict";
(() => {

// =============================================================== data loading
const SCRIPT_URL = new URL(document.currentScript.src, location.href);
const DATA_URL = name => new URL(`data/${name}.js${SCRIPT_URL.search}`, SCRIPT_URL).href;
const loaded = {};
function loadSweep(name) {
  if (!loaded[name]) {
    loaded[name] = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = DATA_URL(name);
      s.onload = () => resolve(window.KKT_PEP_DATA[name]);
      s.onerror = () => reject(new Error(`could not load ${s.src}`));
      document.head.appendChild(s);
    });
  }
  return loaded[name];
}

const close = (a, b) => Math.abs(a - b) < 1e-9;
function findRecord(records, params) {
  return records.find(r => Object.entries(params).every(([k, v]) => close(r.params[k], v)));
}
const unique = xs => [...new Set(xs)].sort((a, b) => a - b);

// =============================================================== closed forms (Sec. IV-V)
const CF = {
  /** Delay-line factor c_N(L_A, s/q), Eq. (16). */
  c(N, LA, sq = 1) {
    let v = 0;
    for (let j = 0; j <= N - 2; j++) v += LA ** (2 * j);
    return v + sq * LA ** (2 * (N - 1));
  },
  /** Theorem 2: sup ||x_1||^2 / ||x_0||^2. */
  firstStep(N, LA, LB = 1, q = 1, r = 1, s = 1) {
    if (N === 1) return LA ** 2;
    const c = CF.c(N, LA, s / q), k = q / r * LB ** 2;
    return LA ** 2 * (c + 1) * (k * (c + 1) + 4) / (4 * (k * c + c + 1));
  },
  /** Proposition 2, Eq. (19): horizon-independent upper bound. */
  anisoUpper(mu, L) { return mu === L ? 0 : (L - mu) ** 2 / (4 * (mu * L - 1)); },
  /** Proposition 2, Eq. (20): delay-line realization, a lower bound (L_A = 1). */
  anisoLower(N, mu, L, LB = 1, r = 1) {
    return mu === L ? 0 : (L - mu) ** 2 / (4 * (mu * L - 1 + r / (N * LB ** 2) * (mu + L - 2)));
  },
  /** Theorem 3: maximizer tau* of Eq. (24). */
  tauStar(cN, cM) { return (Math.sqrt((cM + cN) ** 2 + 12 * cM * cN) - (cM + cN)) / (6 * cM * cN); },
  /** Theorem 3: sup ||u_0^(N) - u_0^(M)||^2 / ||x_0||^2, tight when L_B >= b. */
  horizon(N, M, LA, q = 1, r = 1, s = 1) {
    const cN = CF.c(N, LA, s / q), cM = CF.c(M, LA, s / q), t = CF.tauStar(cN, cM);
    return q / r * LA ** 2 * t * (cM - cN) ** 2 / ((1 + t * cM) ** 2 * (1 + t * cN) ** 2);
  },
  /** Theorem 3: actuator norm b of the delay-line realization (22). */
  horizonB(N, M, LA, q = 1, r = 1, s = 1) {
    return Math.sqrt(r / q * CF.tauStar(CF.c(N, LA, s / q), CF.c(M, LA, s / q)));
  },
};

// =============================================================== linear algebra and LQR
const LA = {
  zeros: (r, c) => Array.from({ length: r }, () => new Array(c).fill(0)),
  eye: (n, d = 1) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? d : 0))),
  T: A => A[0].map((_, j) => A.map(row => row[j])),
  mul(A, B) {
    const C = LA.zeros(A.length, B[0].length);
    for (let i = 0; i < A.length; i++)
      for (let k = 0; k < B.length; k++) {
        const a = A[i][k];
        if (a) for (let j = 0; j < B[0].length; j++) C[i][j] += a * B[k][j];
      }
    return C;
  },
  add: (A, B) => A.map((row, i) => row.map((v, j) => v + B[i][j])),
  mv: (A, x) => A.map(row => row.reduce((s, v, j) => s + v * x[j], 0)),
  dot: (x, y) => x.reduce((s, v, i) => s + v * y[i], 0),
  /** Solve M X = Y (Gaussian elimination with partial pivoting). */
  solve(M, Y) {
    const n = M.length, A = M.map((row, i) => [...row, ...Y[i]]), w = A[0].length;
    for (let k = 0; k < n; k++) {
      let p = k;
      for (let i = k + 1; i < n; i++) if (Math.abs(A[i][k]) > Math.abs(A[p][k])) p = i;
      [A[k], A[p]] = [A[p], A[k]];
      for (let i = k + 1; i < n; i++) {
        const f = A[i][k] / A[k][k];
        for (let j = k; j < w; j++) A[i][j] -= f * A[k][j];
      }
    }
    const X = LA.zeros(n, w - n);
    for (let i = n - 1; i >= 0; i--)
      for (let j = 0; j < w - n; j++) {
        let s = A[i][n + j];
        for (let k = i + 1; k < n; k++) s -= A[i][k] * X[k][j];
        X[i][j] = s / A[i][i];
      }
    return X;
  },
  /** Eigenvalues and eigenvectors (columns of V) of a symmetric matrix, cyclic Jacobi. */
  eigSym(S) {
    const n = S.length, A = S.map(r => [...r]), V = LA.eye(n);
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] ** 2;
      if (off < 1e-24) break;
      for (let p = 0; p < n; p++)
        for (let q = p + 1; q < n; q++) {
          if (Math.abs(A[p][q]) < 1e-300) continue;
          const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
          const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
          const c = 1 / Math.sqrt(t * t + 1), s = t * c;
          for (let k = 0; k < n; k++) {
            const akp = A[k][p], akq = A[k][q];
            A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
          }
          for (let k = 0; k < n; k++) {
            const apk = A[p][k], aqk = A[q][k];
            A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
          }
          for (let k = 0; k < n; k++) {
            const vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
          }
        }
    }
    return { values: A.map((r, i) => r[i]), V };
  },
  /** Spectral norm ||A||_2. */
  norm2(A) { return Math.sqrt(Math.max(0, ...LA.eigSym(LA.mul(LA.T(A), A)).values)); },
};

/** Gains K_0..K_{N-1} of the backward Riccati recursion (3), u_t = K_t x_t (Q = qI, S = sI, R = rI). */
function riccatiGains(A, B, N, q = 1, s = 1, r = 1) {
  const n = A.length, m = B[0].length, BT = LA.T(B), AT = LA.T(A), K = new Array(N);
  let P = LA.eye(n, s);
  for (let t = N - 1; t >= 0; t--) {
    const BTP = LA.mul(BT, P);
    K[t] = LA.solve(LA.add(LA.eye(m, r), LA.mul(BTP, B)), LA.mul(BTP, A)).map(row => row.map(v => -v));
    P = LA.add(LA.eye(n, q), LA.mul(LA.mul(AT, P), LA.add(A, LA.mul(B, K[t]))));
  }
  return K;
}

/** Optimal LQR trajectory of horizon N from x0: {x: [x_0..x_N], u: [u_0..u_{N-1}]}. */
function lqr(A, B, x0, N) {
  const K = riccatiGains(A, B, N), x = [x0], u = [];
  for (let t = 0; t < N; t++) {
    u.push(LA.mv(K[t], x[t]));
    x.push(LA.add([LA.mv(A, x[t])], [LA.mv(B, u[t])])[0]);
  }
  return { x, u };
}

/** The criteria are ||L x0||^2 for a linear map L: worst x0 = top eigenvector of L^T L. */
const CRITERIA = {
  first_step: { label: "first-step amplification ‖x₁‖²", out: (A, B, x0, N) => lqr(A, B, x0, N).x[1] },
  ringing: {
    label: "actuator ringing Σ‖u_{t+1} − u_t‖²",
    out(A, B, x0, N) {
      const u = lqr(A, B, x0, N).u;
      return u.slice(1).flatMap((ut, t) => ut.map((v, i) => v - u[t][i]));
    },
  },
  horizon: {
    label: "horizon sensitivity ‖u₀⁽ᴺ⁾ − u₀⁽ᴹ⁾‖², M = N + 4",
    out(A, B, x0, N) {
      const uN = lqr(A, B, x0, N).u[0], uM = lqr(A, B, x0, N + 4).u[0];
      return uN.map((v, i) => v - uM[i]);
    },
  },
};

function worstInitialState(A, B, N, criterion) {
  const n = A.length, f = CRITERIA[criterion].out;
  const Y = LA.eye(n).map(e => f(A, B, e, N));
  const G = Y.map(yi => Y.map(yj => LA.dot(yi, yj)));
  const { values, V } = LA.eigSym(G);
  const k = values.indexOf(Math.max(...values));
  let x0 = V.map(row => row[k]);
  if (x0.reduce((s, v) => s + v, 0) < 0) x0 = x0.map(v => -v);
  return { value: values[k], x0 };
}

// =============================================================== formatting and DOM helpers
function fmt(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (v !== 0 && Math.abs(v) < 0.01) return v.toExponential(digits - 1).replace("e", "·10^");
  return v.toFixed(digits);
}
const fmtParam = v => (Number.isInteger(v) ? String(v) : String(+v.toFixed(4)));

/** Labels write subscripts as x_t or u_{t+1}: as HTML (<sub>) or as SVG text (tspan). */
const SUB = /_(\{[^}]*\}|[^\s{])/g;
const subText = m => (m[1] === "{" ? m.slice(2, -1) : m.slice(1));
const htmlLabel = s => s.replace(SUB, m => `<sub>${subText(m)}</sub>`);
const svgLabel = s => s.replace(SUB, m => `<tspan baseline-shift="sub" style="font-size:8.5px">${subText(m)}</tspan>`);

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "html") el.innerHTML = v;
    else el.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) el.append(c);
  return el;
}

function niceTicks(lo, hi, count = 5) {
  if (hi - lo < 1e-12) { lo -= 0.5; hi += 0.5; }
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) ticks.push(+v.toFixed(10));
  return { ticks, step };
}

// =============================================================== chart components
const DASH = { solid: "", dashed: "6 4", dotted: "1.5 3.5" };

function legendKey(item) {
  const svg = item.kind === "points"
    ? `<svg width="12" height="12" viewBox="0 0 12 12"><circle cx="6" cy="6" r="4" style="fill:var(--kkt-${item.color})"/></svg>`
    : `<svg width="22" height="10" viewBox="0 0 22 10"><line x1="1" y1="5" x2="21" y2="5" stroke-linecap="round"
         style="stroke:var(--kkt-${item.color});stroke-width:2;stroke-dasharray:${DASH[item.dash || "solid"]}"/>
         ${item.kind === "linepoints" ? `<circle cx="11" cy="5" r="3.2" style="fill:var(--kkt-${item.color})"/>` : ""}</svg>`;
  return h("span", { class: "kkt-key", html: svg + `<span>${item.name}</span>` });
}

/**
 * Line / dot chart with hover crosshair and tooltip.
 * spec: {title, sub, xLabel, yLabel, series: [{name, color, kind: line|points|linepoints, dash, data: [[x, y]]}],
 *        refs: [{name, y, color, dash}], mark: {x, y, name}, yFrom0, xInteger, onPick(x), table}
 */
function lineChart(spec) {
  const W = 440, H = 260, m = { l: 54, r: 12, t: 10, b: 40 };
  const pts = spec.series.flatMap(s => s.data);
  const xsAll = pts.map(p => p[0]), ysAll = pts.map(p => p[1]).concat((spec.refs || []).map(r => r.y));
  if (spec.mark) { xsAll.push(spec.mark.x); ysAll.push(spec.mark.y); }
  let [x0, x1] = [Math.min(...xsAll), Math.max(...xsAll)];
  const xpad = (x1 - x0 || 1) * 0.04; x0 -= xpad; x1 += xpad;
  let y0 = spec.yFrom0 ? Math.min(0, ...ysAll) : Math.min(...ysAll), y1 = Math.max(...ysAll);
  const ypad = (y1 - y0 || 1) * 0.08; if (!spec.yFrom0) y0 -= ypad; y1 += ypad;
  const yt = niceTicks(y0, y1, 5);
  y0 = Math.min(y0, yt.ticks[0]); y1 = Math.max(y1, yt.ticks[yt.ticks.length - 1]);
  const xt = spec.xInteger
    ? niceTicks(Math.ceil(x0), Math.floor(x1), 6).ticks.filter(v => Number.isInteger(v))
    : niceTicks(x0, x1, 6).ticks;
  const X = x => m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = y => H - m.b - (y - y0) / (y1 - y0) * (H - m.t - m.b);

  let g = "";
  for (const t of yt.ticks) if (t >= y0 - 1e-12 && t <= y1 + 1e-12)
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" style="stroke:var(--kkt-grid);stroke-width:1"/>
          <text x="${m.l - 6}" y="${Y(t) + 3.5}" text-anchor="end">${+t.toFixed(6)}</text>`;
  for (const t of xt) if (t >= x0 && t <= x1)
    g += `<text x="${X(t)}" y="${H - m.b + 16}" text-anchor="middle">${+t.toFixed(6)}</text>`;
  g += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" style="stroke:var(--kkt-axis);stroke-width:1"/>`;
  g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle">${svgLabel(spec.xLabel)}</text>`;
  g += `<text transform="translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${svgLabel(spec.yLabel)}</text>`;
  for (const r of spec.refs || [])
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(r.y)}" y2="${Y(r.y)}" stroke-linecap="round"
            style="stroke:var(--kkt-${r.color});stroke-width:1.5;stroke-dasharray:${DASH[r.dash || "dashed"]}"/>`;
  for (const s of spec.series) {
    if (s.kind !== "points") {
      const d = s.data.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join("");
      g += `<path d="${d}" fill="none" stroke-linejoin="round" stroke-linecap="round"
              style="stroke:var(--kkt-${s.color});stroke-width:2;stroke-dasharray:${DASH[s.dash || "solid"]}"/>`;
    }
    if (s.kind !== "line")
      for (const p of s.data)
        g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${s.kind === "points" ? 4.2 : 3.4}"
                style="fill:var(--kkt-${s.color});stroke:var(--kkt-surface);stroke-width:2"/>`;
  }
  if (spec.mark)
    g += `<circle cx="${X(spec.mark.x)}" cy="${Y(spec.mark.y)}" r="7.5"
            style="fill:var(--kkt-red);stroke:var(--kkt-surface);stroke-width:2.5"/>
          <circle cx="${X(spec.mark.x)}" cy="${Y(spec.mark.y)}" r="10.5" fill="none" style="stroke:var(--kkt-red);stroke-width:1.2"/>`;
  g += `<line class="cross" y1="${m.t}" y2="${H - m.b}" style="stroke:var(--kkt-axis);stroke-width:1;display:none"/>`;
  g += `<rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"
          style="cursor:${spec.onPick ? "pointer" : "crosshair"}"/>`;

  const legendItems = spec.series.map(s => ({ name: s.name, color: s.color, kind: s.kind, dash: s.dash }))
    .concat((spec.refs || []).map(r => ({ name: r.name, color: r.color, kind: "line", dash: r.dash || "dashed" })));
  if (spec.mark) legendItems.push({ name: spec.mark.name, color: "red", kind: "points" });
  const tip = h("div", { class: "kkt-tip" });
  const svgWrap = h("div", { html: `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${spec.title}">${g}</svg>` });
  const box = h("div", { class: "kkt-chart" }, h("div", { class: "kkt-chart-title" }, spec.title), h("div", { class: "kkt-chart-sub", html: spec.sub || "" }),
                h("div", { class: "kkt-legend" }, legendItems.map(legendKey)), svgWrap, tip);

  // hover: crosshair at the nearest x carrying data, tooltip with every series there
  const svg = svgWrap.querySelector("svg"), cross = svg.querySelector(".cross"), hit = svg.querySelector(".hit");
  const xs = unique(xsAll);
  const nearestX = evt => {
    const r = svg.getBoundingClientRect(), px = (evt.clientX - r.left) / r.width * W;
    const xv = x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
    return xs.reduce((a, b) => (Math.abs(b - xv) < Math.abs(a - xv) ? b : a));
  };
  hit.addEventListener("mousemove", evt => {
    const xv = nearestX(evt);
    cross.setAttribute("x1", X(xv)); cross.setAttribute("x2", X(xv)); cross.style.display = "";
    const rows = spec.series.map(s => [s, s.data.find(p => close(p[0], xv))]).filter(([, p]) => p);
    tip.innerHTML = `<div><b>${htmlLabel(spec.xLabel)} = ${fmtParam(xv)}</b></div>` + rows.map(([s, p]) =>
      `<div class="kkt-tip-row">${legendKey(s).innerHTML.split("<span>")[0]}<span>${s.name}</span><span class="kkt-tip-num">${fmt(p[1])}</span></div>`).join("");
    const r = box.getBoundingClientRect(), sr = svg.getBoundingClientRect();
    tip.style.display = "block";
    const left = sr.left - r.left + X(xv) / W * sr.width + 14;
    tip.style.left = `${Math.min(left, r.width - tip.offsetWidth - 6)}px`;
    tip.style.top = `${evt.clientY - r.top + 12}px`;
  });
  hit.addEventListener("mouseleave", () => { cross.style.display = "none"; tip.style.display = "none"; });
  if (spec.onPick) hit.addEventListener("click", evt => spec.onPick(nearestX(evt)));

  if (spec.table) {
    const xsT = unique(spec.series.flatMap(s => s.data.map(p => p[0])));
    const head = h("tr", {}, h("th", { html: htmlLabel(spec.xLabel) }), spec.series.map(s => h("th", { html: s.name })));
    const body = xsT.map(xv => h("tr", {}, h("td", {}, fmtParam(xv)),
      spec.series.map(s => { const p = s.data.find(q => close(q[0], xv)); return h("td", {}, p ? fmt(p[1]) : ""); })));
    box.append(h("details", {}, h("summary", {}, "Data table"), h("table", {}, h("thead", {}, head), h("tbody", {}, body))));
  }
  return box;
}

/** Diverging heatmap of [A* | B*] with per-cell tooltip and a color bar. */
function heatmap(M, n, title) {
  const rows = M.length, cols = M[0].length, cell = 10, W = cols * cell, Hm = rows * cell;
  const vmax = Math.max(1e-12, ...M.flat().map(Math.abs));
  // colors stay CSS expressions, so a theme switch of the host page recolors the map without a redraw
  const color = v => {
    const pct = Math.round(100 * Math.min(1, Math.abs(v) / vmax));
    return `color-mix(in srgb, var(--kkt-${v < 0 ? "blue" : "red"}) ${pct}%, var(--kkt-neutral))`;
  };
  let g = "";
  M.forEach((row, i) => row.forEach((v, j) => {
    g += `<rect x="${j * cell}" y="${i * cell}" width="${cell}" height="${cell}" style="fill:${color(v)}"/>`;
  }));
  g += `<line x1="${n * cell}" x2="${n * cell}" y1="-3" y2="${Hm + 3}" style="stroke:var(--kkt-ink);stroke-width:${Math.max(1, cell / 6)}"/>`;
  // the SVG is scaled to `width` px: size the color bar and its labels in screen pixels
  const width = Math.min(380, Math.max(150, cols * 28)), px = (W + 4) / width;
  const barY = Hm + 12 * px, barH = 8 * px, barW = W, fs = 11 * px, gid = `g${Math.random().toString(36).slice(2)}`;
  g += `<defs><linearGradient id="${gid}"><stop offset="0" style="stop-color:var(--kkt-blue)"/>
        <stop offset=".5" style="stop-color:var(--kkt-neutral)"/><stop offset="1" style="stop-color:var(--kkt-red)"/></linearGradient></defs>
        <rect x="0" y="${barY}" width="${barW}" height="${barH}" fill="url(#${gid})"/>
        <text x="0" y="${barY + barH + fs * 1.1}" style="font-size:${fs}px">${fmt(-vmax, 3)}</text>
        <text x="${barW / 2}" y="${barY + barH + fs * 1.1}" text-anchor="middle" style="font-size:${fs}px">0</text>
        <text x="${barW}" y="${barY + barH + fs * 1.1}" text-anchor="end" style="font-size:${fs}px">${fmt(vmax, 3)}</text>`;
  const Htot = barY + barH + fs * 1.5;
  const tip = h("div", { class: "kkt-tip" });
  const wrap = h("div", { html: `<svg viewBox="-2 -4 ${W + 4} ${Htot + 4}" style="max-width:${width}px" role="img"
                                   aria-label="${title}">${g}</svg>` });
  const box = h("div", { class: "kkt-chart" }, h("div", { class: "kkt-chart-title" }, title),
                h("div", { class: "kkt-chart-sub" }, `n = ${n}, m = ${cols - n}  ·  left of the bar: A*, right: B*`), wrap, tip);
  const svg = wrap.querySelector("svg");
  svg.addEventListener("mousemove", evt => {
    const r = svg.getBoundingClientRect(), sx = (W + 4) / r.width;
    const j = Math.floor(((evt.clientX - r.left) * sx - 2) / cell), i = Math.floor(((evt.clientY - r.top) * sx - 4) / cell);
    if (i < 0 || i >= rows || j < 0 || j >= cols) { tip.style.display = "none"; return; }
    const name = j < n ? `A*[${i + 1}, ${j + 1}]` : `B*[${i + 1}, ${j - n + 1}]`;
    tip.innerHTML = `${name} = <b>${fmt(M[i][j], 3)}</b>`;
    const br = box.getBoundingClientRect();
    tip.style.display = "block";
    tip.style.left = `${Math.min(evt.clientX - br.left + 12, br.width - tip.offsetWidth - 6)}px`;
    tip.style.top = `${evt.clientY - br.top + 12}px`;
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; });
  return box;
}

function tile(label, value, note) {
  return h("div", { class: "kkt-tile" }, h("div", { class: "kkt-tile-label" }, label), h("div", { class: "kkt-tile-value" }, value),
           note ? h("div", { class: "kkt-tile-note", html: note }) : null);
}

function plantTile(rec) {
  return tile("Worst-case plant", `n = ${rec.n}, m = ${rec.m}`, `‖A*‖ = ${fmt(rec.norm_A, 3)}, ‖B*‖ = ${fmt(rec.norm_B, 3)}`);
}

const series = (ys, from = 0) => ys.map((y, t) => [t + from, y]);

// =============================================================== the four examples
const EXAMPLES = {
  "first-step": {
    tab: "First-step amplification",
    sweep: "first_step",
    state: { L_A: 0.95, N: 8 },
    text: `<b>Sec. IV-A.</b> The plant is contractive (‖A‖ ≤ <i>L<sub>A</sub></i> ≤ 1), yet the optimal LQR input can
      push the state <i>away</i> from the origin at the first step. How large can ‖x₁‖² / ‖x₀‖² be?
      Try <i>L<sub>A</sub></i> = 0.9 and increase <i>N</i>: from <i>N</i> = 7 the controlled state x₁ is larger than x₀.
      <i>L<sub>A</sub></i> = 0.95, <i>N</i> = 8 is the paper's Fig. 3.`,
    controls: data => [
      { key: "L_A", label: "L<sub>A</sub>", type: "seg", values: unique(data.map(r => r.params.L_A)) },
      { key: "N", label: "N", type: "range", values: unique(data.map(r => r.params.N)) },
    ],
    view(st, data, set) {
      const rec = findRecord(data, { N: st.N, L_A: st.L_A });
      const rows = data.filter(r => close(r.params.L_A, st.L_A)).sort((a, b) => a.params.N - b.params.N);
      const thm = CF.firstStep(st.N, st.L_A);
      return {
        tiles: [
          tile("Exact worst case ρ* (SDP)", fmt(rec.value), `max ‖x₁‖²/‖x₀‖², so ‖x₁‖ ≤ ${fmt(Math.sqrt(rec.value), 3)} ‖x₀‖`),
          tile("Theorem 2 (closed form)", fmt(thm), "any dimension n, m"),
          tile("Riccati check on the plant", fmt(rec.verified), "certified lower bound"),
          plantTile(rec),
        ],
        charts: [
          lineChart({
            title: "Worst-case first-step amplification", sub: "click a point to select its horizon",
            xLabel: "horizon N", yLabel: "max ‖x₁‖² / ‖x₀‖²", xInteger: true, table: true,
            series: [
              { name: "Theorem 2", color: "blue", kind: "line", data: rows.map(r => [r.params.N, CF.firstStep(r.params.N, st.L_A)]) },
              { name: "SDP (stored)", color: "orange", kind: "points", data: rows.map(r => [r.params.N, r.value]) },
            ],
            refs: [{ name: "L<sub>A</sub>² (no input)", y: st.L_A ** 2, color: "gray", dash: "dashed" },
                   { name: "‖x₁‖ = ‖x₀‖", y: 1, color: "gray", dash: "dotted" }],
            mark: { x: st.N, y: rec.value, name: `this N` },
            onPick: N => set({ N }),
          }),
          lineChart({
            title: "Worst case in time", sub: `J* = ${fmt(rec.J, 2)} (optimal LQR) vs J<sub>open</sub> = ${fmt(rec.J_open, 2)} (no input)`,
            xLabel: "time step t", yLabel: "‖x_t‖", xInteger: true, yFrom0: true,
            series: [
              { name: "optimal LQR", color: "red", kind: "linepoints", data: series(rec.x) },
              { name: "no input", color: "gray", kind: "linepoints", dash: "dashed", data: series(rec.x_open) },
            ],
            refs: [{ name: "‖x₀‖", y: rec.x[0], color: "gray", dash: "dotted" }],
          }),
          heatmap(rec.plant, rec.n, "Worst-case plant [A* | B*]"),
        ],
      };
    },
  },

  ringing: {
    tab: "Actuator ringing",
    sweep: "ringing",
    state: { N: 4, L_B: 0.4 },
    text: `<b>Sec. IV-B.</b> How much can consecutive optimal inputs oscillate, Σ‖u<sub>t+1</sub> − u<sub>t</sub>‖² / ‖x₀‖²,
      for ‖A‖ ≤ 1 and ‖B‖ ≤ <i>L<sub>B</sub></i>? The worst case <i>saturates</i> once <i>L<sub>B</sub></i> is large enough:
      a stronger actuator does not ring more. Multi-dimensional plants beat the best scalar plant (n = m = 1).`,
    controls: data => [
      { key: "N", label: "N", type: "seg", values: unique(data.map(r => r.params.N)) },
      { key: "L_B", label: "L<sub>B</sub>", type: "range", values: unique(data.map(r => r.params.L_B)) },
    ],
    view(st, data, set) {
      const rec = findRecord(data, { N: st.N, L_B: st.L_B, L_A: 1 });
      const rows = data.filter(r => r.params.N === st.N).sort((a, b) => a.params.L_B - b.params.L_B);
      return {
        tiles: [
          tile("Exact worst case ρ* (SDP)", fmt(rec.value), "max Σ‖u<sub>t+1</sub> − u<sub>t</sub>‖² / ‖x₀‖²"),
          tile("Best scalar plant", fmt(rec.scalar), `the SDP is ${fmt(100 * (rec.value / rec.scalar - 1), 1)}% higher`),
          tile("Riccati check on the plant", fmt(rec.verified), "certified lower bound"),
          plantTile(rec),
        ],
        charts: [
          lineChart({
            title: "Worst-case ringing vs actuator bound", sub: `L<sub>A</sub> = 1, N = ${st.N}; click to select L<sub>B</sub>`,
            xLabel: "actuator bound L_B", yLabel: "max Σ‖u_{t+1} − u_t‖²", yFrom0: true, table: true,
            series: [
              { name: "SDP (stored)", color: "blue", kind: "linepoints", data: rows.map(r => [r.params.L_B, r.value]) },
              { name: "best scalar plant", color: "orange", kind: "line", dash: "dashed", data: rows.map(r => [r.params.L_B, r.scalar]) },
            ],
            mark: { x: st.L_B, y: rec.value, name: "this L<sub>B</sub>" },
            onPick: L_B => set({ L_B }),
          }),
          lineChart({
            title: "Worst case in time", sub: "optimal inputs along the direction of u₀: they alternate in sign",
            xLabel: "time step t", yLabel: "u_t along u_0", xInteger: true,
            series: [{ name: "optimal input", color: "red", kind: "linepoints", data: series(rec.u) }],
            refs: [{ name: "0", y: 0, color: "gray", dash: "dotted" }],
          }),
          heatmap(rec.plant, rec.n, "Worst-case plant [A* | B*]"),
        ],
      };
    },
  },

  anisotropic: {
    tab: "Anisotropic tuning",
    sweep: "anisotropic",
    state: { L_Q: 10, N: 8 },
    text: `<b>Sec. V-A.</b> Tuning the state weights Q, S anisotropically (I ≼ Q, S ≼ κ<sub>Q</sub> I) instead of Q = S = I
      can make the closed loop <i>worse</i> for the state energy Σ‖x<sub>t</sub>‖². How much extra energy, relative to
      the isotropic tuning, in the worst case? The delay-line plant (lower bound) is nearly optimal, and no horizon
      exceeds the bound (κ<sub>Q</sub> − 1)/4.`,
    controls: data => [
      { key: "L_Q", label: "κ<sub>Q</sub>", type: "seg", values: unique(data.map(r => r.params.L_Q)) },
      { key: "N", label: "N", type: "range", values: unique(data.map(r => r.params.N)) },
    ],
    view(st, data, set) {
      const rec = findRecord(data, { N: st.N, L_Q: st.L_Q });
      const rows = data.filter(r => close(r.params.L_Q, st.L_Q)).sort((a, b) => a.params.N - b.params.N);
      const Ns = Array.from({ length: 20 }, (_, i) => i + 1);
      return {
        tiles: [
          tile("Exact worst case ρ* (SDP)", fmt(rec.value), "max relative extra state energy"),
          tile("Delay line, Eq. (20)", fmt(CF.anisoLower(st.N, 1, st.L_Q)), "lower bound (explicit plant)"),
          tile("Bound, Eq. (19)", fmt(CF.anisoUpper(1, st.L_Q)), "upper bound, every horizon"),
          tile("Riccati check on the plant", fmt(rec.verified), "certified lower bound"),
        ],
        charts: [
          lineChart({
            title: "Worst-case extra energy vs horizon", sub: "μ<sub>Q</sub> = 1; click a point to select its horizon",
            xLabel: "horizon N", yLabel: "max Φ_{aniso}", xInteger: true, yFrom0: true, table: true,
            series: [
              { name: "delay line (20)", color: "blue", kind: "line", data: Ns.map(N => [N, CF.anisoLower(N, 1, st.L_Q)]) },
              { name: "SDP (stored)", color: "orange", kind: "points", data: rows.map(r => [r.params.N, r.value]) },
            ],
            refs: [{ name: "bound (19)", y: CF.anisoUpper(1, st.L_Q), color: "blue", dash: "dashed" }],
            mark: { x: st.N, y: rec.value, name: "this N" },
            onPick: N => set({ N: rows.reduce((a, r) => (Math.abs(r.params.N - N) < Math.abs(a - N) ? r.params.N : a), rows[0].params.N) }),
          }),
          lineChart({
            title: "Worst case in time", sub: "state energy from t = 1 (what the criterion sums), tuned vs isotropic weights",
            xLabel: "time step t", yLabel: "‖x_t‖²", xInteger: true, yFrom0: true,
            series: [
              { name: "tuned (Q*, S*)", color: "red", kind: "linepoints", data: series(rec.e_tuned.slice(1), 1) },
              { name: "isotropic (I, I)", color: "blue", kind: "linepoints", dash: "dashed", data: series(rec.e_base.slice(1), 1) },
            ],
          }),
          heatmap(rec.plant, rec.n, "Worst-case plant [A* | B*]"),
        ],
      };
    },
  },

  horizon: {
    tab: "Horizon sensitivity",
    sweep: "horizon",
    state: { L_A: 0.9, N: 4, M: 16 },
    text: `<b>Sec. V-B.</b> Two LQR controllers with horizons N &lt; M see the same plant and initial state. How different
      can their first inputs be, ‖u₀⁽ᴺ⁾ − u₀⁽ᴹ⁾‖² / ‖x₀‖²? Theorem 3 gives the exact value, reached by a delay-line
      plant as soon as ‖B‖ may reach the actuator norm b.`,
    controls: data => [
      { key: "L_A", label: "L<sub>A</sub>", type: "seg", values: unique(data.map(r => r.params.L_A)) },
      { key: "N", label: "N", type: "seg", values: unique(data.map(r => r.params.N)) },
      { key: "M", label: "M", type: "range",
        values: st => unique(data.filter(r => r.params.N === st.N && close(r.params.L_A, st.L_A)).map(r => r.params.M)) },
    ],
    view(st, data, set) {
      const rec = findRecord(data, { N: st.N, M: st.M, L_A: st.L_A });
      const rows = data.filter(r => r.params.N === st.N && close(r.params.L_A, st.L_A)).sort((a, b) => a.params.M - b.params.M);
      const Ms = Array.from({ length: 32 - st.N }, (_, i) => st.N + 1 + i);
      return {
        tiles: [
          tile("Exact worst case ρ* (SDP)", fmt(rec.value), "max ‖u₀⁽ᴺ⁾ − u₀⁽ᴹ⁾‖² / ‖x₀‖²"),
          tile("Theorem 3 (closed form)", fmt(CF.horizon(st.N, st.M, st.L_A)), "tight for L<sub>B</sub> ≥ b"),
          tile("Actuator norm b", fmt(CF.horizonB(st.N, st.M, st.L_A), 3), `worst plant: ‖B*‖ = ${fmt(rec.norm_B, 3)}`),
          tile("Riccati check on the plant", fmt(rec.verified), "certified lower bound"),
        ],
        charts: [
          lineChart({
            title: "Worst-case first-input gap vs long horizon", sub: `L<sub>B</sub> = 1, N = ${st.N}; click to select M`,
            xLabel: "long horizon M", yLabel: "max ‖u₀⁽ᴺ⁾ − u₀⁽ᴹ⁾‖²", xInteger: true, yFrom0: true, table: true,
            series: [
              { name: "Theorem 3", color: "blue", kind: "line", data: Ms.map(M => [M, CF.horizon(st.N, M, st.L_A)]) },
              { name: "SDP (stored)", color: "orange", kind: "points", data: rows.map(r => [r.params.M, r.value]) },
            ],
            mark: { x: st.M, y: rec.value, name: "this M" },
            onPick: M => set({ M: rows.reduce((a, r) => (Math.abs(r.params.M - M) < Math.abs(a - M) ? r.params.M : a), rows[0].params.M) }),
          }),
          lineChart({
            title: "Worst case in time", sub: "inputs of both controllers along u₀⁽ᴹ⁾",
            xLabel: "time step t", yLabel: "input along u₀⁽ᴹ⁾", xInteger: true,
            series: [
              { name: `horizon N = ${st.N}`, color: "red", kind: "linepoints", data: series(rec.uN) },
              { name: `horizon M = ${st.M}`, color: "blue", kind: "linepoints", dash: "dashed", data: series(rec.uM) },
            ],
            refs: [{ name: "0", y: 0, color: "gray", dash: "dotted" }],
          }),
          heatmap(rec.plant, rec.n, "Worst-case plant [A* | B*]"),
        ],
      };
    },
  },
};

// =============================================================== controls and rendering
function controlEl(c, st, set) {
  const values = typeof c.values === "function" ? c.values(st) : c.values;
  if (c.type === "seg") {
    return h("div", { class: "kkt-control" }, h("span", { class: "kkt-control-name", html: c.label }),
      h("div", { class: "kkt-seg", role: "group" }, values.map(v => h("button", {
        "aria-pressed": String(close(v, st[c.key])), onclick: () => set({ [c.key]: v }),
      }, fmtParam(v)))));
  }
  const idx = Math.max(0, values.findIndex(v => close(v, st[c.key])));
  const out = h("output", {}, fmtParam(values[idx]));
  const input = h("input", { type: "range", min: 0, max: values.length - 1, step: 1, value: idx,
                             "aria-label": c.label.replace(/<[^>]+>/g, "") });
  input.addEventListener("input", () => { out.textContent = fmtParam(values[+input.value]); });
  input.addEventListener("change", () => set({ [c.key]: values[+input.value] }));
  input.addEventListener("keyup", () => set({ [c.key]: values[+input.value] }));
  return h("div", { class: "kkt-control" }, h("span", { class: "kkt-control-name", html: c.label }), input, out);
}

/** Snap every state value to one present in the data (e.g. M after N changed). */
function snap(ex, st, data) {
  for (const c of ex.controls(data)) {
    const values = typeof c.values === "function" ? c.values(st) : c.values;
    if (!values.some(v => close(v, st[c.key])))
      st[c.key] = values.reduce((a, v) => (Math.abs(v - st[c.key]) < Math.abs(a - st[c.key]) ? v : a), values[0]);
  }
}

async function showExample(panel, key) {
  const ex = EXAMPLES[key];
  panel.replaceChildren(h("p", { class: "kkt-text" }, "Loading…"));
  let data;
  try { data = await loadSweep(ex.sweep); } catch (err) {
    panel.replaceChildren(h("p", { class: "kkt-error" }, err.message)); return;
  }
  const st = ex.state;
  const render = () => {
    snap(ex, st, data);
    const scrollY = window.scrollY;
    const set = patch => { Object.assign(st, patch); render(); };
    const { tiles, charts } = ex.view(st, data, set);
    panel.replaceChildren(
      h("p", { class: "kkt-text", html: ex.text }),
      h("div", { class: "kkt-controls" }, ex.controls(data).map(c => controlEl(c, st, set))),
      h("div", { class: "kkt-tiles" }, tiles),
      h("div", { class: "kkt-charts" }, charts));
    window.scrollTo(0, scrollY);
  };
  render();
}

// =============================================================== your own plant
function parseMatrix(text) {
  const rows = text.replace(/;/g, "\n").split("\n").map(r => r.trim()).filter(Boolean);
  const M = rows.map(r => r.split(/[\s,]+/).map(Number));
  if (!M.length || M.some(r => r.some(Number.isNaN)) || M.some(r => r.length !== M[0].length))
    throw new Error("each row needs the same number of numbers");
  return M;
}

function showOwnPlant(panel) {
  const Abox = h("textarea", { rows: 4, cols: 18, "aria-label": "matrix A" }); Abox.value = "0.9 0.5\n0 0.8";
  const Bbox = h("textarea", { rows: 4, cols: 8, "aria-label": "matrix B" }); Bbox.value = "0\n1";
  const crit = h("select", { "aria-label": "criterion" },
    Object.entries(CRITERIA).map(([k, c]) => h("option", { value: k }, c.label)));
  const Nin = h("input", { type: "number", min: 2, max: 30, value: 4, style: "width:4.5em", "aria-label": "horizon N" });
  const out = h("div");
  const evaluate = async () => {
    let A, B;
    try {
      A = parseMatrix(Abox.value); B = parseMatrix(Bbox.value);
      if (A.length !== A[0].length) throw new Error("A must be square");
      if (B.length !== A.length) throw new Error(`B must have ${A.length} rows`);
    } catch (err) { out.replaceChildren(h("p", { class: "kkt-error" }, `Could not read the matrices: ${err.message}`)); return; }
    const N = Math.max(2, Math.min(30, Math.round(+Nin.value || 4))), kind = crit.value;
    const LAv = LA.norm2(A), LBv = LA.norm2(B);
    const { value, x0 } = worstInitialState(A, B, N, kind);

    // worst case of the class ||A|| <= ||A||_2, ||B|| <= ||B||_2, in every dimension
    let cls = null, clsNote = "";
    if (kind === "first_step") {
      cls = CF.firstStep(N, LAv, LBv); clsNote = "Theorem 2, exact";
    } else if (kind === "horizon") {
      cls = CF.horizon(N, N + 4, LAv);
      clsNote = LBv >= CF.horizonB(N, N + 4, LAv) ? "Theorem 3, exact" : "Theorem 3: an upper bound here (‖B‖ < b)";
    } else {
      const data = await loadSweep("ringing");
      const cands = data.filter(r => r.params.N === N && r.params.L_B >= LBv - 1e-12).sort((a, b) => a.params.L_B - b.params.L_B);
      if (LAv <= 1 + 1e-12 && cands.length) {
        cls = cands[0].value;
        clsNote = `upper bound: stored SDP for L<sub>A</sub> = 1, L<sub>B</sub> = ${fmtParam(cands[0].params.L_B)}`;
      } else {
        clsNote = "no stored SDP covers this class (needs ‖A‖ ≤ 1, ‖B‖ ≤ 1, N ∈ {2, 4, 6, 8, 16}): use the notebook";
      }
    }
    const traj = lqr(A, B, x0, N);
    const chartSeries = [{ name: `horizon N = ${N}`, color: "red", kind: "linepoints",
                           data: series(traj.x.map(x => Math.sqrt(LA.dot(x, x)))) }];
    if (kind === "horizon") {
      const tM = lqr(A, B, x0, N + 4);
      chartSeries.push({ name: `horizon M = ${N + 4}`, color: "blue", kind: "linepoints", dash: "dashed",
                         data: series(tM.x.map(x => Math.sqrt(LA.dot(x, x)))) });
    }
    out.replaceChildren(
      h("div", { class: "kkt-tiles" },
        tile("Your plant, worst x₀", fmt(value), `x₀ = [${x0.map(v => fmt(v, 3)).join(", ")}]`),
        tile("Worst plant of the class", cls === null ? "–" : fmt(cls),
             `‖A‖ ≤ ${fmt(LAv, 3)}, ‖B‖ ≤ ${fmt(LBv, 3)}, any dimension<br>${clsNote}`),
        tile("Your plant reaches", cls ? `${fmt(100 * value / cls, 1)}%` : "–", "of the worst case of its class")),
      h("div", { class: "kkt-charts" }, lineChart({
        title: "Your plant from its worst initial state", sub: "optimal LQR trajectory (Riccati)",
        xLabel: "time step t", yLabel: "‖x_t‖", xInteger: true, yFrom0: true, series: chartSeries })));
  };
  panel.replaceChildren(
    h("p", { class: "kkt-text", html: `<b>Your own plant.</b> Type a plant (A, B) and pick a criterion. The page computes
      its worst initial state with the Riccati recursion, and compares it with the worst plant of its class
      ‖A‖ ≤ ‖A‖₂, ‖B‖ ≤ ‖B‖₂ in every dimension (closed form, or stored SDP). Rows on separate lines or separated by “;”.` }),
    h("div", { class: "kkt-controls" },
      h("div", { class: "kkt-control" }, h("span", { class: "kkt-control-name" }, "A"), Abox),
      h("div", { class: "kkt-control" }, h("span", { class: "kkt-control-name" }, "B"), Bbox),
      h("div", { class: "kkt-control", style: "flex-direction:column;align-items:flex-start" },
        h("label", {}, "criterion ", crit), h("label", {}, "horizon N ", Nin),
        h("button", { class: "kkt-btn", onclick: evaluate }, "Evaluate"))),
    out);
  evaluate();
}

// =============================================================== tabs
const TABS = { ...Object.fromEntries(Object.entries(EXAMPLES).map(([k, ex]) => [k, ex.tab])), "own-plant": "Your own plant" };

const root = document.getElementById("kkt-pep-app");
root.classList.add("kkt-app");
const tabs = h("div", { class: "kkt-tabs", role: "tablist" });
const panel = h("div", { role: "tabpanel" });
root.replaceChildren(tabs, panel);

/** The open tab is kept in the URL hash (#ringing, ...) so a link can point to it. */
function route() {
  const key = location.hash.slice(1) in TABS ? location.hash.slice(1) : "first-step";
  tabs.querySelectorAll("button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.key === key)));
  if (key === "own-plant") showOwnPlant(panel); else showExample(panel, key);
}

tabs.append(...Object.entries(TABS).map(([key, label]) =>
  h("button", { role: "tab", "data-key": key, onclick: () => { history.replaceState(null, "", `#${key}`); route(); } }, label)));
// a link to #ringing etc. opens that tab; other anchors of the host page (#how-it-works, ...) are left alone
window.addEventListener("hashchange", () => {
  if (location.hash.slice(1) in TABS) { route(); root.scrollIntoView(); }
});
route();
})();
