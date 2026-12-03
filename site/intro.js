// The "PC-SNN 是什麼" view: an IF neuron you can drive with a slider, a
// validation digit turned into input spikes (both with the contest's rule: each
// step adds 0.5 x brightness, a spike fires at >= 1 and subtracts 1; brightness
// is in 16ths, so every charge is an exact float), and three synapses of the
// real network learning from one digit, run by pcsnn.js.
"use strict";
(() => {
  const STEPS = 32;
  const { DIGITS, simulate } = window.PCSNN;  // pcsnn.js: the digits and the network
  const SVG = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function svg(tag, attrs) {
    const node = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    return node;
  }

  // The input IF neuron of one pixel: pre-reset voltage, spike, voltage after reset.
  function run(brightness) {
    const charge = 0.5 * brightness / 16;
    let v = 0;
    const steps = [];
    for (let t = 0; t < STEPS; t++) {
      const u = v + charge, spike = u >= 1;
      v = spike ? u - 1 : u;
      steps.push({ u, v, spike });
    }
    return steps;
  }

  // ---- IF neuron with a brightness slider --------------------------------------------------

  function drawNeuron() {
    const brightness = +$("if-brightness").value;
    const steps = run(brightness);
    // Drawn at the container's own width so the text stays at its real size.
    const W = Math.max(300, Math.min(760, $("if-chart").clientWidth || 640));
    const H = 230, L = 52, R = 12, T = 18, B = 34, top = 1.5;
    const cw = (W - L - R) / STEPS;
    const x = (t) => L + t * cw, y = (v) => T + (1 - v / top) * (H - T - B);
    const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `亮度 ${brightness}/16 的輸入神經元：32 步放電 ${steps.filter((s) => s.spike).length} 次` });
    for (const v of [0, 0.5, 1]) {
      chart.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v === 1 ? "threshold" : "grid" }));
      const label = svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", class: "axis-label" });
      label.textContent = v === 1 ? "閾值 1" : String(v);
      chart.append(label);
    }
    for (const t of [0, 8, 16, 24, 32]) {
      const label = svg("text", { x: x(t), y: H - 12, "text-anchor": "middle", class: "axis-label" });
      label.textContent = t === 32 ? "32 步" : String(t);
      chart.append(label);
    }
    // Voltage: each step jumps up by the charge, drops by 1 on a spike, then holds.
    let d = `M${x(0)},${y(0)}`;
    steps.forEach((s, t) => {
      d += ` L${x(t)},${y(s.u)}`;
      if (s.spike) d += ` L${x(t)},${y(s.v)}`;
      d += ` L${x(t + 1)},${y(s.v)}`;
    });
    chart.append(svg("path", { d, class: "voltage" }));
    steps.forEach((s, t) => { if (s.spike) chart.append(svg("circle", { cx: x(t), cy: y(s.u), r: 4.5, class: "spike" })); });
    $("if-chart").replaceChildren(chart);

    const count = steps.filter((s) => s.spike).length;
    const charge = 0.5 * brightness / 16;
    $("if-readout").textContent =
      `亮度 ${brightness}/16，每步電荷 ${charge.toFixed(4).replace(/0+$/, "").replace(/\.$/, "")}：32 步放電 ${count} 次` +
      (brightness ? `（電荷 × 32 = ${(charge * 32).toFixed(1)}）` : "，全黑的像素永遠不放電");
  }

  // ---- a digit as input spikes --------------------------------------------------------------

  let digit = 3;

  function highlight(level) {
    const image = $("digit-image"), raster = $("digit-raster");
    image.classList.toggle("focused", level !== null);
    raster.classList.toggle("focused", level !== null);
    for (const cell of image.children) cell.classList.toggle("hl", level !== null && +cell.dataset.level === level);
    for (const row of raster.querySelectorAll("g.row")) row.classList.toggle("hl", level !== null && +row.dataset.level === level);
    for (const chip of $("digit-groups").children) chip.setAttribute("aria-pressed", String(+chip.dataset.level === level));
  }

  function drawDigit() {
    const pixels = DIGITS[digit];
    for (const button of $("digit-picker").children) button.setAttribute("aria-pressed", String(+button.dataset.digit === digit));

    const image = $("digit-image");
    image.replaceChildren(...pixels.map((b, i) => {
      const cell = el("span", { class: "px", "data-level": b, title: `第 ${i} 個像素：亮度 ${b}/16` });
      cell.style.setProperty("--level", String(b / 16));
      if (b) cell.addEventListener("pointerover", () => highlight(b));
      return cell;
    }));
    image.onpointerleave = () => highlight(null);

    const cw = 10, rh = 6, W = STEPS * cw, H = 64 * rh;
    const raster = svg("svg", { id: "digit-raster", viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": "64 個輸入神經元在 32 步裡的放電，每列一個像素" });
    raster.append(svg("rect", { x: 0, y: 0, width: W, height: H, class: "raster-bg" }));
    pixels.forEach((b, i) => {
      const row = svg("g", { class: "row", "data-level": b });
      run(b).forEach((s, t) => { if (s.spike) row.append(svg("rect", { x: t * cw + 2, y: i * rh + 1, width: cw - 4, height: rh - 2, rx: 1 })); });
      raster.append(row);
    });
    $("digit-raster-box").replaceChildren(raster);

    const lit = pixels.filter((b) => b > 0);
    const levels = [...new Set(lit)].sort((a, b) => b - a);
    $("digit-summary").textContent =
      `這張「${digit}」有 ${lit.length} 個發亮的像素，但只有 ${levels.length} 種亮度，也就是只有 ${levels.length} 種不同的脈衝序列。`;
    $("digit-groups").replaceChildren(...levels.map((b) => {
      const n = lit.filter((v) => v === b).length;
      const chip = el("button", { type: "button", class: "group-chip", "data-level": b, "aria-pressed": "false" },
        `亮度 ${b}/16 · ${n} 個像素`);
      chip.addEventListener("pointerover", () => highlight(b));
      chip.addEventListener("focus", () => highlight(b));
      chip.addEventListener("click", () => highlight(b));
      return chip;
    }));
    $("digit-groups").onpointerleave = () => highlight(null);
    $("digit-groups").onfocusout = (e) => { if (!$("digit-groups").contains(e.relatedTarget)) highlight(null); };
  }

  // ---- one synapse learning: three examples ------------------------------------------------
  // One digit and its busiest hidden neuron j, connected to three outputs: one
  // synapse that this image strengthens, one it weakens, one it leaves alone.
  // Everything comes from the real network (pcsnn.js) with the initial weights.

  const DIGIT = 3;
  let example = null;

  function chooseExamples(model) {
    const r = simulate(model, DIGITS[DIGIT].map((b) => b / 16), DIGIT);
    const counts = Array.from({ length: r.NH }, (_, j) => r.steps.reduce((n, s) => n + s.hidden[j], 0));
    const j = counts.indexOf(Math.max(...counts));
    const delta = (k) => -r.dw1[j * r.NO + k];  // weight change at learning rate 1
    const outputs = [...Array(r.NO).keys()];
    const fired = (k) => r.steps.reduce((n, s) => n + s.output[k], 0);
    const up = outputs.reduce((a, b) => (delta(b) > delta(a) ? b : a));
    const down = outputs.filter((k) => k !== DIGIT).reduce((a, b) => (delta(b) < delta(a) ? b : a));
    const still = outputs.find((k) => k !== DIGIT && delta(k) === 0);
    const series = (k, color, verdict) => {
      const idx = j * r.NO + k;
      let sum = 0;
      return { k, color, verdict, delta: delta(k), fired: fired(k),
               voltage: r.steps.map((s) => s.uOut[k]), after: r.steps.map((s) => s.vOut[k]),
               slope: r.steps.map((s) => s.slope[k]), trace: r.steps.map((s) => s.trace[idx]),
               error: r.steps.map((s) => s.error[k]),
               sum: r.steps.map((s) => (sum += s.contribution[idx] / STEPS)) };
    };
    return { r, j, count: counts[j], pre: r.steps.map((s) => s.hidden[j]),
             lines: [series(up, "var(--pos)", "加強"), series(down, "var(--neg)", "減弱"), series(still, "var(--muted)", "不變")] };
  }

  const signed = (v) => (v === 0 ? "0" : `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(4)}`);

  // A small chart on the shared 32-step axis: spikes, or one line per example.
  function figure(id, draw, height, { ticks = true } = {}) {
    const box = $(id), W = Math.max(280, box.clientWidth || 560), H = height;
    const L = 8, R = 92, T = 8, B = 22, cw = (W - L - R) / STEPS;
    const x = (t) => L + (t + 0.5) * cw;
    const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
    const add = (tag, attrs, text) => {
      const node = svg(tag, attrs);
      if (text !== undefined) node.textContent = text;
      chart.append(node);
      return node;
    };
    if (ticks) for (const t of [0, 8, 16, 24, 31]) add("text", { x: x(t), y: H - 6, "text-anchor": "middle", class: "axis-label" }, t === 31 ? "31 步" : String(t));
    draw({ add, x, cw, W, L, R, T, plotH: H - T - (ticks ? B : 6), chart });
    box.replaceChildren(chart);
    return chart;
  }

  function lines(id, height, values, { lo, hi, ends, threshold, clip, ticks = true, trueZero = false, resets = false }) {
    const chart = figure(id, ({ add, x, W, L, R, T, plotH, chart: svgRoot }) => {
      const y = (v) => T + (1 - (v - lo) / (hi - lo || 1)) * plotH;
      // With clip, lines that leave the range are cut at the plot's edge (and noted), not squashed in.
      if (clip) {
        const clipPath = svg("clipPath", { id: `${id}-clip` });
        clipPath.append(svg("rect", { x: L, y: T, width: W - L - R, height: plotH }));
        svgRoot.append(clipPath);
      }
      if (lo < 0 && hi > 0) add("line", { x1: x(0), x2: W - R, y1: y(0), y2: y(0), class: threshold === undefined ? "threshold" : "grid" });
      else add("line", { x1: x(0), x2: W - R, y1: y(lo), y2: y(lo), class: "grid" });
      // The true derivative of a step is 0 at every sampled voltage: an ink line under the surrogate.
      if (trueZero) add("line", { x1: x(0), x2: W - R, y1: y(0), y2: y(0), class: "true-line" });
      if (threshold !== undefined) {
        add("line", { x1: x(0), x2: W - R, y1: y(threshold), y2: y(threshold), class: "threshold" });
        add("text", { x: W - R + 6, y: y(threshold) + 4, class: "end-label" }, `閾值 ${threshold}`);
      }
      values.forEach((v) => {
        // With resets, a spiking step drops from the pre-reset voltage to what is left after subtracting 1.
        const d = v.data.map((val, t) => `${t ? "L" : "M"}${x(t)},${y(val)}` +
          (resets && val >= threshold ? ` L${x(t)},${y(v.after[t])}` : "")).join(" ");
        const path = add("path", { d, class: "example-line", style: `stroke: ${v.color}` });
        if (clip) path.setAttribute("clip-path", `url(#${id}-clip)`);
        if (ends) add("text", { x: W - R + 6, y: y(v.data[STEPS - 1]) + 4, class: "end-label" }, ends(v));
        if (threshold !== undefined) v.data.forEach((val, t) => {
          if (val < threshold) return;
          add("circle", { cx: x(t), cy: y(val), r: 4, class: "example-dot", style: `fill: ${v.color}` });
          if (resets) add("circle", { cx: x(t), cy: y(v.after[t]), r: 3.5, class: "reset-dot", style: `stroke: ${v.color}` });
        });
      });
    }, height, { ticks });
    chart.setAttribute("aria-label", values.map((v) => `輸出 ${v.k}：最後 ${v.data[STEPS - 1].toFixed(4)}`).join("，"));
  }

  // Slope against voltage: the surrogate curve, the true derivative of the step
  // (0 everywhere, infinite at u = 1), and where the examples' 32 voltages land.
  function slopeFunction(examples) {
    const box = $("fig-gu"), W = Math.max(280, box.clientWidth || 560), H = 176;
    const L = 34, R = 16, T = 26, B = 26, lo = -0.6, hi = 2.0, top = 0.56;
    const x = (u) => L + ((u - lo) / (hi - lo)) * (W - L - R), y = (g) => T + (1 - g / top) * (H - T - B);
    const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": "斜率對電位：surrogate 斜率是以 1 為中心的平滑峰；真正的梯度只有在 u 剛好等於 1 時無限大，其他地方都是 0" });
    const add = (tag, attrs, text) => {
      const node = svg(tag, attrs);
      if (text !== undefined) node.textContent = text;
      chart.append(node);
      return node;
    };
    for (const g of [0.25, 0.5]) {
      add("line", { x1: L, x2: W - R, y1: y(g), y2: y(g), class: "grid" });
      add("text", { x: L - 6, y: y(g) + 4, "text-anchor": "end", class: "axis-label" }, String(g));
    }
    add("text", { x: L - 6, y: y(0) + 4, "text-anchor": "end", class: "axis-label" }, "0");
    for (const u of [0, 0.5, 1, 1.5, 2]) {
      add("text", { x: x(u), y: H - 6, "text-anchor": "middle", class: "axis-label" }, u === 1 ? "u = 1 閾值" : String(u));
    }
    add("line", { x1: x(1), x2: x(1), y1: y(0), y2: T - 8, class: "true-line" });
    add("polygon", { points: `${x(1)},${T - 14} ${x(1) - 5},${T - 5} ${x(1) + 5},${T - 5}`, class: "true-head" });
    add("line", { x1: L, x2: W - R, y1: y(0), y2: y(0), class: "true-line" });
    add("text", { x: x(1) - 9, y: T - 8, "text-anchor": "end", class: "end-label" }, "真正的梯度：u = 1 時無限大，其他地方都是 0");
    const curve = [];
    for (let i = 0; i <= 160; i++) {
      const u = lo + ((hi - lo) * i) / 160;
      curve.push(`${i ? "L" : "M"}${x(u)},${y(0.5 / (1 + Math.abs(u - 1) / 0.5) ** 2)}`);
    }
    add("path", { d: curve.join(" "), class: "surrogate-line" });
    add("text", { x: x(1.42), y: y(0.15) - 4, class: "end-label" }, "surrogate g(u)");
    for (const v of examples) {
      v.voltage.forEach((u, t) => {
        if (u < lo || u > hi) return;
        add("circle", { cx: x(u), cy: y(v.slope[t]), r: 3.5, class: "example-dot", style: `fill: ${v.color}` });
      });
    }
    box.replaceChildren(chart);
  }

  function drawExamples() {
    const { j, count, pre, lines: ex } = example;
    figure("fig-pre", ({ add, x, cw, T, plotH }) => {
      pre.forEach((a, t) => { if (a) add("rect", { x: x(t) - cw * 0.3, y: T, width: cw * 0.6, height: plotH, rx: 1.5, class: "pre-spike" }); });
    }, 52).setAttribute("aria-label", `隱藏 ${j} 在 32 步裡放電 ${count} 次`);
    const [up, down, still] = ex;
    slopeFunction([up, down]);
    const hi = Math.max(1.2, ...up.voltage, ...down.voltage);
    for (const [v, tag] of [[up, "pos"], [down, "neg"]]) {
      const swatch = el("span", { class: "swatch" });
      swatch.style.background = v.color;
      $(`${tag}-title`).replaceChildren(swatch,
        `輸出 ${v.k}${v.k === DIGIT ? "（答案）" : ""}，權重${v.verdict}的那條：上面是電位 u（實心點是放電時重置前，空心點是扣掉 1 之後），下面是斜率`);
      lines(`fig-u-${tag}`, 96, [{ ...v, data: v.voltage }], { lo: -0.6, hi, threshold: 1, clip: true, ticks: false, resets: true });
      lines(`fig-g-${tag}`, 76, [{ ...v, color: "var(--s4)", data: v.slope }], { lo: 0, hi: 0.5, trueZero: true });
    }
    $("volt-note").textContent = `不變的那條（輸出 ${still.k}）電位一路降到 −${Math.abs(Math.min(...still.voltage)).toFixed(1)}，` +
      "離閾值很遠，斜率幾乎是 0，這裡就不畫了。";
    const traceTop = Math.max(...ex.flatMap((v) => v.trace));
    lines("fig-trace", 104, ex.map((v) => ({ ...v, data: v.trace })), { lo: 0, hi: traceTop });
    const errorReach = Math.max(...ex.flatMap((v) => v.error.map(Math.abs)));
    lines("fig-error", 120, ex.map((v) => ({ ...v, data: v.error })), { lo: -errorReach, hi: errorReach });
    const sums = ex.flatMap((v) => v.sum);
    const reach = Math.max(...sums.map(Math.abs));
    lines("fig-sum", 140, ex.map((v) => ({ ...v, data: v.sum })),
          { lo: Math.min(0, ...sums) - reach * 0.1, hi: Math.max(0, ...sums) + reach * 0.1,
            ends: (v) => `${signed(v.delta)} ${v.verdict}` });
  }

  function describeExamples() {
    const { j, count, lines: ex } = example;
    $("syn-image").replaceChildren(...DIGITS[DIGIT].map((b) => {
      const cell = el("span", { class: "px" });
      cell.style.setProperty("--level", String(b / 16));
      return cell;
    }));
    // All ten weights from hidden j: the weight itself as a neutral bar from 0,
    // this image's change drawn at its end in the change colors. The three
    // examples are in bold with their numbers; the rest have them on hover.
    const NO = example.r.NO, examples = new Set(ex.map((v) => v.k));
    const before = (k) => example.model.w1[j * NO + k];
    const change = (k) => -example.r.dw1[j * NO + k];
    const outputs = [...Array(NO).keys()];
    const reach = Math.max(...outputs.flatMap((k) => [Math.abs(before(k)), Math.abs(before(k) + change(k))]));
    const span = Math.ceil((reach * 1.05) / 0.05) * 0.05;
    const at = (w) => 50 + (50 * w) / span;  // percent across the track
    const bar = (cls, a, b, color) => {
      const node = el("span", { class: cls });
      node.style.left = `${Math.min(at(a), at(b))}%`;
      node.style.width = `${Math.abs(at(b) - at(a))}%`;
      if (color) node.style.background = color;
      return node;
    };
    const fmt = (w) => `${w >= 0 ? "+" : "−"}${Math.abs(w).toFixed(4)}`;
    const rows = outputs.map((k) => {
      const w = before(k), d = change(k), track = el("span", { class: "weight-track" });
      track.append(bar("weight-bar", 0, w));
      if (d !== 0) track.append(bar("weight-change", w, w + d, d > 0 ? "var(--pos)" : "var(--neg)"));
      const text = d === 0 ? `${fmt(w)}，不變` : `${fmt(w)} → ${fmt(w + d)}`;
      const row = el("div", { class: examples.has(k) ? "weight-row example" : "weight-row", role: "img",
        "aria-label": `隱藏 ${j} → 輸出 ${k} 的權重：${text}`, title: `隱藏 ${j} → 輸出 ${k}：${text}` });
      row.append(el("span", { class: "weight-label" }, `→ 輸出 ${k}${k === DIGIT ? " 答案" : ""}`), track,
        el("span", { class: "weight-value" }, examples.has(k) ? text : ""));
      return row;
    });
    const axis = el("div", { class: "weight-row weight-axis", "aria-hidden": "true" });
    const ticks = el("span", { class: "weight-ticks" });
    for (const w of [-span, 0, span]) {
      const tick = el("span", {}, w === 0 ? "0" : fmt(w).replace(/0+$/, ""));
      tick.style.left = `${at(w)}%`;
      ticks.append(tick);
    }
    axis.append(el("span"), ticks, el("span"));
    $("syn-weights").replaceChildren(...rows, axis);
    $("syn-weights-caption").textContent =
      `不帶顏色的長條是隱藏 ${j} 到 10 個輸出目前的權重；接在後面的藍色、紅色，是這張圖讓它加大、變小的量。粗體是下面的三個例子。`;
    // Lead with what happens to the weight; the color means that direction.
    const say = (v) => (v.delta > 0
      ? `權重加大 ${signed(v.delta)}，以後更容易讓輸出 ${v.k} 放電。${v.k === DIGIT ? `這次只放了 ${v.fired} 次，教師要 8 次。` : `這次它放了 ${v.fired} 次。`}`
      : v.delta < 0
        ? `權重變小 ${signed(v.delta)}，以後比較不會讓輸出 ${v.k} 放電。${v.k === DIGIT ? `這次放了 ${v.fired} 次，比教師的 8 次還多。` : `它不是答案，這次卻放了 ${v.fired} 次。`}`
        : `權重不變。${v.k === DIGIT ? "" : "它不是答案，"}這次${v.fired ? `放了 ${v.fired} 次，誤差卻剛好是 0` : "也沒放電"}。`);
    $("syn-key").replaceChildren(...ex.map((v) => el("li", {}, "")).map((li, i) => {
      const v = ex[i];
      const swatch = el("span", { class: "swatch" });
      swatch.style.background = v.color;
      li.append(swatch, el("span", {}, `隱藏 ${j} → 輸出 ${v.k}${v.k === DIGIT ? "（答案）" : ""}：${say(v)}`));
      return li;
    }));
    $("note-pre").textContent = `隱藏 ${j} 放電 ${count} 次。三條突觸共用同一串 $a_t$。`;
    const [up, down, still] = ex;
    $("note-error").textContent = `教師只在答案（輸出 ${DIGIT}）的第 3、7、…、31 步給脈衝。輸出 ${up.k} 放得不夠，$e$ 多半是正的（該多放電）；` +
      `輸出 ${down.k} 不是答案卻放電，$e$ 是負的（該少放電）；輸出 ${still.k} 從沒放電，$e$ 一直剛好是 0，所以不管 $\\lambda$ 是多少，權重都不會變。`;
    typeset($("note-pre"));
    typeset($("note-error"));
  }

  // ---- the network at each step: the tutorial's architecture, no hues ----------------------
  // Triangles are IF populations, circles errors; arrow ends are weights, dots
  // excitatory, bars inhibitory; dashed lines are feedback and learning. The
  // parts a step uses are solid ink, the rest faint.

  const NODES = {
    a: { x: 50, y: 180, shape: "tri", label: "a", lx: 50, ly: 212, anchor: "middle" },
    hp: { x: 250, y: 60, shape: "tri", label: "ĥ 預測", lx: 272, ly: 64, anchor: "start" },
    hs: { x: 250, y: 180, shape: "tri", label: "h 表徵", lx: 250, ly: 212, anchor: "middle" },
    he: { x: 185, y: 120, shape: "dot", label: "eʰ", lx: 166, ly: 125, anchor: "end" },
    yp: { x: 405, y: 60, shape: "tri", label: "ŷ 預測", lx: 427, ly: 64, anchor: "start" },
    ys: { x: 405, y: 180, shape: "tri", label: "y 教師", lx: 405, ly: 212, anchor: "middle" },
    ye: { x: 340, y: 120, shape: "dot", label: "eʸ", lx: 358, ly: 125, anchor: "start" },
  };
  // [from, control (or null), to, end kind, dashed, label, label position]
  const EDGES = {
    W0a: [[66, 168], [120, 70], [233, 62], "arrow", false],
    W0b: [[68, 180], null, [231, 180], "arrow", false, "W₀", [150, 172]],
    W1: [[266, 168], [300, 70], [388, 62], "arrow", false, "W₁", [342, 58]],
    hpe: [[240, 74], null, [196, 110], "bar", false],
    hse: [[240, 167], null, [196, 131], "dot", false],
    ype: [[395, 74], null, [351, 110], "bar", false],
    yse: [[395, 167], null, [351, 131], "dot", false],
    fb: [[328, 129], [300, 168], [270, 177], "arrow", true, "W₁ᵀ", [302, 196]],
    fbh: [[189, 134], [200, 180], [232, 186], "bar", true],
    dW1: [[333, 107], null, [318, 96], "arrow", true, "ΔW₁", [296, 124]],
    dW0: [[175, 109], null, [146, 95], "arrow", true],
  };
  const NETWORK_STEPS = {
    pre: { nodes: ["hs"], edges: ["W1"], tags: { hs: "（隱藏 25）" } },
    slope: { nodes: ["yp"], edges: [], tags: { yp: "3、4、0" } },
    trace: { nodes: ["hs", "yp"], edges: ["W1"], tags: { hs: "（隱藏 25）", yp: "3、4、0" } },
    error: { nodes: ["yp", "ys", "ye"], edges: ["ype", "yse"], tags: { yp: "3、4、0" } },
    sum: { nodes: ["ye"], edges: ["dW1", "W1"], tags: {} },
  };

  // ---- math: KaTeX (vendor/katex), $...$ inline in the page's text ----------------------
  // \htmlClass marks the term a step computes; nothing else is trusted.
  const KATEX = { throwOnError: false, strict: "ignore", trust: (context) => context.command === "\\htmlClass" };
  function typeset(node) {
    if (window.renderMathInElement) renderMathInElement(node, { ...KATEX, delimiters: [{ left: "$", right: "$", display: false }] });
  }

  // The whole update as one chain rule, shown above every step with the term
  // that step computes in ink. E = (1/32) sum_t E_t, E_t = e_t^2 / 2, so
  // dW = -dE/dW = (1/32) sum_t (dE_t/de_t)(-de_t/dW). e is the low-passed
  // (teacher - output), so -de_t/dW is the same low-pass of ds/dW = g (p + a):
  // that is lambda. p is carried from earlier steps, a is this step's input.
  const CHAIN_SAYS = { pre: "a_t", slope: "g_t", trace: "低通和 p_t", error: "e_t", sum: "1/32 和 Σ" };

  // Two aligned lines so it fits a phone: the update, then lambda expanded.
  function chainTex(step) {
    const on = (steps, tex) => (steps.split(" ").includes(step) ? `\\htmlClass{on}{${tex}}` : tex);
    return [
      "\\begin{aligned}",
      on("sum", "\\Delta W"), "&= -\\frac{\\partial E}{\\partial W} =", on("sum", "\\frac{1}{32} \\sum_t"),
      "\\underbrace{", on("error", "\\underbrace{e_t}_{\\partial E_t / \\partial e_t}"), "\\cdot",
      on("trace", "\\underbrace{\\lambda_t}_{-\\partial e_t / \\partial W}"),
      "}_{", on("sum", "-\\partial E_t / \\partial W"), "}", "\\\\[4pt]",
      on("trace", "\\lambda_t"), "&=", on("trace", "\\text{低通} \\Big["),
      on("slope", "\\underbrace{g_t}_{\\partial s_t / \\partial u_t}"), "\\cdot",
      "\\underbrace{(", on("trace", "p_t"), "+", on("pre", "a_t"), ")}_{\\partial u_t / \\partial W}",
      on("trace", "\\Big]"),
      "\\end{aligned}",
    ].join(" ");
  }

  function chainFigure(step) {
    const box = el("div", { class: "chain", role: "img",
      "aria-label": `連鎖律：ΔW = −∂E/∂W = (1/32) Σt et · 低通[gt · (pt + at)]；這一步算 ${CHAIN_SAYS[step]}` });
    if (window.katex) katex.render(chainTex(step), box, { ...KATEX, displayMode: true });
    else box.textContent = `$${chainTex(step)}$`;
    return box;
  }

  function networkFigure(step, hidden, outputs) {
    const on = NETWORK_STEPS[step];
    const tags = Object.fromEntries(Object.entries(on.tags).map(([k, v]) =>
      [k, v.replace("25", String(hidden)).replace("3、4、0", outputs.join("、"))]));
    const chart = svg("svg", { viewBox: "0 0 480 236", role: "img" });
    const add = (tag, attrs, text) => {
      const node = svg(tag, attrs);
      if (text !== undefined) node.textContent = text;
      chart.append(node);
      return node;
    };
    for (const [x, text] of [[50, "輸入"], [230, "隱藏"], [385, "輸出"]]) add("text", { x, y: 16, "text-anchor": "middle", class: "net-layer" }, text);
    for (const [key, [from, ctrl, to, kind, dashed, label, at]] of Object.entries(EDGES)) {
      const lit = on.edges.includes(key), cls = `net-edge${lit ? " lit" : ""}${dashed ? " dashed" : ""}`;
      add("path", { d: ctrl ? `M${from} Q${ctrl} ${to}` : `M${from} L${to}`, class: cls });
      const prev = ctrl || from, angle = Math.atan2(to[1] - prev[1], to[0] - prev[0]);
      const [cx, cy] = to, ux = Math.cos(angle), uy = Math.sin(angle);
      if (kind === "arrow") {
        const p = (back, side) => `${cx - ux * back - uy * side},${cy - uy * back + ux * side}`;
        add("polygon", { points: `${cx},${cy} ${p(9, 4.5)} ${p(9, -4.5)}`, class: `net-head${lit ? " lit" : ""}` });
      } else if (kind === "dot") {
        add("circle", { cx, cy, r: 3.5, class: `net-head${lit ? " lit" : ""}` });
      } else {
        add("line", { x1: cx - uy * 6, y1: cy + ux * 6, x2: cx + uy * 6, y2: cy - ux * 6, class: `net-bar${lit ? " lit" : ""}` });
      }
      if (label) add("text", { x: at[0], y: at[1], "text-anchor": "middle", class: `net-label${lit ? " lit" : ""}` }, label);
    }
    for (const [key, n] of Object.entries(NODES)) {
      const lit = on.nodes.includes(key), cls = `net-node${lit ? " lit" : ""}`;
      if (n.shape === "tri") add("polygon", { points: `${n.x},${n.y - 15} ${n.x - 16},${n.y + 11} ${n.x + 16},${n.y + 11}`, class: cls, "stroke-linejoin": "round" });
      else add("circle", { cx: n.x, cy: n.y, r: 12, class: cls });
      add("text", { x: n.lx, y: n.ly, "text-anchor": n.anchor, class: `net-label${lit ? " lit" : ""}` }, n.label);
      if (lit && tags[key]) {
        const below = n.anchor === "middle";
        add("text", { x: n.lx, y: n.ly + 15, "text-anchor": n.anchor, class: "net-tag" }, tags[key]);
        if (!below) chart.lastChild.setAttribute("y", n.ly + 15);
      }
    }
    const used = [...on.nodes.map((k) => NODES[k].label), ...on.edges.map((k) => EDGES[k][5] || k)];
    chart.setAttribute("aria-label", `網路圖，這一步用到：${used.join("、")}`);
    return chart;
  }

  async function initSynapse() {
    let model;
    try {
      const response = await fetch("model.json");
      if (!response.ok) throw new Error(`model.json: HTTP ${response.status}`);
      model = await response.json();
    } catch (error) {
      $("syn-key").replaceChildren(el("li", {}, `讀不到網路的權重（${error.message}）。`));
      return;
    }
    example = { ...chooseExamples(model), model };
    describeExamples();
    for (const box of document.querySelectorAll(".net[data-net]")) {
      box.replaceChildren(networkFigure(box.dataset.net, example.j, example.lines.map((v) => v.k)));
    }
    drawExamples();
    let width = 0;
    new ResizeObserver(() => {
      const now = $("fig-pre").clientWidth;
      if (now && now !== width) { width = now; drawExamples(); }
    }).observe($("syn-rows"));
  }

  function init() {
    if (!$("if-brightness")) return;
    typeset($("intro-view"));
    for (const box of document.querySelectorAll("[data-chain]")) box.replaceChildren(chainFigure(box.dataset.chain));
    initSynapse();
    $("if-brightness").addEventListener("input", drawNeuron);
    let width = 0;  // redraw when the chart gets a new width, e.g. when the view is shown
    new ResizeObserver(() => {
      const now = $("if-chart").clientWidth;
      if (now && now !== width) { width = now; drawNeuron(); }
    }).observe($("if-chart"));
    drawNeuron();
    $("digit-picker").replaceChildren(...DIGITS.map((_, d) => {
      const button = el("button", { type: "button", "data-digit": d, "aria-pressed": "false" }, String(d));
      button.addEventListener("click", () => { digit = d; drawDigit(); });
      return button;
    }));
    drawDigit();
  }
  init();
})();
