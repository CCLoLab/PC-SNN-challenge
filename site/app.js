// Results page: reads entries.json (curated by hand) and results.json (written
// by collect.py on the judging machine) and re-reads them every 30 seconds.
// Every name from those files reaches the page through textContent only.
"use strict";
(() => {
  const REFRESH_MS = 30000;
  const SLOTS = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)"];
  const SLOT_INK = ["var(--on-fill)", "var(--on-fill)", "var(--on-fill)", "var(--on-s4)", "var(--on-fill)", "var(--on-fill)"];

  let entries = null;
  let results = null;
  let failedAt = null;

  const $ = (id) => document.getElementById(id);

  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key === "style") Object.assign(node.style, value);
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  // ---- formatting ------------------------------------------------------------------------

  function seconds(s) {
    if (s === null || s === undefined || !Number.isFinite(s)) return "—";
    if (s < 1) return `${Math.round(s * 1000)} ms`;
    if (s < 10) return `${s.toFixed(2)} s`;
    if (s < 100) return `${s.toFixed(1)} s`;
    return `${Math.round(s)} s`;
  }
  const speedup = (x) => (x >= 10 ? `${Math.round(x).toLocaleString("en-US")}×` : `${x.toFixed(1)}×`);
  const percent = (x) => `${(100 * x).toFixed(0)}%`;
  const plain = (v) => (Number.isInteger(v) ? v.toLocaleString("en-US") : String(+v.toFixed(2)));

  function accuracy(result) {
    const correct = result?.correct || [];
    if (!correct.length || !result.total) return "—";
    const lo = Math.min(...correct), hi = Math.max(...correct);
    const count = lo === hi ? `${lo}` : `${lo}–${hi}`;
    return `${count}/${result.total}（${(100 * lo / result.total).toFixed(1)}%）`;
  }

  function clock(iso) {
    if (!iso) return "—";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return "—";
    return date.toLocaleString("zh-TW", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
  }

  // ---- data ------------------------------------------------------------------------------

  async function fetchJSON(url) {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) {
      const error = new Error(`${url}: HTTP ${response.status}`);
      error.status = response.status;
      throw error;
    }
    return response.json();
  }

  function buildRows() {
    const info = entries.entries || {};
    const byName = new Map((results?.results || []).map((r) => [r.name, r]));
    const names = new Set([...Object.keys(info), ...byName.keys()]);
    const rows = [...names].map((name) => {
      const meta = info[name] || {};
      const result = byName.get(name) || null;
      return {
        name,
        display: meta.display || name,
        kind: ["reference", "organizer"].includes(meta.kind) ? meta.kind : "entry",
        language: meta.language || "",
        parallel: meta.parallel || "",
        tricks: meta.tricks || [],
        note: meta.note || "",
        result,
        status: !result ? "pending" : result.passed ? "pass" : "fail",
      };
    });
    const order = { pass: 0, fail: 1, pending: 2 };
    rows.sort((a, b) => order[a.status] - order[b.status]
      || (a.status === "pass" ? a.result.median - b.result.median : 0)
      || (a.kind === b.kind ? 0 : a.kind === "entry" ? -1 : 1)
      || a.display.localeCompare(b.display));
    let rank = 0;
    for (const row of rows) if (row.kind === "entry" && row.status === "pass") row.rank = ++rank;
    return rows;
  }

  function baselineSeconds(rows) {
    const measured = rows.find((r) => r.name === entries.baseline && r.status === "pass");
    return measured ? measured.result.median : entries.baseline_seconds;
  }

  // ---- scales ----------------------------------------------------------------------------

  function niceDomain(maxValue, room) {
    const max = Math.max(maxValue, 1e-9) / room;  // leave room after the longest bar for its label
    const raw = max / 5;
    const power = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw);
    const top = Math.ceil(max / step) * step;
    const ticks = [];
    for (let i = 0; i * step <= top + step * 1e-9; i++) ticks.push(i * step);
    return { max: top, ticks };
  }
  // A segment's flex weight is its share of the bar, so the weights always sum to 100:
  // flex-grow values that sum below 1 would leave part of the bar empty.
  const share = (value, total) => `${(100 * value) / total} 1 0px`;
  const pct = (fraction) => `${(100 * Math.min(Math.max(fraction, 0), 1)).toFixed(3)}%`;

  function gridlines(ticks, max) {
    return h("div", { class: "gridlines", "aria-hidden": "true" },
      ticks.map((v) => h("span", { class: "gridline", style: { left: pct(v / max) } })));
  }

  function axis(ticks, max, format, title) {
    return [
      h("div", { class: "axis", "aria-hidden": "true" }, h("span"),
        h("div", { class: "axis-ticks" }, ticks.map((v) => h("span", { class: "tick", style: { left: pct(v / max) }, text: format(v) })))),
      h("p", { class: "axis-title muted", text: title }),
    ];
  }

  // ---- tooltip ---------------------------------------------------------------------------

  const tip = $("tooltip");

  function place(x, y) {
    const pad = 14, w = tip.offsetWidth, hgt = tip.offsetHeight;
    let left = x + pad, top = y + pad;
    if (left + w > window.innerWidth - 8) left = x - w - pad;
    if (top + hgt > window.innerHeight - 8) top = y - hgt - pad;
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, top)}px`;
  }

  // lines: [[value, label, color?], ...] - values lead, labels follow.
  function withTooltip(node, title, lines) {
    const show = (x, y) => {
      tip.replaceChildren(h("p", { class: "tip-title", text: title }),
        lines.map(([value, label, color]) => h("p", { class: "tip-row" },
          color ? h("span", { class: "tip-key", style: { background: color } }) : null,
          h("strong", { text: value }), h("span", { class: "tip-label", text: label }))));
      tip.hidden = false;
      place(x, y);
    };
    node.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
    node.addEventListener("pointerleave", () => { tip.hidden = true; });
    node.addEventListener("focus", () => {
      const r = node.getBoundingClientRect();
      show(r.left + Math.min(r.width / 2, 240), r.bottom - 6);
    });
    node.addEventListener("blur", () => { tip.hidden = true; });
    return node;
  }

  const UNRANKED = { reference: "參考，不排名", organizer: "主辦，不排名" };

  function rowLabel(row, sub) {
    return h("div", { class: "row-label" },
      h("span", { class: "rank", text: row.rank ?? "" }),
      h("span", { class: "who" }, h("span", { class: "name", text: row.display }), h("span", { class: "sub", text: sub })));
  }

  // ---- sections --------------------------------------------------------------------------

  function renderHero(rows, base) {
    const contestants = rows.filter((r) => r.kind === "entry");
    const count = (status) => contestants.filter((r) => r.status === status).length;
    const best = contestants.find((r) => r.status === "pass");
    const counts = h("p", { class: "hero-counts",
      text: `${count("pass")} 份通過 · ${count("fail")} 份未通過 · ${count("pending")} 份待評測` });
    if (!best) {
      $("hero").replaceChildren(h("p", { class: "hero-label", text: "目前最快" }),
        h("p", { class: "hero-caption", text: "還沒有通過的參賽結果。" }), counts);
      return;
    }
    const caption = [best.display, best.language, `比 NumPy 參考版快 ${speedup(base / best.result.median)}`]
      .filter(Boolean).join(" · ");
    $("hero").replaceChildren(h("p", { class: "hero-label", text: "目前最快" }),
      h("p", { class: "hero-value", text: seconds(best.result.median) }),
      h("p", { class: "hero-caption", text: caption }), counts);
  }

  function renderSpeed(rows, base) {
    const data = rows.filter((r) => r.status === "pass").map((row) => ({ row, value: base / row.result.median }));
    const chart = $("speed-chart");
    if (!data.length) {
      chart.replaceChildren(h("p", { class: "empty", text: "還沒有通過的結果。" }));
      return;
    }
    const { max, ticks } = niceDomain(Math.max(...data.map((d) => d.value)), 0.9);
    const bars = data.map(({ row, value }) => {
      const r = row.result, reference = row.kind !== "entry";
      const label = `${seconds(r.median)} · ${speedup(value)}`;
      const node = h("div", { class: "row", tabindex: "0",
        "aria-label": `${row.display}${reference ? `（${UNRANKED[row.kind]}）` : ""}：中位數 ${seconds(r.median)}，比 NumPy 參考版快 ${speedup(value)}` },
        rowLabel(row, reference ? UNRANKED[row.kind] : row.language),
        h("div", { class: "track" },
          h("div", { class: reference ? "bar ref" : "bar", style: { width: pct(value / max) } }),
          h("span", { class: "bar-value", style: { left: pct(value / max) }, text: label })));
      return withTooltip(node, row.display, [
        [seconds(r.median), "牆鐘時間中位數"],
        [r.seconds.map(seconds).join(" / "), `各次（共 ${r.seconds.length} 次）`],
        [speedup(value), "比 NumPy 參考版"],
        [accuracy(r), "驗證準確率"],
      ]);
    });
    chart.replaceChildren(h("div", { class: "chart-rows" }, gridlines(ticks, max), bars),
      ...axis(ticks, max, (v) => `${plain(v)}×`, "比 NumPy 參考版快幾倍"));
  }

  // Wall time of the fast versions (not the slow references), with a GPU
  // version's start-up - device, buffers, shader pipelines - drawn apart from
  // the rest. Phases come from the median run's own stderr (collect.py).
  function renderWall(rows) {
    const data = rows.filter((r) => r.status === "pass" && r.kind !== "reference").map((row) => {
      const r = row.result, p = r.phases;
      const cuda = !p && r.stages?.gpu_startup ? r.stages.gpu_startup : 0;  // measured in the profiling run
      const startup = Math.min(p ? p.device + p.setup : cuda, r.median);
      return { row, r, p, cuda, startup, rest: r.median - startup };
    });
    const chart = $("wall-chart");
    if (!data.length) {
      chart.replaceChildren(h("p", { class: "empty", text: "還沒有通過的結果。" }));
      $("wall-table").replaceChildren();
      return;
    }
    const { max, ticks } = niceDomain(Math.max(...data.map((d) => d.r.median)), 0.9);
    const bars = data.map(({ row, r, p, cuda, startup, rest }) => {
      const segments = [
        startup > 0 ? h("div", { class: "seg", style: { flex: share(startup, r.median), background: "var(--other)" } },
          h("span", { class: "seg-label", style: { color: "var(--ink)" }, "data-short": seconds(startup),
            text: `GPU 啟動 ${seconds(startup)}` })) : null,
        h("div", { class: "seg", style: { flex: share(rest, r.median), background: "var(--s1)" } }),
      ];
      const node = h("div", { class: "row", tabindex: "0",
        "aria-label": `${row.display}：中位數 ${seconds(r.median)}` + (startup > 0 ? `，其中 GPU 啟動 ${seconds(startup)}` : "") },
        rowLabel(row, row.kind === "entry" ? row.language : UNRANKED[row.kind]),
        h("div", { class: "track" },
          h("div", { class: "stack", style: { width: pct(r.median / max) } }, segments),
          h("span", { class: "bar-value", style: { left: pct(r.median / max) }, text: seconds(r.median) })));
      const lines = [[seconds(r.median), "牆鐘時間中位數"]];
      if (p) {
        const other = Math.max(p.wall - p.device - p.setup - (p.training ?? 0), 0);
        lines.push([seconds(p.device), "建立 GPU 裝置", "var(--other)"],
          [seconds(p.setup), "緩衝區與著色器", "var(--other)"]);
        if (p.training != null) lines.push([seconds(p.training), "GPU 訓練", "var(--s1)"]);
        lines.push([seconds(other), "其他：行程啟動、讀檔、推論、寫檔", "var(--s1)"],
          [`第 ${p.run} 次`, "取自中位數那一次的執行"]);
      } else if (cuda) {
        lines.push([seconds(cuda), "CUDA 啟動：第一次 kernel 之前的 CUDA 呼叫", "var(--other)"],
          ["另外量", "取自 Nsight Systems 那一次的執行"]);
      }
      return withTooltip(node, row.display, lines);
    });
    chart.replaceChildren(h("div", { class: "chart-rows" }, gridlines(ticks, max), bars),
      ...axis(ticks, max, (v) => `${plain(v)} s`, "牆鐘時間中位數，秒"));
    $("wall-table").replaceChildren(h("table", {},
      h("thead", {}, h("tr", {}, h("th", { text: "名稱" }), h("th", { class: "num", text: "中位數" }),
        h("th", { class: "num", text: "建立 GPU 裝置" }), h("th", { class: "num", text: "緩衝區與著色器" }),
        h("th", { class: "num", text: "GPU 訓練" }), h("th", { class: "num", text: "其他" }))),
      h("tbody", {}, data.map(({ row, r, p }) => h("tr", {},
        h("td", { class: "nowrap", text: row.display }), h("td", { class: "num", text: seconds(r.median) }),
        p ? [h("td", { class: "num", text: seconds(p.device) }), h("td", { class: "num", text: seconds(p.setup) }),
          h("td", { class: "num", text: p.training != null ? seconds(p.training) : "—" }),
          h("td", { class: "num", text: seconds(Math.max(p.wall - p.device - p.setup - (p.training ?? 0), 0)) })]
          : [h("td", { class: "num muted", text: "—" }), h("td", { class: "num muted", text: "—" }),
            h("td", { class: "num muted", text: "—" }), h("td", { class: "num muted", text: "—" })])))));
  }

  function stageColor(index, def) {
    return def.id === "other" ? ["var(--other)", "var(--ink)"] : [SLOTS[index], SLOT_INK[index]];
  }

  function renderStages(rows) {
    const defs = entries.stages || [];
    const data = rows.filter((r) => r.result?.stages?.seconds).map((row) => {
      const stages = row.result.stages;
      const values = defs.map((d) => Math.max(+stages.seconds[d.id] || 0, 0));
      const gpu = stages.unit === "gpu";
      return { row, values, gpu, total: values.reduce((a, b) => a + b, 0), source: stages.source || "" };
    }).filter((d) => d.total > 0);

    $("stage-legend").replaceChildren(...defs.map((d, i) => h("span", { class: "legend-item" },
      h("span", { class: "swatch", style: { background: stageColor(i, d)[0] } }), d.label)));
    const chart = $("stage-chart");
    if (!data.length) {
      chart.replaceChildren(h("p", { class: "empty", text: "還沒有取樣分析的資料。" }));
      $("stage-table").replaceChildren();
      $("stage-details").hidden = true;
      return;
    }
    $("stage-details").hidden = false;
    const { max, ticks } = niceDomain(Math.max(...data.map((d) => d.total)), 0.9);
    const bars = data.map(({ row, values, gpu, total, source }) => {
      const largest = values.indexOf(Math.max(...values));  // only the stage that dominates gets a number
      const segments = values.map((v, i) => {
        if (v <= 0) return null;
        const [fill, ink] = stageColor(i, defs[i]);
        return h("div", { class: "seg", style: { flex: share(v, total), background: fill } },
          i === largest ? h("span", { class: "seg-label", style: { color: ink }, text: v.toFixed(2) }) : null);
      });
      const node = h("div", { class: "row", tabindex: "0",
        "aria-label": `${row.display}：${gpu ? "GPU" : "CPU"} 時間共 ${seconds(total)}，` +
          defs.map((d, i) => `${d.label} ${seconds(values[i])}`).join("，") },
        rowLabel(row, `${row.language} · ${gpu ? "GPU 時間" : "CPU 時間"}`),
        h("div", { class: "track" },
          h("div", { class: "stack", style: { width: pct(total / max) } }, segments),
          h("span", { class: "bar-value", style: { left: pct(total / max) }, text: seconds(total) })));
      const lines = defs.map((d, i) => [`${seconds(values[i])}（${percent(values[i] / total)}）`, d.label, stageColor(i, d)[0]]);
      lines.push([seconds(total), `${gpu ? "GPU" : "CPU"} 時間合計${source ? `，${source}` : ""}`]);
      return withTooltip(node, row.display, lines);
    });
    chart.replaceChildren(h("div", { class: "chart-rows" }, gridlines(ticks, max), bars),
      ...axis(ticks, max, (v) => `${plain(v)} s`, "秒：CPU 程式是所有執行緒加總的 CPU 時間，CUDA 程式是 GPU 上的 kernel 時間"));

    $("stage-table").replaceChildren(h("table", {},
      h("thead", {}, h("tr", {}, h("th", { text: "名稱" }), defs.map((d) => h("th", { class: "num", text: d.label })),
        h("th", { class: "num", text: "合計" }), h("th", { text: "單位" }), h("th", { text: "來源" }))),
      h("tbody", {}, data.map(({ row, values, gpu, total, source }) => h("tr", {},
        h("td", { text: row.display }), values.map((v) => h("td", { class: "num", text: v.toFixed(3) })),
        h("td", { class: "num", text: total.toFixed(3) }), h("td", { text: gpu ? "GPU 秒" : "CPU 秒" }),
        h("td", { text: source }))))));
  }

  function statusCell(row) {
    const label = { pass: "通過", fail: "未通過", pending: "待評測" }[row.status];
    const icon = { pass: "✓", fail: "✕", pending: "…" }[row.status];
    const cell = h("td", { class: `status status-${row.status}` },
      h("span", { class: "status-icon", "aria-hidden": "true", text: icon }), label);
    if (row.status === "fail") {
      const where = row.result.stage ? `（${row.result.stage}）` : "";
      cell.append(h("div", { class: "problem", text: `${where}${(row.result.problems || []).join("；")}` }));
    }
    return cell;
  }

  function renderTricks(rows) {
    const tricks = entries.tricks || [];
    const columns = 3 + tricks.length;
    $("trick-table").replaceChildren(h("table", {},
      h("thead", {}, h("tr", {}, h("th", { text: "名稱" }), h("th", { text: "語言" }), h("th", { text: "平行" }),
        tricks.map((t) => h("th", { class: "center", title: t.detail, text: t.label })))),
      h("tbody", {}, rows.flatMap((row) => [
        h("tr", { class: row.note ? "has-note" : null },
          h("td", { class: "nowrap" }, h("strong", { text: row.display }), UNRANKED[row.kind] ? h("div", { class: "muted", text: UNRANKED[row.kind] }) : null),
          h("td", { class: "nowrap", text: row.language }), h("td", { class: "nowrap", text: row.parallel }),
          tricks.map((t) => row.tricks.includes(t.id)
            ? h("td", { class: "center check", "aria-label": `有：${t.label}`, text: "✓" })
            : h("td", { class: "center muted", "aria-label": `沒有：${t.label}`, text: "·" }))),
        row.note ? h("tr", { class: "note-row" }, h("td", { colspan: columns, text: row.note })) : null,
      ]))));
    $("trick-notes").replaceChildren(...tricks.flatMap((t) => [h("dt", { text: t.label }), h("dd", { text: t.detail })]));
  }

  function renderTable(rows, base) {
    $("result-table").replaceChildren(h("table", {},
      h("thead", {}, h("tr", {}, h("th", { class: "num", text: "名次" }), h("th", { text: "名稱" }), h("th", { text: "狀態" }),
        h("th", { class: "num", text: "中位數" }), h("th", { class: "num", text: "各次" }), h("th", { class: "num", text: "加速" }),
        h("th", { class: "num", text: "驗證準確率" }), h("th", { class: "num", text: "建置" }), h("th", { text: "評測時間" }))),
      h("tbody", {}, rows.map((row) => {
        const r = row.result, passed = row.status === "pass";
        return h("tr", {},
          h("td", { class: "num", text: row.rank ?? { reference: "參考", organizer: "主辦" }[row.kind] ?? "" }),
          h("td", { class: "nowrap", text: row.display }),
          statusCell(row),
          h("td", { class: "num", text: passed ? seconds(r.median) : "—" }),
          h("td", { class: "num", text: r?.seconds?.length ? r.seconds.map(seconds).join(" / ") : "—" }),
          h("td", { class: "num", text: passed ? speedup(base / r.median) : "—" }),
          h("td", { class: "num", text: accuracy(r) }),
          h("td", { class: "num", text: r?.build_seconds != null ? seconds(r.build_seconds) : "—" }),
          h("td", { class: "nowrap", text: r ? clock(r.judged_at) : "—" }));
      }))));
  }

  function renderUpdated() {
    const stamp = results?.generated_at ? clock(results.generated_at) : null;
    $("updated").textContent = failedAt
      ? `暫時讀不到最新結果${stamp ? `，顯示 ${stamp} 的資料` : ""}`
      : stamp ? `結果更新於 ${stamp}，每 30 秒自動重新整理` : "還沒有結果，每 30 秒自動重新整理";
  }

  // A value that does not fit after its bar moves inside a plain bar; after a
  // stacked bar, or when the bar is too short, it is dropped. A segment label
  // that does not fit its segment is dropped too. Tooltip and table keep them all.
  function fitLabels() {
    for (const track of document.querySelectorAll(".track")) {
      const value = track.querySelector(".bar-value");
      const bar = track.querySelector(".bar, .stack");
      if (!value || !bar) continue;
      value.classList.remove("inside");
      value.hidden = false;
      if (bar.offsetWidth + 8 + value.offsetWidth <= track.clientWidth) continue;
      if (bar.classList.contains("bar") && bar.offsetWidth > value.offsetWidth + 16) value.classList.add("inside");
      else value.hidden = true;
    }
    for (const label of document.querySelectorAll(".seg-label")) {
      const fits = () => label.offsetWidth + 6 <= label.parentElement.clientWidth;
      label.dataset.full ??= label.textContent;  // try the full label, then the short one, then none
      label.textContent = label.dataset.full;
      label.hidden = false;
      if (!fits() && label.dataset.short) label.textContent = label.dataset.short;
      label.hidden = !fits();
    }
  }

  function render() {
    if (!entries) return;
    document.title = entries.title || document.title;
    $("title").textContent = entries.title || "";
    $("subtitle").textContent = entries.subtitle || "";
    const rows = buildRows();
    const base = baselineSeconds(rows);
    $("baseline-time").textContent = seconds(base);
    renderHero(rows, base);
    renderSpeed(rows, base);
    renderWall(rows);
    renderStages(rows);
    renderTricks(rows);
    renderTable(rows, base);
    renderUpdated();
    requestAnimationFrame(fitLabels);
  }

  async function refresh() {
    try {
      const [entryData, resultData] = await Promise.all([
        fetchJSON("entries.json"),
        fetchJSON("results.json").catch((e) => (e.status === 404 ? { results: [] } : Promise.reject(e))),
      ]);
      entries = entryData;
      results = resultData;
      failedAt = null;
      render();  // only a successful fetch replaces what is on screen
    } catch (error) {
      failedAt = new Date();
      console.warn(error);
      renderUpdated();
    }
  }

  // ---- theme -----------------------------------------------------------------------------

  const root = document.documentElement;
  const theme = () => root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  function labelThemeButton() {
    const dark = theme() === "dark";
    $("theme").textContent = dark ? "淺色" : "深色";
    $("theme").setAttribute("aria-label", dark ? "切換成淺色" : "切換成深色");
  }
  try {
    const saved = localStorage.getItem("pcsnn-theme");
    if (saved === "light" || saved === "dark") root.dataset.theme = saved;
  } catch { /* storage unavailable: follow the system setting */ }
  $("theme").addEventListener("click", () => {
    root.dataset.theme = theme() === "dark" ? "light" : "dark";
    try { localStorage.setItem("pcsnn-theme", root.dataset.theme); } catch { /* not saved */ }
    labelThemeButton();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", labelThemeButton);
  labelThemeButton();

  // ---- views ---------------------------------------------------------------------------
  // #intro (or any element inside the introduction) shows the introduction; anything
  // else the results. The views' own ids differ from the tab hashes, so opening #intro
  // does not make the browser scroll past the header to the view.

  function route() {
    const hash = decodeURIComponent(location.hash.slice(1));
    const target = hash ? document.getElementById(hash) : null;
    const intro = hash === "intro" || Boolean(target && $("intro-view").contains(target));
    $("results-view").hidden = intro;
    $("intro-view").hidden = !intro;
    for (const link of document.querySelectorAll(".tabs a")) {
      if (link.dataset.view === (intro ? "intro" : "results")) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    tip.hidden = true;
    if (!intro) requestAnimationFrame(fitLabels);  // labels were measured while hidden
    if (target && hash !== "intro" && hash !== "results") requestAnimationFrame(() => target.scrollIntoView());
    else window.scrollTo(0, 0);
  }
  window.addEventListener("hashchange", route);
  route();

  new ResizeObserver(() => fitLabels()).observe(document.body);
  refresh();
  setInterval(refresh, REFRESH_MS);
})();
