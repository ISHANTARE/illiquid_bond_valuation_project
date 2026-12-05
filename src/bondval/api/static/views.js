// bondval UI: the views beside single-bond valuation (many bonds, backtests, speed, data, checks).
// Reuses $, fmt, longDate, getJSON and reasonText from app.js. Vanilla JS, no external assets.
"use strict";

(() => {
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const SHORT = {
    ok: "Priced", unknown_isin: "Unknown ISIN", matured: "Matured", invalid_ticket: "Bad ticket", as_of_out_of_range: "Date outside the data",
    no_curve: "No government curve", unreconciled_conventions: "Schedule doesn't match NSE", no_peer_data: "No comparable data",
    inactive_isin: "Not active", range_too_wide: "Range too wide",
  };
  const shortReason = (s) => SHORT[s] || (s && s.startsWith("out_of_scope:") ? `Out of scope (${s.split(":")[1].replace("_", "-")})` : s);
  const ANCHOR = { own: "Own last trade", issuer: "Issuer's bonds", peer: "Similar bonds" };
  let info = null;
  const ready = {};

  async function postJSON(url, body) {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) });
    return { ok: r.ok, status: r.status, body: await r.json().catch(() => ({})) };
  }
  const nextDay = (iso) => {
    const [y, m, d] = iso.split("-").map(Number);
    return new Date(Date.UTC(y, m - 1, d + 1)).toISOString().slice(0, 10);
  };

  // ------------------------------------------------------------------ markdown (reports and documents)
  function inline(s, base) {
    let t = esc(s);
    t = t.replace(/`([^`]+)`/g, "<code>$1</code>");
    t = t.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, src) => `<img alt="${alt}" src="${/^(https?:|\/)/.test(src) ? src : base + src}" loading="lazy">`);
    t = t.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, txt, href) => /^(https?:|#)/.test(href) ? `<a href="${href}" rel="noopener">${txt}</a>` : txt);
    t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    return t;
  }
  function md(text, base = "") {
    const lines = String(text).replace(/\r/g, "").split("\n");
    const out = [];
    let para = [];
    const flush = () => { if (para.length) { out.push(`<p>${inline(para.join(" "), base)}</p>`); para = []; } };
    for (let i = 0; i < lines.length; i++) {
      const l = lines[i];
      let m;
      if (/^```/.test(l)) {
        flush();
        const code = [];
        for (i++; i < lines.length && !/^```/.test(lines[i]); i++) code.push(lines[i]);
        out.push(`<pre>${esc(code.join("\n"))}</pre>`);
      } else if ((m = l.match(/^(#{1,4})\s+(.*)$/))) {
        flush();
        out.push(`<h${m[1].length}>${inline(m[2], base)}</h${m[1].length}>`);
      } else if (/^\s*\|/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
        flush();
        const cells = (row) => row.trim().replace(/^\|/, "").replace(/\|$/, "").split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));  // \| is a literal bar
        const head = cells(l);
        const rows = [];
        for (i += 2; i < lines.length && /^\s*\|/.test(lines[i]); i++) rows.push(cells(lines[i]));
        i--;
        const num = (c) => /^[−+\-]?[\d,.]+(%| bp| s)?( \[[^\]]*\])?$/.test(c);  // a number, optionally with a unit and [interval]
        out.push(`<table><thead><tr>${head.map((h) => `<th>${inline(h, base)}</th>`).join("")}</tr></thead><tbody>` +
          rows.map((r) => `<tr>${r.map((c) => `<td${num(c) ? ' class="n"' : ""}>${badge(c) || inline(c, base)}</td>`).join("")}</tr>`).join("") + "</tbody></table>");
      } else if ((m = l.match(/^\s*([-*]|\d+\.)\s+(.*)$/))) {
        flush();
        const ordered = /\d/.test(m[1]);
        const items = [m[2]];
        for (i++; i < lines.length && (m = lines[i].match(/^\s*([-*]|\d+\.)\s+(.*)$/)); i++) items.push(m[2]);
        i--;
        out.push(`<${ordered ? "ol" : "ul"}>${items.map((x) => `<li>${inline(x, base)}</li>`).join("")}</${ordered ? "ol" : "ul"}>`);
      } else if (!l.trim()) {
        flush();
      } else {
        para.push(l.trim());
      }
    }
    flush();
    return out.join("\n");
  }
  function badge(c) {
    const k = { PASS: "pass", FAIL: "fail", MEASURED: "measured" }[c];
    return k ? `<span class="badge ${k}">${c === "MEASURED" ? "Measured" : c === "PASS" ? "Pass" : "Fail"}</span>` : "";
  }

  // ------------------------------------------------------------------ background jobs
  function renderJob(box, j) {
    const label = { running: "Running", done: "Finished", failed: "Failed" }[j.state];
    box.hidden = false;
    box.innerHTML = `<p><span class="state-${j.state}">${label}</span> after ${fmt(j.seconds, 0)} s: <code>${esc(j.command)}</code></p><pre>${esc((j.log_tail || []).join("\n")) || "Waiting for output…"}</pre>`;
    const pre = box.querySelector("pre");
    pre.scrollTop = pre.scrollHeight;
  }
  function follow(id, box, button, onDone) {
    if (button) button.disabled = true;
    const tick = async () => {
      const r = await getJSON(`/api/jobs/${id}`);
      if (!r.ok) { box.textContent = "Lost track of the job."; if (button) button.disabled = false; return; }
      renderJob(box, r.body);
      if (r.body.state === "running") { setTimeout(tick, 1500); return; }
      if (button) button.disabled = false;
      if (onDone) onDone(r.body);
    };
    tick();
  }
  async function startJob(kind, params, box, button, onDone) {
    box.hidden = false;
    box.innerHTML = "<p>Starting…</p>";
    const r = await postJSON(`/api/jobs/${kind}`, params);
    if (!r.ok) {
      box.innerHTML = `<p class="why-refused">${esc(r.body.error || `Couldn't start (HTTP ${r.status}).`)}</p>`;
      return;
    }
    follow(r.body.id, box, button, onDone);
  }
  async function resumeJob(kind, box, button, onDone) {
    const r = await getJSON("/api/jobs");
    const j = r.ok && r.body.jobs.find((x) => x.kind === kind && x.state === "running");
    if (j) follow(j.id, box, button, onDone);
  }
  const jobsOff = () => info && !info.jobs_enabled;

  // ------------------------------------------------------------------ many bonds
  const batch = { rows: [], key: null, dir: 1, asOf: "", ticket: 5 };
  function initBatch() {
    $("batch-asof").value = nextDay(info.data_through);
    $("batch-fill").addEventListener("click", async () => {
      const d = $("batch-days").value, asOf = $("batch-asof").value;
      $("batch-summary").textContent = "Finding bonds that traded…";
      const r = await getJSON(`/api/universe?days=${d}${asOf ? `&as_of=${asOf}` : ""}`);
      if (!r.ok) { $("batch-summary").textContent = r.body.error || "Couldn't list bonds."; return; }
      $("batch-isins").value = r.body.isins.join("\n");
      $("batch-summary").textContent = `${r.body.isins.length.toLocaleString("en-IN")} bonds with usable terms traded in the ${$("batch-days").selectedOptions[0].text} before ${longDate(r.body.as_of)}. Press Value all.`;
    });
    $("batch-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const isins = $("batch-isins").value;
      batch.asOf = $("batch-asof").value;
      batch.ticket = $("batch-ticket").value;
      $("batch-summary").textContent = "Valuing…";
      const t0 = performance.now();
      const r = await postJSON("/api/batch", { isins, as_of: batch.asOf, ticket: batch.ticket });
      if (!r.ok) { $("batch-summary").textContent = r.body.error || `Failed (HTTP ${r.status}).`; return; }
      batch.rows = r.body.rows;
      const secs = (performance.now() - t0) / 1000;
      const refused = {};
      for (const x of batch.rows) if (x.status !== "ok") refused[shortReason(x.status)] = (refused[shortReason(x.status)] || 0) + 1;
      const why = Object.entries(refused).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${v} ${k.toLowerCase()}`).join(", ");
      $("batch-summary").textContent = `${r.body.n_priced.toLocaleString("en-IN")} of ${r.body.n.toLocaleString("en-IN")} bonds priced as of ${longDate(r.body.as_of)} for a ₹${fmt(r.body.ticket, 2)} lakh ticket, in ${fmt(secs, 1)} s.` + (why ? ` Refused: ${why}.` : "");
      $("batch-tools").hidden = $("batch-wrap").hidden = false;
      drawBatch();
    });
    $("batch-refused").addEventListener("change", drawBatch);
    document.querySelectorAll("#batch-table th").forEach((th) => th.addEventListener("click", () => {
      batch.dir = batch.key === th.dataset.k ? -batch.dir : 1;
      batch.key = th.dataset.k;
      document.querySelectorAll("#batch-table th").forEach((h) => h.removeAttribute("aria-sort"));
      th.setAttribute("aria-sort", batch.dir > 0 ? "ascending" : "descending");
      drawBatch();
    }));
    $("batch-csv").addEventListener("click", () => {
      const cols = ["isin", "name", "status", "clean_price", "price_q05", "price_q95", "yield", "spread_bp", "anchor_kind"];
      const head = ["isin", "issuer", "status", "clean_price", "price_5pct", "price_95pct", "yield_pct", "spread_bp", "starting_point", "as_of", "ticket_lakh"];
      const q = (v) => (v == null ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
      const lines = [head.join(",")].concat(batch.rows.map((r) => cols.map((c) => q(c === "yield" && r[c] != null ? (r[c] * 100).toFixed(4) : r[c])).concat([batch.asOf, batch.ticket]).join(",")));
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
      a.download = `bondval-${batch.asOf}-${batch.ticket}lakh.csv`;
      a.click();
      URL.revokeObjectURL(a.href);
    });
  }
  function drawBatch() {
    let rows = $("batch-refused").checked ? batch.rows.slice() : batch.rows.filter((r) => r.status === "ok");
    if (batch.key) {
      const k = batch.key;
      rows.sort((a, b) => {
        const x = a[k], y = b[k];
        if (x == null && y == null) return 0;
        if (x == null) return 1;
        if (y == null) return -1;
        return (typeof x === "number" ? x - y : String(x).localeCompare(String(y))) * batch.dir;
      });
    }
    const link = (isin) => `/?${new URLSearchParams({ isin, as_of: batch.asOf, ticket: batch.ticket })}`;
    $("batch-table").tBodies[0].innerHTML = rows.map((r) => r.status === "ok"
      ? `<tr><td><a href="${link(r.isin)}">${esc(r.isin)}</a></td><td>${esc(r.name)}</td><td class="n">${fmt(r.clean_price, 2)}</td><td class="n">${fmt(r.price_q05, 2)} to ${fmt(r.price_q95, 2)}</td><td class="n">${fmt(r.yield * 100, 2)}%</td><td class="n">${fmt(r.spread_bp, 0)}</td><td>${ANCHOR[r.anchor_kind] || ""}</td><td>Priced</td></tr>`
      : `<tr><td>${esc(r.isin)}</td><td>${esc(r.name)}</td><td></td><td></td><td></td><td></td><td></td><td class="why-refused" title="${esc(reasonText(r.status))}">${esc(shortReason(r.status))}</td></tr>`).join("");
  }

  // ------------------------------------------------------------------ backtests
  let currentReport = null;
  async function loadRuns(open) {
    const r = await getJSON("/api/reports");
    const runs = r.ok ? r.body.reports : [];
    const ul = $("runs");
    if (!runs.length) { ul.innerHTML = `<li style="padding:12px">No backtest reports yet. Run one below.</li>`; $("report").innerHTML = ""; return; }
    const first = (s) => (typeof s === "string" ? s.split(" ")[0] : fmt(s, 3));
    ul.innerHTML = runs.map((x) => {
      const h = x.headline;
      const sub = `${(h.test_prints ?? 0).toLocaleString("en-IN")} test trades, 90% range covers ${first(h.cov90)}, error ${fmt(h.mae_model_bp, 1)} bp vs ${fmt(h.mae_last_spread_bp, 1)} for "last spread"`;
      return `<li><button type="button" data-id="${esc(x.id)}" aria-pressed="false"><span class="t">${esc(x.label)}</span><span class="s">${esc(sub)}. ${esc(x.created.replace("T", " "))}</span></button></li>`;
    }).join("");
    ul.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => openReport(b.dataset.id)));
    const want = open && runs.some((x) => x.id === open) ? open : currentReport && runs.some((x) => x.id === currentReport) ? currentReport : (runs.find((x) => x.id === "published") || runs[0]).id;
    openReport(want);
  }
  async function openReport(id) {
    currentReport = id;
    $("runs").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
    $("report").innerHTML = "<p>Loading the report…</p>";
    const base = `/api/reports/${encodeURIComponent(id)}/files/`;
    const r = await fetch(base + "report.md");
    $("report").innerHTML = r.ok ? md(await r.text(), base) : "<p>This run has no report.</p>";
  }
  function initBacktest() {
    if (jobsOff()) { $("bt-run").disabled = true; $("bt-job").hidden = false; $("bt-job").textContent = "Jobs are turned off on this server (--read-only)."; }
    $("bt-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const p = { mode: $("bt-mode").value, test_start: $("bt-start").value || null, test_end: $("bt-end").value || null };
      startJob("backtest", p, $("bt-job"), $("bt-run"), (j) => { if (j.state === "done") loadRuns(j.output); });
    });
    resumeJob("backtest", $("bt-job"), $("bt-run"), (j) => { if (j.state === "done") loadRuns(j.output); });
  }

  // ------------------------------------------------------------------ documents (speed, checks)
  async function showDoc(name, el, intro) {
    const r = await getJSON(`/api/docs/${name}`);
    el.innerHTML = r.ok ? (intro ? `<p class="note">${esc(intro)} (${esc(r.body.path)}, updated ${esc(r.body.modified.replace("T", " "))})</p>` : "") + md(r.body.markdown) : `<p class="note">${esc(r.body.error || "Not available.")}</p>`;
  }
  async function showOutput(job, el, intro) {
    const r = await getJSON(`/api/jobs/${job.id}/output`);
    if (!r.ok) return;
    el.hidden = false;
    el.innerHTML = `<p class="note">${esc(intro)}</p>` + md(r.body.markdown);
  }
  function initSpeed() {
    showDoc("benchmarks", $("bench-doc"), "Published numbers");
    if (jobsOff()) $("bench-run").disabled = true;
    const done = (j) => { if (j.state === "done") showOutput(j, $("bench-out"), "Quick run on this machine, just now. Smaller samples than the published run, so expect more noise."); };
    $("bench-run").addEventListener("click", () => startJob("bench", {}, $("bench-job"), $("bench-run"), done));
    resumeJob("bench", $("bench-job"), $("bench-run"), done);
  }
  function initChecks() {
    showDoc("verification", $("checks-doc"), "Last published run");
    showDoc("sensitivity", $("sens-doc"), "Sensitivity of the anchor to its one tuned constant");
    const can = info.raw_available && info.jobs_enabled;
    $("checks-run").disabled = !can;
    $("checks-note").textContent = can ? "Takes about 7 minutes: it re-reads every raw NSE file." : !info.jobs_enabled ? "Jobs are turned off on this server (--read-only)." : "Needs the raw NSE, FBIL and NSDL files under data/raw/, which aren't in the repository (see data/SOURCES.md).";
    const done = (j) => { if (j.state === "done" || j.state === "failed") showOutput(j, $("checks-out"), "Run from this page, just now."); };
    $("checks-run").addEventListener("click", () => startJob("verify", {}, $("checks-job"), $("checks-run"), done));
    resumeJob("verify", $("checks-job"), $("checks-run"), done);
  }

  // ------------------------------------------------------------------ data
  const TIERS = [
    ["ok", "Exact, within the rounding of NSE's printed yield"], ["approx", "Within ₹0.10 per ₹100 (priced)"], ["rough", "Within ₹0.50 per ₹100 (priced, flagged)"],
    ["unreconciled", "Doesn't match NSE's prices (not priced)"], ["no_terms", "No maturity or coupon found (not priced)"], ["none", "Never traded on NSE (NSDL terms used)"],
  ];
  async function loadData() {
    const r = await getJSON("/api/data");
    if (!r.ok) return;
    const d = r.body, dq = d.dq || {};
    const kv = [
      ["Store folder", d.dir || "–"], ["Trades read", (dq.nse?.deduped_trades ?? 0).toLocaleString("en-IN")],
      ["Price points", d.prints.toLocaleString("en-IN")], ["Bonds with trades", d.bonds_traded.toLocaleString("en-IN")],
      ["Trades from", longDate(d.first_date)], ["Trades to", longDate(d.data_through)],
      ["Government curves", `${d.curves.days.toLocaleString("en-IN")} days to ${longDate(d.curves.last)}`], ["Raw files here", d.raw_available ? "Yes" : "No"],
    ];
    $("data-kv").innerHTML = kv.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
    $("data-tiers").tBodies[0].innerHTML = TIERS.filter(([k]) => d.convention_tiers[k] != null).map(([k, t]) => `<tr><td>${esc(t)}</td><td class="n">${d.convention_tiers[k].toLocaleString("en-IN")}</td></tr>`).join("");
    const c = dq.clean || {}, p = dq.prints || {};
    const scope = Object.entries(c).filter(([k]) => k.startsWith("scope_")).reduce((s, [, v]) => s + v, 0);
    const flow = [
      ["Rows in the NSE files", dq.nse?.raw_rows], ["Trades after removing duplicate rows", dq.nse?.deduped_trades],
      ["Dropped: not settled", -c.not_settled], ["Dropped: inter-scheme transfers and buybacks", -c.deal_type],
      ["Dropped: impossible price or yield", -((c.price_nonpositive || 0) + (c.yield_out_of_range || 0))], ["Dropped: out of scope (MLD, convertible, floating)", -scope],
      ["Dropped: coupon schedule doesn't match NSE", -p.unreconciled], ["Dropped: no terms, workout or curve", -((p.no_terms || 0) + (p.no_workout || 0) + (p.minor_workout || 0) + (p["tenor<=0"] || 0) + (p.no_curve || 0) + (p.no_implied_yield || 0))],
      ["Price points (one per bond, day and ticket size)", p.prints_out],
    ].filter(([, v]) => v != null && !Number.isNaN(v));
    $("data-flow").tBodies[0].innerHTML = flow.map(([k, v]) => `<tr><td>${esc(k)}</td><td class="n">${v < 0 ? "−" + (-v).toLocaleString("en-IN") : v.toLocaleString("en-IN")}</td></tr>`).join("");
    const can = d.raw_available && info.jobs_enabled;
    $("data-build").disabled = !can;
    $("data-reload").disabled = !info.jobs_enabled;
    $("data-raw-note").textContent = !info.jobs_enabled ? "Jobs are turned off on this server (--read-only)."
      : d.raw_available ? `Re-reads every raw file under data/raw/ into data/processed (about 2 to 3 minutes). The server is serving ${d.dir}; press Reload afterwards to use the rebuilt data.`
      : "The raw NSE, FBIL and NSDL files aren't in this folder (they aren't redistributed; data/SOURCES.md says where each comes from), so the store can't be rebuilt here.";
  }
  function initData() {
    loadData();
    $("data-build").addEventListener("click", () => startJob("build", {}, $("data-job"), $("data-build"), () => loadData()));
    $("data-reload").addEventListener("click", async () => {
      $("data-reload").disabled = true;
      $("data-job").hidden = false;
      $("data-job").innerHTML = "<p>Reloading the store and models…</p>";
      const r = await postJSON("/api/reload");
      $("data-job").innerHTML = r.ok ? `<p class="state-done">Reloaded: data to ${esc(longDate(r.body.data_through))}.</p>` : `<p class="why-refused">${esc(r.body.error || "Reload failed.")}</p>`;
      $("data-reload").disabled = false;
      if (r.ok) { info = r.body; loadData(); }
    });
    resumeJob("build", $("data-job"), $("data-build"), () => loadData());
  }

  // ------------------------------------------------------------------ routing
  const INIT = { batch: initBatch, backtest: () => { initBacktest(); loadRuns(); }, speed: initSpeed, data: initData, checks: initChecks };
  async function show() {
    const view = (location.hash || "#value").slice(1);
    const known = ["value", ...Object.keys(INIT)].includes(view) ? view : "value";
    document.querySelectorAll(".view").forEach((s) => (s.hidden = s.id !== `view-${known}`));
    document.querySelectorAll("nav.views a").forEach((a) => (a.dataset.view === known ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
    $("q").hidden = known !== "value";
    if (known === "value") { if (window.bondvalShowValue) window.bondvalShowValue(); return; }
    if (!info) { const r = await getJSON("/api/info"); info = r.ok ? r.body : { jobs_enabled: false, raw_available: false, data_through: "2026-12-04" }; }
    if (!ready[known]) { ready[known] = true; INIT[known](); }
    else if (known === "backtest") loadRuns();
  }
  window.addEventListener("hashchange", show);
  show();
})();
