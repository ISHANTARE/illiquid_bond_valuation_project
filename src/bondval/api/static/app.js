// bondval UI: vanilla JS, inline SVG, no external assets.
"use strict";

const $ = (id) => document.getElementById(id);
const COLORS = { retail: "#B7791F", mid: "#6B5BA8", inst: "#1B2430" };
const BUCKET = { retail: "Retail", mid: "Mid", inst: "Institutional" };
const REASONS = {
  unknown_isin: "This ISIN isn't in the NSDL reference data or the NSE trade history. Check the 12-character code.",
  matured: "This bond matures on or before the settlement date, so there is nothing left to price.",
  invalid_ticket: "Enter a ticket size from ₹0.001 lakh to ₹10,00,000 lakh (5 means ₹5,00,000).",
  as_of_out_of_range: "Pick a date inside the data window: after the first trade on file and at most a month after the last.",
  no_curve: "There is no government curve within 7 days before this date.",
  unreconciled_conventions: "NSE's own prices for this bond don't match any coupon convention we can infer, so a ₹ price would be a guess.",
  no_peer_data: "There is no market data yet for bonds like this one on that date.",
  inactive_isin: "NSDL doesn't list this ISIN as active and it hasn't traded for over a year, so it may no longer exist (for example, replaced by a new ISIN after a merger).",
  range_too_wide: "The data can't pin this bond down: its 90% range would be more than 500 bp wide, so a price would mean little.",
};
const FEATURE_NAMES = {
  anchor_kind: "Starting-point type", anchor_age: "Days since the starting trade", anchor_n_sources: "Number of source bonds",
  anchor_move_bp: "Market move applied", anchor_same_bucket: "Same ticket size as the starting trade", anchor_minus_peer_bp: "Gap to similar bonds",
  own_last_change_bp: "Last change in this bond's spread", own_vol_90d_bp: "This bond's 90-day spread volatility",
  rating_notch: "Credit rating", rating_source: "Where the rating comes from", days_since_rating_action: "Days since last rating action",
  last_action_down: "Last rating action was a downgrade", rating_bucket: "Rating group", tenor_years: "Years to redemption",
  coupon_pct: "Coupon", frequency: "Coupons per year", is_zero_coupon: "Zero coupon", workout_type: "Redemption type",
  sector: "Sector", is_psu: "Public-sector issuer", issuer_nature: "Issuer type", log_issue_size: "Issue size",
  face_value: "Face value", bucket: "Ticket size group", log_value_lakh: "Ticket size", bond_trades_30d: "Trades in this bond, last 30 days",
  issuer_trades_30d: "Trades by this issuer, last 30 days", peer_dispersion: "Spread dispersion among similar bonds",
  peer_delta_30d: "30-day move among similar bonds", days_since_issue: "Days since issue",
};
const fmt = (x, d = 2) => (x == null || !isFinite(x) ? "–" : Number(x).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d }));
const sign = (x, d = 1) => (x > 0 ? "+" : x < 0 ? "−" : "") + fmt(Math.abs(x), d);
const longDate = (s) => new Date(s + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });

function status(msg, isError = false) {
  const el = $("status");
  el.textContent = msg;
  el.className = isError ? "error" : "";
}

async function getJSON(url) {
  const r = await fetch(url);
  const body = await r.json().catch(() => ({}));
  return { ok: r.ok, status: r.status, body };
}

function reasonText(reason) {
  if (reason && reason.startsWith("out_of_scope:")) {
    const kind = { floating: "floating-rate", mld: "market-linked (MLD)", convertible: "convertible", partly_paid: "partly-paid" }[reason.split(":")[1]] || "this kind of";
    return `This is a ${kind} instrument. bondval prices fixed-coupon bonds only, so it refuses rather than guess.`;
  }
  return REASONS[reason] || `This bond can't be priced (${reason}).`;
}

async function run(isin, ticket, asOf) {
  status(`Valuing ${isin} as of ${longDate(asOf)}…`);
  const q = new URLSearchParams({ isin, as_of: asOf, ticket });
  history.replaceState(null, "", "?" + q.toString());
  const [v, b] = await Promise.all([getJSON(`/value?${q}`), getJSON(`/bond/${isin}`)]);
  if (!v.ok) {
    ["hero", "chart", "detail"].forEach((id) => ($(id).hidden = true));
    status(reasonText(v.body.unpriceable), true);
    return;
  }
  renderValuation(v.body, b.ok ? b.body.reference : null);
  status("");
  $("chart").hidden = false;
  $("chart-note").textContent = "Drawing the last 60 days…";
  $("fan").innerHTML = "";
  const h = await getJSON(`/history/${isin}?days=60&ticket=${ticket}&end=${asOf}`);
  if (h.ok) drawFan(h.body, v.body);
  const fitted = h.ok && h.body.fitted_through;
  const caveat = fitted && asOf <= fitted
    ? ` Caution: the served model was calibrated on trades through ${longDate(fitted)}, so on these past days it has seen the outcomes and its ranges look better than a live forecast would. The Backtests view has the honest out-of-sample record.`
    : "";
  $("chart-note").textContent = h.ok ? `The 60 days up to ${longDate(asOf)}, each day valued with the market data before it. Ticket ₹${fmt(ticket, 2)} lakh.${caveat}`
    : h.status === 429 ? "The server is busy with other requests; value the bond again in a moment to draw the chart." : "";
}

function renderValuation(v, ref) {
  const qp = v.quantiles.price;
  $("name").textContent = ref && ref.issuer_name ? ref.issuer_name : v.isin;
  const bits = [v.isin];
  if (ref && ref.coupon_pct != null) bits.push(`${fmt(ref.coupon_pct, 2)}% coupon`);
  bits.push(`redeems ${longDate(v.workout)}${v.flags.includes("call_workout") ? " (call date)" : ""}`);
  if (v.rating.grade) bits.push(`rated ${v.rating.grade}`);
  $("meta").textContent = bits.join(", ");
  $("lo").textContent = fmt(qp["0.05"], 2);
  $("mid").textContent = fmt(v.clean_price, 2);
  $("hi").textContent = fmt(qp["0.95"], 2);
  $("cap").textContent = `Clean price per ₹100 face value for a ₹${fmt(v.ticket_lakh, 2)} lakh ticket (${BUCKET[v.bucket].toLowerCase()} size), with the range it should fall in 9 times out of 10.`;
  $("f-yield").textContent = fmt(v.yield * 100, 2) + "%";
  $("f-spread").textContent = fmt(v.spread_bp, 0) + " bp";
  $("f-acc").textContent = "₹" + fmt(v.accrued, 3);
  $("f-settle").textContent = longDate(v.settle);
  $("hero").hidden = false;

  const a = v.anchor;
  const kindText = {
    own: `This bond's own last trade, ${a.age_days} day${a.age_days === 1 ? "" : "s"} ago`,
    issuer: `The issuer's other bonds (${a.sources.length}), most recent ${a.age_days} days ago`,
    peer: "Similar bonds (same rating group and maturity range), because this bond has no usable trades",
  }[a.kind];
  const sq = v.quantiles.spread_bp;
  $("build").innerHTML = "";
  const steps = [
    ["Starting point", `${fmt(a.spread_bp, 0)} bp`, `${kindText}${a.kind === "peer" ? "" : Math.abs(a.move_bp ?? 0) < 0.5 ? ", with no adjustment needed for market moves since" : `, adjusted ${sign(a.move_bp, 0)} bp for how similar bonds have moved since`}.`],
    ["Model correction", `${sign(v.correction_bp, 0)} bp`, "A gradient-boosted model trained on years of earlier trades adjusts for ticket size, staleness, rating and liquidity."],
    ["Spread over the government curve", `${fmt(v.spread_bp, 0)} bp`, `The 90% range is ${fmt(sq["0.05"], 0)} to ${fmt(sq["0.95"], 0)} bp, calibrated on the last three months' out-of-sample errors for bonds of this rating, staleness and ticket size.`],
    ["Price", `₹${fmt(v.clean_price, 3)}`, `Yield ${fmt(v.yield * 100, 3)}% = government curve ${fmt(v.curve_rate * 100, 3)}% (FBIL, ${longDate(v.curve_date)}) + spread, converted with the bond's own coupon schedule.`],
  ];
  for (const [t, val, why] of steps) {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><span class="v"></span><span class="why"></span>`;
    li.children[0].textContent = t;
    li.children[1].textContent = val;
    li.children[2].textContent = why;
    $("build").appendChild(li);
  }
  const src = { pit_bond: "a dated rating action on this bond", pit_issuer: "a dated rating action on the issuer", snapshot_bond: "today's NSDL record for this bond", snapshot_issuer: "today's NSDL record for the issuer's other bonds", unknown: "nowhere: no rating found" }[v.rating.source];
  $("rating").textContent = v.rating.grade ? `Rating ${v.rating.grade}, from ${src}.` : `Rating unknown: the model treats that as information, not as a default grade.`;
  const notes = [];
  if (v.flags.includes("approx_conventions")) notes.push("NSE's published prices for this bond match our coupon schedule to within ₹0.10, not exactly.");
  if (v.flags.includes("rough_conventions")) notes.push("Price approximate: this bond's coupon schedule isn't published, and our best fit misses NSE's own prices by up to ₹0.50 per ₹100. The yield and spread come from NSE's reported yields and are unaffected.");
  if (v.flags.includes("terms_from_nsdl")) notes.push("Coupon terms come from NSDL because the bond has no trade history to check them against.");
  if (v.flags.includes("cqr:global")) notes.push("Few comparable errors to calibrate on, so the range uses the whole market's errors.");
  if (v.flags.includes("in_sample_model")) notes.push("This date is inside the period the served model was fitted on, so this is a look back, not a forecast: the range is likely tighter than it would have been at the time.");
  if (v.flags.includes("low_confidence")) notes.push("Low confidence: neither this bond nor its issuer has usable trades, so the price comes from similar bonds and the range is wide.");
  if (v.flags.includes("price_conventions_unverified")) notes.push("NSE's latest price and yield for this bond don't match our inferred coupon schedule, so treat the ₹ figures with care; the yield and spread are unaffected.");
  $("flags").textContent = notes.join(" ");

  const tb = $("comps").tBodies[0];
  tb.innerHTML = "";
  for (const c of v.comparables) {
    const tr = tb.insertRow();
    [c.isin, longDate(c.date), c.bucket === "day" ? "All sizes that day" : BUCKET[c.bucket], fmt(c.spread_bp, 0)].forEach((t, i) => {
      const td = tr.insertCell();
      td.textContent = t;
      if (i === 3) td.className = "n";
    });
  }
  if (!v.comparables.length) tb.insertRow().insertCell().textContent = "None: the starting point is the level of similar bonds.";
  const dr = $("drivers").tBodies[0];
  dr.innerHTML = "";
  for (const [name, val] of v.top_drivers) {
    const tr = dr.insertRow();
    tr.insertCell().textContent = FEATURE_NAMES[name] || name;
    const td = tr.insertCell();
    td.textContent = sign(val, 1);
    td.className = "n";
  }
  $("detail").hidden = false;
}

function drawFan(h, v) {
  const svg = $("fan");
  const W = 1100, H = 360, L = 64, R = 20, T = 14, B = 34;
  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent = svg) => {
    const e = document.createElementNS(ns, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    parent.appendChild(e);
    return e;
  };
  const vals = h.valuations;
  if (!vals.length) { $("chart-note").textContent = "No valuations in this window."; return; }
  const t = (s) => new Date(s + "T00:00:00").getTime();
  const x0 = t(vals[0].date), x1 = Math.max(t(vals[vals.length - 1].date), x0 + 86400000);
  const ys = vals.flatMap((p) => [p.q05, p.q95]).concat(h.prints.map((p) => p.price)).filter(isFinite);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = (y1 - y0) * 0.08 || 0.5;
  y0 -= pad; y1 += pad;
  const X = (s) => L + ((t(s) - x0) / (x1 - x0)) * (W - L - R);
  const Y = (y) => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const area = (lo, hi) => vals.map((p, i) => `${i ? "L" : "M"}${X(p.date)},${Y(p[hi])}`).join("") + vals.slice().reverse().map((p) => `L${X(p.date)},${Y(p[lo])}`).join("") + "Z";

  for (let i = 0; i <= 4; i++) {
    const y = y0 + ((y1 - y0) * i) / 4;
    el("line", { x1: L, x2: W - R, y1: Y(y), y2: Y(y), stroke: "#E1E6EB" });
    el("text", { x: L - 8, y: Y(y) + 4, "text-anchor": "end", "font-size": 12, fill: "#5A6675" }).textContent = fmt(y, 2);
  }
  const seen = new Set();
  for (const p of vals) {
    const m = p.date.slice(0, 7);
    if (seen.has(m)) continue;
    seen.add(m);
    el("text", { x: X(p.date), y: H - 10, "font-size": 12, fill: "#5A6675" }).textContent = new Date(p.date + "T00:00:00").toLocaleDateString("en-IN", { month: "short", day: "numeric" });
  }
  el("path", { d: area("q05", "q95"), fill: "#9CC7CF", opacity: 0.75 });
  el("path", { d: area("q25", "q75"), fill: "#5E9FAD", opacity: 0.8 });
  el("path", { d: vals.map((p, i) => `${i ? "L" : "M"}${X(p.date)},${Y(p.q50)}`).join(""), fill: "none", stroke: "#0E5E6F", "stroke-width": 2.5 });
  for (const p of h.prints) {
    if (!isFinite(p.price) || t(p.date) < x0) continue;
    const r = 3 + Math.min(5, Math.log10(1 + (p.value_lakh || 0)) * 1.6);
    const c = el("circle", { cx: X(p.date), cy: Y(p.price), r, fill: COLORS[p.bucket], "fill-opacity": 0.85, stroke: "white", "stroke-width": 1 });
    el("title", {}, c).textContent = `${longDate(p.date)}: ${BUCKET[p.bucket]} trades, ₹${fmt(p.value_lakh, 1)} lakh at ${fmt(p.price, 4)}`;
  }
}

async function init() {
  const params = new URLSearchParams(location.search);
  const h = await getJSON("/health");
  // the day after the last trade on file, computed in UTC so no timezone can shift it
  let next = "";
  if (h.ok) {
    const [y, m, d] = h.body.data_through.split("-").map(Number);
    next = new Date(Date.UTC(y, m - 1, d + 1)).toISOString().slice(0, 10);
  }
  $("isin").value = params.get("isin") || "INE115A07RE1";
  $("ticket").value = params.get("ticket") || "5";
  $("asof").value = params.get("as_of") || next;
  $("q").addEventListener("submit", (e) => {
    e.preventDefault();
    if (location.hash && location.hash !== "#value") location.hash = "value";
    run($("isin").value.trim().toUpperCase(), $("ticket").value, $("asof").value);
  });
  // value the bond the first time the single-bond view is shown (views.js routes between views)
  let shown = false;
  window.bondvalShowValue = () => {
    if (shown) return;
    shown = true;
    run($("isin").value.trim().toUpperCase(), $("ticket").value, $("asof").value);
  };
  if (!location.hash || location.hash === "#value") window.bondvalShowValue();
}
init();
