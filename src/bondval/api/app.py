"""FastAPI service: valuation endpoints, the tools behind the UI's other views, and the static UI.

Views served by ``static/``: value one bond, value many at once, backtest reports, speed benchmarks,
data quality and independent checks. Long-running actions (a new backtest, a benchmark run, a
rebuild from raw files, the verification script) run as background jobs, one at a time, as fixed
``bondval`` command lines; ``read_only=True`` (``bondval serve --read-only``) turns them off.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from fastapi.staticfiles import StaticFiles

from bondval.api.jobs import JobBusy, JobRunner
from bondval.data.conventions import USABLE
from bondval.engine import Engine, Unpriceable, Valuation, to_jsonable

STATIC = Path(__file__).parent / "static"
_REF_COLS = ["isin", "issuer_name", "description", "coupon_pct", "frequency", "maturity_date", "face_value", "issue_size",
             "grade", "rating_raw", "sector", "issuer_nature", "is_psu", "conv_status", "yield_basis"]
MAX_BATCH = 10_000
MAX_BODY_BYTES = 1_000_000  # a 10,000-ISIN batch is ~150 kB; anything far larger is refused before it is parsed
HEAVY_SLOTS = {"batch": 2, "history": 4}  # concurrent heavy requests; past this, 429 at once instead of queueing
RETRY_AFTER_S = "2"
_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(png|md|json)$")
_UI_RUN_RE = re.compile(r"^backtest-[0-9]{8}-[0-9]{6}$")
DOCS = {"benchmarks": "docs/benchmarks.md", "verification": "docs/verification.md", "sensitivity": "docs/results/sensitivity.md",
        "sources": "data/SOURCES.md"}
REPORT_DIRS = {"published": ("Published full run (docs/results/full)", "docs/results/full"),
               "full": ("Local full run (reports/full)", "reports/full"),
               "demo": ("Demo run used for serving (reports/fast)", "reports/fast")}


def _clean(v):
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, (pd.Timestamp, date)):
        return v.isoformat()[:10]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _parse_ticket(ticket) -> float | None:
    try:
        t = float(ticket)
    except (TypeError, ValueError):
        return None
    from bondval.engine import MAX_TICKET_LAKH, MIN_TICKET_LAKH

    return t if np.isfinite(t) and MIN_TICKET_LAKH <= t <= MAX_TICKET_LAKH else None


def _parse_date(s) -> date | None:
    """A YYYY-MM-DD date in a sane range, else None (dates near date.min/max overflow any window arithmetic)."""
    from bondval.cli import MAX_YEAR, MIN_YEAR

    try:
        d = date.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return d if MIN_YEAR <= d.year <= MAX_YEAR else None


def _err(status: int, msg: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": msg})


def _busy(kind: str) -> JSONResponse:
    return JSONResponse(status_code=429, content={"error": f"busy: too many {kind} requests at once, retry in a moment"},
                        headers={"Retry-After": RETRY_AFTER_S})


class BodySizeLimit:
    """ASGI middleware: refuse request bodies over ``limit`` bytes with 413 before the app parses them. A declared
    Content-Length is checked up front; a chunked body is read (up to the limit) and then replayed to the app."""

    def __init__(self, app, limit: int = MAX_BODY_BYTES) -> None:
        self.app, self.limit = app, limit

    async def _too_large(self, send) -> None:
        body = json.dumps({"error": f"request body over {self.limit:,} bytes"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None:
            if declared.isdigit() and int(declared) > self.limit:
                return await self._too_large(send)
            return await self.app(scope, receive, send)
        if scope.get("method") not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        chunks, seen, more = [], 0, True
        while more:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            chunk = msg.get("body", b"")
            seen += len(chunk)
            if seen > self.limit:
                return await self._too_large(send)
            chunks.append(chunk)
            more = msg.get("more_body", False)
        data, replayed = b"".join(chunks), False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": data, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)


def warm_up(engine: Engine) -> float:
    """Value one recently traded bond (single and batch paths) so Numba compilation and per-bond caches are built
    before the first real request; best effort, returns the seconds it took."""
    t0 = time.perf_counter()
    p = engine.store.prints
    if len(p):
        isin, as_of = str(p["isin"].iloc[-1]), engine.store.last_date + timedelta(days=1)
        try:
            engine.value(isin, as_of, 5.0)
            engine.value_batch([isin], as_of, 5.0)
        except Exception:  # a failed warm-up must never stop the server from starting
            pass
    return time.perf_counter() - t0


def create_app(engine: Engine, data_dir: Path | None = None, artifacts_dir: Path | None = None, root: Path | None = None,
               read_only: bool = False) -> FastAPI:
    """``data_dir``/``artifacts_dir`` are where ``engine`` was loaded from (needed to reload it and to
    run jobs on the same data); ``root`` is the project folder jobs run in and reports are read from."""
    app = FastAPI(title="bondval", description="Illiquid Indian corporate bond valuation with calibrated uncertainty")
    app.add_middleware(BodySizeLimit, limit=MAX_BODY_BYTES)
    app.state.heavy_slots = {k: threading.BoundedSemaphore(n) for k, n in HEAVY_SLOTS.items()}

    @app.middleware("http")
    async def json_only_for_actions(request: Request, call_next):
        """Jobs and reload change state: accept them only as JSON POSTs. A browser cannot send a cross-site JSON POST
        without a CORS preflight (which this app never grants), so another web page cannot start jobs on this server."""
        if request.method == "POST" and request.url.path.startswith(("/api/jobs/", "/api/reload")):
            if not request.headers.get("content-type", "").split(";")[0].strip().lower() == "application/json":
                return _err(415, "send this request as JSON (Content-Type: application/json)")
        return await call_next(request)
    root = Path(root) if root else Path.cwd()
    state = {"engine": engine}
    runner = JobRunner(root / "reports" / "ui" / "logs", cwd=root)
    history_cache: dict = {}

    def eng() -> Engine:
        return state["engine"]

    app.state.engine_ref = eng

    def raw_available() -> bool:
        return all((root / "data" / "raw" / d).is_dir() for d in ("nse", "fbil", "nsdl"))

    # ------------------------------------------------------------------ valuation
    def value(isin: str, as_of: str, ticket: str) -> Valuation | Unpriceable:
        d = _parse_date(as_of)
        if d is None:
            return Unpriceable("as_of_out_of_range")
        t = _parse_ticket(ticket)
        if t is None:
            return Unpriceable("invalid_ticket")
        return eng().value(isin.strip().upper(), d, t)

    @app.get("/health")
    def health():
        return {"status": "ok", "data_through": str(eng().store.last_date)}

    @app.get("/value")
    def get_value(isin: str, as_of: str, ticket: str = "5"):
        v = value(isin, as_of, ticket)
        if isinstance(v, Unpriceable):
            return JSONResponse(status_code=422, content={"unpriceable": v.reason})
        return to_jsonable(v)

    @app.get("/bond/{isin}")
    def bond(isin: str):
        store = eng().store
        isin = isin.strip().upper()
        if isin not in store.bonds.index:
            return _err(404, f"{isin} is not in the reference data")
        b = store.bonds.loc[isin]
        ref = {c: _clean(b.get(c)) for c in _REF_COLS if c in b.index}
        p = store.prints.iloc[store.rows_of(isin)].tail(50)
        prints = [{c: _clean(r[c]) for c in ("date", "bucket", "n_trades", "value_lakh", "yield", "price", "spread_bp", "yield_type")}
                  for _, r in p.iterrows()]
        return {"reference": ref, "prints": prints}

    def history(isin: str, days: int, ticket: float, end: date | None = None) -> dict:
        e = eng()
        end = end or e.store.last_date + timedelta(days=1)
        key = (isin, days, ticket, end)
        if key in history_cache:
            return history_cache[key]
        start = end - timedelta(days=days - 1)
        dates = [start + timedelta(days=k) for k in range(days) if (start + timedelta(days=k)).weekday() < 5]
        h = e.value_history(isin, dates, ticket)
        h = h[h["status"] == "ok"]
        vals = [{"date": r.date.isoformat(), "price": r.clean_price, "q05": r.price_q05, "q25": r.price_q25, "q50": r.price_q50,
                 "q75": r.price_q75, "q95": r.price_q95, "spread_bp": r.spread_bp} for r in h.itertuples(index=False)]
        p = e.store.prints.iloc[e.store.rows_of(isin)]
        p = p[(p["date"] >= start) & (p["date"] <= end)]
        prints = [{"date": r["date"].isoformat(), "price": _clean(r["price"]), "bucket": r["bucket"], "value_lakh": _clean(r["value_lakh"]),
                   "spread_bp": _clean(r["spread_bp"])} for _, r in p.iterrows()]
        out = {"isin": isin, "ticket": ticket, "valuations": vals, "prints": prints,
               "fitted_through": None if e.fitted_through is None else str(e.fitted_through)}
        if len(history_cache) > 256:
            history_cache.clear()
        history_cache[key] = out
        return out

    @app.get("/history/{isin}")
    def get_history(isin: str, days: int = 60, ticket: str = "5", end: str | None = None):
        """Daily valuations over ``days`` calendar days ending on ``end`` (default: the day after the data)."""
        t = _parse_ticket(ticket)
        if t is None:
            return JSONResponse(status_code=422, content={"unpriceable": "invalid_ticket"})
        e = _parse_date(end) if end else None
        if end and e is None:
            return _err(400, "end must be YYYY-MM-DD")
        slots = app.state.heavy_slots["history"]
        if not slots.acquire(blocking=False):
            return _busy("history")
        try:
            return history(isin.strip().upper(), int(min(max(days, 5), 370)), t, e)
        finally:
            slots.release()

    # ------------------------------------------------------------------ many bonds at once
    @app.get("/api/info")
    def info():
        e = eng()
        b = e.store.bonds
        return {"data_dir": str(data_dir) if data_dir else None, "artifacts_dir": str(artifacts_dir) if artifacts_dir else None,
                "first_date": str(e.store.first_date), "data_through": str(e.store.last_date),
                "prints": int(len(e.store.prints)), "bonds_with_terms": int(b["conv_status"].isin(USABLE).sum()),
                "raw_available": raw_available(), "jobs_enabled": not read_only}

    @app.get("/api/universe")
    def universe(days: int = 30, as_of: str | None = None):
        """ISINs that traded in the ``days`` before ``as_of`` (default: the end of the data), most recent first."""
        e = eng()
        end = _parse_date(as_of) if as_of else e.store.last_date + timedelta(days=1)
        if end is None:
            return _err(400, "as_of must be YYYY-MM-DD")
        days = int(min(max(days, 1), 3650))
        p = e.store.prints.iloc[: e.store.n_before(end)]
        p = p[p["date"] >= end - timedelta(days=days)]
        isins = list(dict.fromkeys(p["isin"].to_numpy()[::-1]))
        usable = set(e.store.bonds.index[e.store.bonds["conv_status"].isin(USABLE)])
        return {"as_of": str(end), "days": days, "isins": [i for i in isins if i in usable][:MAX_BATCH]}

    @app.post("/api/batch")
    def batch(payload: dict = Body(...)):
        slots = app.state.heavy_slots["batch"]
        if not slots.acquire(blocking=False):
            return _busy("batch")
        try:
            return _batch(payload)
        finally:
            slots.release()

    def _batch(payload: dict):
        e = eng()
        raw = payload.get("isins") or []
        if isinstance(raw, str):
            raw = re.split(r"[\s,;]+", raw)
        if not isinstance(raw, list):
            return _err(400, "isins must be a list of ISINs or a string of them")
        isins = list(dict.fromkeys(str(i).strip().upper() for i in raw if str(i).strip()))
        if not isins:
            return _err(400, "give at least one ISIN")
        if len(isins) > MAX_BATCH:
            return _err(400, f"at most {MAX_BATCH:,} ISINs per batch")
        d = _parse_date(payload.get("as_of"))
        if d is None:
            return _err(400, "as_of must be YYYY-MM-DD")
        t = _parse_ticket(payload.get("ticket", 5))
        if t is None:
            return _err(400, "ticket must be a positive number of rupees lakh")
        df = e.value_batch(isins, d, t)
        name_col = "issuer_name" if "issuer_name" in e.store.bonds.columns else "description"
        names = e.store.bonds[name_col].reindex(df["isin"].to_numpy()).to_numpy() if name_col in e.store.bonds.columns else [None] * len(df)
        cols = ("isin", "status", "clean_price", "price_q05", "price_q95", "yield", "spread_bp", "anchor_kind")
        rows = [{"name": _clean(name), **{c: _clean(r[c]) for c in cols}} for r, name in zip(df.to_dict("records"), names)]
        return {"as_of": str(d), "ticket": t, "n": len(rows), "n_priced": int((df["status"] == "ok").sum()), "rows": rows}

    # ------------------------------------------------------------------ reports and documents
    def report_dir(rid: str) -> Path | None:
        if rid in REPORT_DIRS:
            return root / REPORT_DIRS[rid][1]
        if rid.startswith("ui-") and _UI_RUN_RE.match(rid[3:]):
            return root / "reports" / "ui" / rid[3:]
        return None

    def report_entry(rid: str, label: str, folder: Path) -> dict | None:
        h = folder / "headline.json"
        if not h.exists():
            return None
        try:
            headline = json.loads(h.read_text(encoding="utf-8"))
            config = json.loads((folder / "config.json").read_text(encoding="utf-8")) if (folder / "config.json").exists() else {}
        except (OSError, ValueError):
            return None
        return {"id": rid, "label": label, "created": datetime.fromtimestamp(h.stat().st_mtime).isoformat(timespec="minutes"),
                "headline": headline, "config": config}

    @app.get("/api/reports")
    def reports():
        out = [r for rid, (label, rel) in REPORT_DIRS.items() if (r := report_entry(rid, label, root / rel))]
        ui = root / "reports" / "ui"
        if ui.is_dir():
            for f in sorted(ui.iterdir(), reverse=True):
                when = datetime.strptime(f.name[9:], "%Y%m%d-%H%M%S").strftime("%d %b %Y, %H:%M") if _UI_RUN_RE.match(f.name) else ""
                if f.is_dir() and when and (r := report_entry(f"ui-{f.name}", f"Run from this page, {when}", f)):
                    out.append(r)
        return {"reports": out}

    @app.get("/api/reports/{rid}/files/{name}")
    def report_file(rid: str, name: str):
        folder = report_dir(rid)
        if folder is None or not _FILE_RE.match(name):
            return _err(404, "no such report file")
        f = (folder / name).resolve()
        if f.parent != folder.resolve() or not f.is_file():
            return _err(404, "no such report file")
        return FileResponse(f)

    @app.get("/api/docs/{name}")
    def doc(name: str):
        rel = DOCS.get(name)
        f = root / rel if rel else None
        if f is None or not f.is_file():
            return _err(404, f"no document {name!r}")
        return {"name": name, "path": rel, "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="minutes"),
                "markdown": f.read_text(encoding="utf-8")}

    @app.get("/api/data")
    def data_report():
        e = eng()
        b = e.store.bonds
        tiers = b["conv_status"].value_counts(dropna=False)
        return {"dir": str(data_dir) if data_dir else None, "first_date": str(e.store.first_date), "data_through": str(e.store.last_date),
                "prints": int(len(e.store.prints)), "bonds": int(len(b)), "bonds_traded": int(e.store.prints["isin"].nunique()),
                "convention_tiers": {("none" if pd.isna(k) else str(k)): int(v) for k, v in tiers.items()},
                "curves": {"first": str(e.store.curves.dates[0]), "last": str(e.store.curves.dates[-1]), "days": len(e.store.curves.dates)},
                "dq": e.store.dq, "raw_available": raw_available()}

    # ------------------------------------------------------------------ jobs
    def job_argv(kind: str, params: dict) -> tuple[list[str], str | None] | JSONResponse:
        py = [sys.executable, "-m", "bondval.cli"]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        d = str(data_dir) if data_dir else "data/processed"
        a = str(artifacts_dir) if artifacts_dir else "reports/fast/artifacts"
        if kind == "backtest":
            mode = params.get("mode", "fast")
            if mode not in ("fast", "full"):
                return _err(400, "mode must be fast or full")
            argv = py + ["backtest", "--data", d, f"--{mode}", "--out", f"reports/ui/backtest-{stamp}"]
            for k in ("test_start", "test_end"):
                if params.get(k):
                    v = _parse_date(params[k])
                    if v is None:
                        return _err(400, f"{k} must be YYYY-MM-DD")
                    argv += [f"--{k.replace('_', '-')}", v.isoformat()]
            return argv, f"ui-backtest-{stamp}"
        if kind == "bench":
            return py + ["bench", "--data", d, "--artifacts", a, "--out", f"reports/ui/bench-{stamp}.md",
                         "--n-kernel", "200000", "--n-single", "200", "--n-api", "100"], f"reports/ui/bench-{stamp}.md"
        if kind in ("build", "verify"):
            if not raw_available():
                return _err(412, "needs the raw NSE, FBIL and NSDL files under data/raw/ (see data/SOURCES.md)")
            if kind == "build":
                return py + ["build", "--out", "data/processed"], "data/processed"
            if not (root / "tools" / "verify.py").is_file() or not (root / "data" / "processed" / "prints.parquet").is_file():
                return _err(412, "needs tools/verify.py and a built data/processed store")
            return [sys.executable, "tools/verify.py", "--out", f"reports/ui/verification-{stamp}.md"], f"reports/ui/verification-{stamp}.md"
        return _err(404, f"unknown job {kind!r}")

    @app.post("/api/jobs/{kind}")
    def start_job(kind: str, params: dict = Body(default={})):
        if read_only:
            return _err(403, "jobs are turned off (server started with --read-only)")
        built = job_argv(kind, params or {})
        if isinstance(built, JSONResponse):
            return built
        argv, output = built
        try:
            job = runner.start(kind, argv, output)
        except JobBusy as exc:
            return _err(409, str(exc))
        return job.to_dict()

    @app.get("/api/jobs")
    def jobs():
        return {"jobs": [j.to_dict(tail_lines=3) for j in sorted(runner.jobs.values(), key=lambda j: -j.started)]}

    @app.get("/api/jobs/{jid}")
    def job(jid: str):
        j = runner.get(jid)
        return j.to_dict() if j else _err(404, "no such job")

    @app.get("/api/jobs/{jid}/output")
    def job_output(jid: str):
        j = runner.get(jid)
        if j is None or not j.output or not j.output.endswith(".md"):
            return _err(404, "this job has no text output")
        f = root / j.output
        if j.state != "done" or not f.is_file():
            return _err(404, "output not ready")
        return {"path": j.output, "markdown": f.read_text(encoding="utf-8")}

    @app.post("/api/reload")
    def reload():
        """Reload the store and models from disk (after a rebuild or a new backtest)."""
        if read_only:
            return _err(403, "reload is turned off (server started with --read-only)")
        if data_dir is None or artifacts_dir is None:
            return _err(412, "server was not started from folders it can reload")
        state["engine"] = Engine.load(Path(artifacts_dir), Path(data_dir))
        history_cache.clear()
        return info()

    @app.middleware("http")
    async def revalidate_ui(request, call_next):
        """The UI's files change between versions: make browsers revalidate them (cheap 304s when unchanged)."""
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
