"""FastAPI service: valuation endpoints plus a static, dependency-free valuation UI."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from bondval.engine import Engine, Unpriceable, Valuation, to_jsonable

STATIC = Path(__file__).parent / "static"
_REF_COLS = ["isin", "issuer_name", "description", "coupon_pct", "frequency", "maturity_date", "face_value", "issue_size",
             "grade", "rating_raw", "sector", "issuer_nature", "is_psu", "conv_status", "yield_basis"]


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


def _parse_ticket(ticket: str) -> float | None:
    try:
        return float(ticket)
    except (TypeError, ValueError):
        return None


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="bondval", description="Illiquid Indian corporate bond valuation with calibrated uncertainty")
    store = engine.store

    def value(isin: str, as_of: str, ticket: str) -> Valuation | Unpriceable:
        try:
            d = date.fromisoformat(as_of)
        except (TypeError, ValueError):
            return Unpriceable("as_of_out_of_range")
        t = _parse_ticket(ticket)
        if t is None:
            return Unpriceable("invalid_ticket")
        return engine.value(isin.strip().upper(), d, t)

    @app.get("/health")
    def health():
        return {"status": "ok", "data_through": str(store.last_date)}

    @app.get("/value")
    def get_value(isin: str, as_of: str, ticket: str = "5"):
        v = value(isin, as_of, ticket)
        if isinstance(v, Unpriceable):
            return JSONResponse(status_code=422, content={"unpriceable": v.reason})
        return to_jsonable(v)

    @app.get("/bond/{isin}")
    def bond(isin: str):
        isin = isin.strip().upper()
        if isin not in store.bonds.index:
            return JSONResponse(status_code=404, content={"error": f"{isin} is not in the reference data"})
        b = store.bonds.loc[isin]
        ref = {c: _clean(b.get(c)) for c in _REF_COLS if c in b.index}
        p = store.prints[store.prints["isin"] == isin].tail(50)
        prints = [{c: _clean(r[c]) for c in ("date", "bucket", "n_trades", "value_lakh", "yield", "price", "spread_bp", "yield_type")}
                  for _, r in p.iterrows()]
        return {"reference": ref, "prints": prints}

    @lru_cache(maxsize=256)
    def history(isin: str, days: int, ticket: float) -> dict:
        end = store.last_date + timedelta(days=1)
        start = end - timedelta(days=days - 1)
        vals = []
        d = start
        while d <= end:
            if d.weekday() < 5:
                v = engine.value(isin, d, ticket)
                if isinstance(v, Valuation):
                    qp = v.quantiles["price"]
                    vals.append({"date": d.isoformat(), "price": v.clean_price, "q05": qp[0.05], "q25": qp[0.25], "q50": qp[0.5],
                                 "q75": qp[0.75], "q95": qp[0.95], "spread_bp": v.spread_bp})
            d += timedelta(days=1)
        p = store.prints[(store.prints["isin"] == isin) & (store.prints["date"] >= start)]
        prints = [{"date": r["date"].isoformat(), "price": _clean(r["price"]), "bucket": r["bucket"], "value_lakh": _clean(r["value_lakh"]),
                   "spread_bp": _clean(r["spread_bp"])} for _, r in p.iterrows()]
        return {"isin": isin, "ticket": ticket, "valuations": vals, "prints": prints}

    @app.get("/history/{isin}")
    def get_history(isin: str, days: int = 60, ticket: str = "5"):
        t = _parse_ticket(ticket)
        if t is None or not np.isfinite(t) or t <= 0:
            return JSONResponse(status_code=422, content={"unpriceable": "invalid_ticket"})
        return history(isin.strip().upper(), int(min(max(days, 5), 370)), t)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
