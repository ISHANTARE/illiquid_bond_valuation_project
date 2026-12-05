"""Sensitivity of the anchor to its peer-move credibility constant tau, per year.

tau was chosen during development on 2023-26 illiquid prints. This script checks whether a choice
made on 2022 alone would have picked a similar value, and how much MAE depends on it, so the
constant is not a hidden source of test-period overfitting. Writes docs/results/sensitivity.md.

    uv run python tools/sensitivity.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bondval.data.store import MarketStore
from bondval.eval.backtest import prepare
from bondval.model.anchor import MOVE_TAU_DAYS, move_weight
from bondval.model.peer import PeerIndex, peer_inputs

TAUS = [15.0, 30.0, 60.0, 120.0, 240.0, 480.0]


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    store = MarketStore.load(Path("data/processed"))
    peer = PeerIndex.build(peer_inputs(store))
    X, q, y, a, info = prepare(store, peer)
    own = (a["anchor_kind"] == "own").to_numpy()
    age = a["anchor_age"].to_numpy(dtype=float, na_value=np.nan)
    stale = (info["staleness_days"].to_numpy() >= 7) & own & np.isfinite(y)
    beta = move_weight(age)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw_delta = np.where(beta > 0, a["anchor_move_bp"].to_numpy() / beta, 0.0)
    base = a["anchor_bp"].to_numpy() - a["anchor_move_bp"].to_numpy()  # source spread before any move
    actual = info["actual_spread_bp"].to_numpy()
    year = np.array([d.year for d in store.prints["date"]])
    rows = []
    for yr in sorted(set(year[stale])):
        m = stale & (year == yr)
        row = {"year": int(yr), "n": int(m.sum()), "no move": float(np.mean(np.abs(base[m] - actual[m])))}
        for tau in TAUS:
            b = age[m] / (age[m] + tau)
            row[f"τ={tau:g}"] = float(np.mean(np.abs(base[m] + b * raw_delta[m] - actual[m])))
        row["full move"] = float(np.mean(np.abs(base[m] + raw_delta[m] - actual[m])))
        rows.append(row)
    df = pd.DataFrame(rows)
    cols = ["no move"] + [f"τ={t:g}" for t in TAUS] + ["full move"]
    pick_2022 = df.loc[df["year"] == 2022, cols].iloc[0].idxmin() if (df["year"] == 2022).any() else "–"
    lines = [
        "# Anchor sensitivity to the peer-move constant τ", "",
        f"Anchor-only MAE (bp of yield) on illiquid prints (no trade for ≥ 7 days) whose anchor is the bond's own last trade, per year.",
        f"The production value is τ = {MOVE_TAU_DAYS:g} days, chosen during development on 2023–26. **Choosing on 2022 alone picks `{pick_2022}`.**", "",
        "| " + " | ".join(["year", "n"] + cols) + " |", "|" + "---|" * (len(cols) + 2),
    ]
    for r in rows:
        lines.append("| " + " | ".join([str(r["year"]), f"{r['n']:,}"] + [f"{r[c]:.2f}" for c in cols]) + " |")
    spread = (df[[f"τ={t:g}" for t in (60.0, 120.0, 240.0)]].max(axis=1) - df[[f"τ={t:g}" for t in (60.0, 120.0, 240.0)]].min(axis=1)).max()
    prod = f"τ={MOVE_TAU_DAYS:g}"
    no_move_wins = [int(r["year"]) for r in rows if r["no move"] < r[prod]]
    diff = float(np.mean([r[prod] - r["no move"] for r in rows]))  # > 0: the production move is worse than no move
    lines += ["", f"Across τ ∈ [60, 240] the anchor MAE moves by at most {spread:.2f} bp in any year, so the conclusions do not hinge on the exact value.",
              f"The peer move itself adds nothing: leaving the last spread unmoved beats the production τ in {len(no_move_wins)} of {len(rows)} years "
              f"({', '.join(map(str, no_move_wins)) or 'none'}); averaged over years it is {abs(diff):.2f} bp {'worse' if diff > 0 else 'better'} than no move. "
              "The full, undamped move is clearly worse: day-to-day changes in a peer median mostly reflect which bonds happened to trade.",
              "The 2021–26 window doubled as development data: τ was chosen on it, as were the 3-month calibration window and the CQR fallback order.",
              "The GBM correction on top of the anchor is retrained walk-forward and never sees test months."]
    out = Path("docs/results/sensitivity.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
