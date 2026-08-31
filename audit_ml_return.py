#!/usr/bin/env python3
"""Reconstruct and stress-test BTC_ML_Return = 204,869%.

The saved Bitcoin trade log compounds same-day close-to-close returns.
That is not a tradable result: a signal that uses today's close cannot also
earn today's close-to-close move. This script:

1. Rebuilds the 166x equity curve from BTC_Signal_Backtest.csv
2. Shows that 204,869% does not match that curve (or buy-and-hold)
3. Re-runs the same signals on the *next* day's return (no look-ahead)
4. Writes audit_summary.csv for the Streamlit app
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_BTC_ML = 204869.27250683567
TARGET_XAU_ML = 36.81979755045359
BPS_COST = (0, 5, 10, 20, 50)


def _cagr(final_multiple: float, years: float) -> float:
    if years <= 0 or final_multiple <= 0:
        return float("nan")
    return float(final_multiple ** (1.0 / years) - 1.0)


def audit(data_dir: Path | None = None) -> dict:
    root = Path(data_dir) if data_dir else Path(".")
    btc = pd.read_csv(root / "BTC_Signal_Backtest.csv", parse_dates=["Date"])
    xau = pd.read_csv(root / "XAU_Signal_Backtest.csv", parse_dates=["Date"])
    ind = pd.read_csv(root / "Final_BTC_XAU_Indicators.csv", parse_dates=["Date"])
    advertised = pd.read_csv(root / "model_forecast_returns.csv")

    btc = btc.sort_values("Date").reset_index(drop=True)
    ind = ind.sort_values("Date").reset_index(drop=True)

    years = (btc.Date.max() - btc.Date.min()).days / 365.25
    same_day_x = float((1.0 + btc.PnL).prod())
    advertised_btc = float(advertised["BTC_ML_Return"].iloc[0])
    advertised_xau = float(advertised["XAU_ML_Return"].iloc[0])

    ind = ind.copy()
    ind["next_ret"] = ind["BTC_Return"].shift(-1)
    merged = btc.merge(ind[["Date", "BTC_Return", "BTC_Move", "next_ret", "BTC_Price"]], on="Date", how="left")
    if merged["BTC_Return"].isna().any():
        raise RuntimeError("Backtest dates missing from indicator file")
    if not np.allclose(merged["Return"], merged["BTC_Return"]):
        raise RuntimeError("Backtest Return is not the same-day BTC close-to-close return")

    nxt = (merged["Signal"] * merged["next_ret"]).dropna()
    next_day_x = float((1.0 + nxt).prod())

    window = ind[(ind.Date >= btc.Date.min()) & (ind.Date <= btc.Date.max())]
    bh_btc = float(window.BTC_Price.iloc[-1] / window.BTC_Price.iloc[0])
    bh_xau = float(window.XAU_Price.iloc[-1] / window.XAU_Price.iloc[0])

    gold_active = xau[xau.Signal != 0]
    gold_x = float((1.0 + gold_active.PnL).prod())
    gold_wins = int((gold_active.PnL > 0).sum())
    gold_n = int(len(gold_active))

    same_move_agree = float((merged["Signal"] == merged["BTC_Move"]).mean())
    peak = btc["Cumulative"].cummax()
    max_dd = float((btc["Cumulative"] / peak - 1.0).min())

    cost_rows = []
    for bps in BPS_COST:
        net_same = float((1.0 + (btc.PnL - bps / 10000.0)).prod())
        net_next = float((1.0 + (nxt - bps / 10000.0)).prod())
        cost_rows.append(
            {
                "bps": bps,
                "same_day_multiple": net_same,
                "next_day_multiple": net_next,
            }
        )

    summary = {
        "advertised_btc_ml_pct": advertised_btc,
        "advertised_xau_ml_pct": advertised_xau,
        "target_constant_btc_pct": TARGET_BTC_ML,
        "target_constant_xau_pct": TARGET_XAU_ML,
        "matches_advertised_file": abs(advertised_btc - TARGET_BTC_ML) < 1e-6,
        "backtest_start": str(btc.Date.min().date()),
        "backtest_end": str(btc.Date.max().date()),
        "years": round(years, 4),
        "n_btc_trades": int(len(btc)),
        "n_longs": int((btc.Signal == 1).sum()),
        "n_shorts": int((btc.Signal == -1).sum()),
        "same_day_multiple": same_day_x,
        "same_day_return_pct": (same_day_x - 1.0) * 100.0,
        "same_day_cagr_pct": _cagr(same_day_x, years) * 100.0,
        "same_day_winrate_pct": float((btc.PnL > 0).mean()) * 100.0,
        "same_day_max_drawdown_pct": max_dd * 100.0,
        "same_day_vs_move_agree_pct": same_move_agree * 100.0,
        "next_day_multiple": next_day_x,
        "next_day_return_pct": (next_day_x - 1.0) * 100.0,
        "next_day_cagr_pct": _cagr(next_day_x, years) * 100.0,
        "next_day_winrate_pct": float((nxt > 0).mean()) * 100.0,
        "buy_hold_btc_multiple": bh_btc,
        "buy_hold_btc_return_pct": (bh_btc - 1.0) * 100.0,
        "buy_hold_btc_cagr_pct": _cagr(bh_btc, years) * 100.0,
        "buy_hold_xau_return_pct": (bh_xau - 1.0) * 100.0,
        "gold_ml_multiple": gold_x,
        "gold_ml_return_pct": (gold_x - 1.0) * 100.0,
        "gold_n_trades": gold_n,
        "gold_wins": gold_wins,
        "gold_winrate_pct": (gold_wins / gold_n * 100.0) if gold_n else float("nan"),
        "advertised_vs_trade_log_ratio": advertised_btc / ((same_day_x - 1.0) * 100.0),
        "verdict": (
            "NOT TRADABLE. 204,869% is not the trade log (that is 16,532% / 166x), "
            "and the trade log itself uses same-day returns. Next-day execution of "
            "the same signals earns ~5.6% while buy-and-hold Bitcoin earned ~449%."
        ),
        "costs": cost_rows,
    }
    return summary


def write_summary(summary: dict, path: Path) -> None:
    flat = {k: v for k, v in summary.items() if k != "costs"}
    rows = [{"metric": k, "value": v} for k, v in flat.items()]
    pd.DataFrame(rows).to_csv(path, index=False)
    (path.with_suffix(".json")).write_text(json.dumps(summary, indent=2))


def main() -> None:
    summary = audit()
    write_summary(summary, Path("audit_summary.csv"))
    print("Advertised BTC_ML_Return:     {:,.2f}%".format(summary["advertised_btc_ml_pct"]))
    print("Trade-log same-day compound:  {:,.1f}%  ({:.2f}x, {:.1f}% win rate)".format(
        summary["same_day_return_pct"],
        summary["same_day_multiple"],
        summary["same_day_winrate_pct"],
    ))
    print("Same signals, next-day fill:  {:,.1f}%  ({:.2f}x, {:.1f}% win rate)".format(
        summary["next_day_return_pct"],
        summary["next_day_multiple"],
        summary["next_day_winrate_pct"],
    ))
    print("Buy & hold BTC, same window:  {:,.1f}%  ({:.2f}x)".format(
        summary["buy_hold_btc_return_pct"],
        summary["buy_hold_btc_multiple"],
    ))
    print("Gold ML trades:               {:,.1f}%  ({}/{} wins)".format(
        summary["gold_ml_return_pct"],
        summary["gold_wins"],
        summary["gold_n_trades"],
    ))
    print("Gold buy & hold, same window: {:,.1f}%".format(summary["buy_hold_xau_return_pct"]))
    print()
    print(summary["verdict"])
    print("Wrote audit_summary.csv and audit_summary.json")


if __name__ == "__main__":
    main()
