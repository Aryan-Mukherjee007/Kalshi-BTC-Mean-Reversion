"""Step 3: s-score mean reversion backtest (inspired by Avellaneda and Lee, 2010).

    python backtest.py           -> fit on training days, backtest training days
    python backtest.py --test    -> SAME frozen settings, run once on the test days

Gap X = Kalshi mid - model fair value. Fit X[t+1] = a + b X[t] on training
minutes (pairs only inside one market), then s = (X - m) / sigma_eq.

Six variants = 2 exits x 3 cost settings:
  exit  : "revert" (close when s crosses back) or "settle" (hold to $1/$0)
  cost  : "mid"    mid prices, no fees, no delay
          "bidask" buy at ask / sell at bid, taker fees, no delay
          "delay"  bid/ask, fees, and fill at the quotes one minute AFTER the signal
Entries are decided by the same rule in every variant, so the two exits always
share the same entries.

Capital and Sharpe: 1 contract per trade, one trade per 15-minute window, and
windows never overlap, so at most $1 per contract is at risk at a time. Capital
base = $1. Daily return = daily P&L / $1. Sharpe = mean/std of daily returns x
sqrt(365) (BTC and these markets trade every day).
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

# ---- FROZEN SETTINGS (chosen on training data only; do not edit after --test) ----
SETTINGS = {
    "entry": 1.25,        # buy YES if s < -1.25, buy NO if s > +1.25
    "exit_long": -0.50,   # close YES when s > -0.50
    "exit_short": 0.75,   # close NO when s < +0.75
    "use_filter": True,   # |X - m| must exceed spread + entry fee + exit fee
    "fee_rate": 0.07,     # Kalshi quadratic taker fee, fee_multiplier = 1 for KXBTC15M
    "fee_lot": 100,       # fee computed on a 100-contract order, reported per contract
}
TEST_LOCK = "results_test.json"


def fee(price, s=SETTINGS):
    """Per-contract taker fee: 0.07*C*P*(1-P) rounded UP to the cent, on C=fee_lot.
    (Rounding unit = $0.01 per Kalshi's fee schedule: assumption, not checked via API.)"""
    c = s["fee_lot"]
    raw = s["fee_rate"] * c * price * (1 - price)
    return math.ceil(raw * 100 - 1e-9) / 100 / c


def fit_ar1(train):
    """OLS of X[t+1] on X[t], consecutive minutes within the same market."""
    d = train.sort_values(["ticker", "ts"])
    nxt = d.groupby("ticker")[["X", "ts"]].shift(-1)
    ok = d["X"].notna() & nxt["X"].notna() & (nxt["ts"] == d["ts"] + 60)
    x, y = d.loc[ok, "X"].to_numpy(), nxt.loc[ok, "X"].to_numpy()
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    if not 0 < b < 1:
        raise SystemExit(f"b = {b:.4f} is not in (0, 1): no mean reversion to trade.")
    return {"a": a, "b": b, "m": a / (1 - b),
            "sigma_eq": resid.std(ddof=2) / math.sqrt(1 - b ** 2),
            "half_life_min": -math.log(2) / math.log(b), "n_pairs": int(ok.sum()),
            "r2": 1 - resid.var() / y.var()}


def add_s(df, ar):
    df = df.copy()
    df["s"] = (df["X"] - ar["m"]) / ar["sigma_eq"]
    return df


def buy_sell_prices(row, side, cost):
    """(price to open, price to close) for one contract on this row's quotes."""
    if cost == "mid":
        mid = row["mid"]
        return (mid, mid) if side == "YES" else (1 - mid, 1 - mid)
    if side == "YES":
        return row["yes_ask"], row["yes_bid"]
    return 1 - row["yes_bid"], 1 - row["yes_ask"]


def run_window(g, ar, cost, exit_mode, s=SETTINGS):
    """Simulate one 15-minute market. Returns a trade dict or None."""
    g = g.reset_index(drop=True)
    lag = 1 if cost == "delay" else 0
    use_fees = cost != "mid"
    close_ts = g["close_ts"].iloc[0]

    def fill_row(i):
        """Row whose quotes we trade at, or None if no tradable quote."""
        j = i + lag
        if j >= len(g) or g.at[j, "ts"] != g.at[i, "ts"] + 60 * lag:
            return None
        if g.at[j, "ts"] >= close_ts or not g.at[j, "quoted"]:
            return None
        return g.loc[j]

    pos, start = None, 0
    for i in range(len(g)):
        si = g.at[i, "s"]
        if pd.isna(si):
            continue
        if pos is None:
            side = "YES" if si < -s["entry"] else "NO" if si > s["entry"] else None
            if side is None:
                continue
            if s["use_filter"]:
                need = g.at[i, "spread"] + 2 * fee(g.at[i, "mid"])
                if abs(g.at[i, "X"] - ar["m"]) <= need:
                    continue
            r = fill_row(i)
            if r is None:
                continue
            price = buy_sell_prices(r, side, cost)[0]
            pos = {"ticker": g.at[i, "ticker"], "side": side, "day": g.at[i, "day"],
                   "signal_ts": int(g.at[i, "ts"]), "entry_ts": int(r["ts"]),
                   "tau_entry": g.at[i, "tau"], "s_entry": si,
                   "entry_price": price, "entry_fee": fee(price) if use_fees else 0.0}
            start = i + lag + 1          # exits are judged from the next minute on
        elif exit_mode == "revert" and i >= start:
            done = (si > s["exit_long"]) if pos["side"] == "YES" else (si < s["exit_short"])
            if not done:
                continue
            r = fill_row(i)
            if r is None:
                continue                 # no quote to exit into: try again next minute
            price = buy_sell_prices(r, pos["side"], cost)[1]
            pos.update(exit_ts=int(r["ts"]), exit_type="revert", exit_price=price,
                       exit_fee=fee(price) if use_fees else 0.0)
            break
    if pos is None:
        return None
    if "exit_type" not in pos:           # held to settlement, no exit fee
        won = (g.at[0, "result"] == "yes") == (pos["side"] == "YES")
        pos.update(exit_ts=int(close_ts), exit_type="settle",
                   exit_price=1.0 if won else 0.0, exit_fee=0.0)
    pos["pnl"] = pos["exit_price"] - pos["entry_price"] - pos["entry_fee"] - pos["exit_fee"]
    return pos


def backtest(df, ar, cost, exit_mode):
    trades = [run_window(g, ar, cost, exit_mode) for _, g in df.groupby("ticker", sort=False)]
    t = pd.DataFrame([x for x in trades if x is not None])
    if len(t):
        t = t.sort_values("entry_ts").reset_index(drop=True)
    return t


def max_drawdown(cum):
    return float((cum.cummax() - cum).max()) if len(cum) else 0.0


def metrics(t, days):
    """Summary stats. P&L in dollars per contract; capital base $1."""
    if not len(t):
        return {"trades": 0}
    daily = t.groupby("day")["pnl"].sum().reindex(days, fill_value=0.0)
    sd = daily.std()
    return {
        "trades": len(t),
        "total_pnl": t["pnl"].sum(),
        "pnl_per_trade": t["pnl"].mean(),
        "win_rate": (t["pnl"] > 0).mean(),
        "avg_price_paid": t["entry_price"].mean(),
        "settled_share": (t["exit_type"] == "settle").mean(),
        "sharpe_ann": daily.mean() / sd * math.sqrt(365) if sd > 0 else float("nan"),
        "max_drawdown": max_drawdown(t["pnl"].cumsum()),
    }


def btc_benchmark(days):
    """Buy-and-hold BTC on Coinbase over the same UTC days (capital $1)."""
    cb = pd.read_csv("coinbase_minutes.csv")
    cb["day"] = pd.to_datetime(cb["ts"] - 60, unit="s", utc=True).dt.date
    last = cb.groupby("day")["close"].last()
    first_open = cb.groupby("day")["close"].first()
    closes = last.reindex(days)
    prev = pd.concat([pd.Series([first_open.reindex(days).iloc[0]]), closes.iloc[:-1]])
    r = closes.to_numpy() / prev.to_numpy() - 1
    r = pd.Series(r, index=days)
    cum = (1 + r).cumprod()
    return {"trades": "-", "total_pnl": cum.iloc[-1] - 1,
            "sharpe_ann": r.mean() / r.std() * math.sqrt(365),
            "max_drawdown": float((1 - cum / cum.cummax()).max())}


def main():
    test_run = "--test" in sys.argv
    df = pd.read_csv("kalshi_fv.csv")
    df["day"] = pd.to_datetime(df["day"]).dt.date
    ar = fit_ar1(df[df["sample"] == "train"])
    print("=== AR(1) fit on TRAINING gaps ===")
    for k, v in ar.items():
        print(f"  {k:14s} {v:.5f}" if isinstance(v, float) else f"  {k:14s} {v}")

    sample = "test" if test_run else "train"
    if test_run and os.path.exists(TEST_LOCK):
        print(f"\nTest already run once; results in {TEST_LOCK}. Not re-running.")
        print(open(TEST_LOCK).read())
        return
    d = add_s(df[df["sample"] == sample], ar)
    days = sorted(d["day"].unique())

    rows, all_trades = {}, []
    for exit_mode in ("revert", "settle"):
        for cost in ("mid", "bidask", "delay"):
            t = backtest(d, ar, cost, exit_mode)
            name = f"{exit_mode}/{cost}"
            rows[name] = metrics(t, days)
            if len(t):
                all_trades.append(t.assign(variant=name))
    rows["BTC buy & hold"] = btc_benchmark(days)
    table = pd.DataFrame(rows).T
    print(f"\n=== {sample.upper()} results ({days[0]} to {days[-1]}, {len(days)} days) ===")
    print("P&L in $ per contract; capital $1; Sharpe from daily P&L x sqrt(365)")
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))

    trades = pd.concat(all_trades) if all_trades else pd.DataFrame()
    trades.to_csv(f"trades_{sample}.csv", index=False)
    table.to_csv(f"metrics_{sample}.csv")
    with open(f"ar1_{sample}.json", "w") as f:
        json.dump({"ar1": ar, "settings": SETTINGS}, f, indent=1)
    if test_run:
        with open(TEST_LOCK, "w") as f:
            json.dump({"ar1": ar, "settings": SETTINGS,
                       "metrics": json.loads(table.to_json(orient="index"))}, f, indent=1)


if __name__ == "__main__":
    main()
