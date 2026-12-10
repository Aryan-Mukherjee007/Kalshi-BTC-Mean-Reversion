"""Step 4: labeled charts for the report.

    python plots.py          -> charts from training results
    python plots.py test     -> charts from test results (after backtest.py --test)

Writes PNGs into figures/.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fair_value import calibration_table

SAMPLE = "test" if len(sys.argv) > 1 and sys.argv[1] == "test" else "train"
OUT = "figures"
COLORS = {"mid": "#9aa5b1", "bidask": "#3b6fb6", "delay": "#c8553d"}
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}_{SAMPLE}.png")
    plt.close(fig)
    print(f"  {OUT}/{name}_{SAMPLE}.png")


def calibration(df):
    d = df[(df["sample"] == SAMPLE) & df["quoted"] & (df["tau"] >= 1)]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for col, label, c in [("p", "Model fair value", "#3b6fb6"),
                          ("mid", "Kalshi mid price", "#c8553d")]:
        t, brier = calibration_table(d, col)
        ax.plot(t["pred"], t["actual"], "o-", color=c, label=f"{label} (Brier {brier:.3f})")
    ax.set(xlabel="Predicted probability of YES", ylabel="Actual share settling YES",
           title=f"Calibration, {SAMPLE} minutes (tau >= 1)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "calibration")


def example_window(df, ar):
    d = df[(df["sample"] == SAMPLE) & df["X"].notna()]
    # the window with the largest absolute gap, to show what a signal looks like
    tk = d.loc[(d["X"] - ar["m"]).abs().idxmax(), "ticker"]
    g = df[df["ticker"] == tk]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    a1.fill_between(g["tau"], g["yes_bid"], g["yes_ask"], alpha=0.25, label="Kalshi bid-ask")
    a1.plot(g["tau"], g["mid"], label="Kalshi mid")
    a1.plot(g["tau"], g["p"], label="Model fair value p")
    a1.set(ylabel="Price of YES ($)", title=f"Example window {tk} (result: {g['result'].iloc[0]})")
    a1.legend(fontsize=8)
    s = (g["X"] - ar["m"]) / ar["sigma_eq"]
    a2.plot(g["tau"], s, "k.-", label="s-score")
    for y, ls in [(1.25, "--"), (-1.25, "--"), (-0.5, ":"), (0.75, ":")]:
        a2.axhline(y, ls=ls, color="gray", lw=1)
    a2.set(xlabel="Minutes left until close (tau)", ylabel="s-score")
    a2.invert_xaxis()
    a2.legend(fontsize=8)
    save(fig, "example_window")


def s_hist(df, ar):
    d = df[(df["sample"] == SAMPLE) & df["X"].notna()]
    s = ((d["X"] - ar["m"]) / ar["sigma_eq"]).clip(-6, 6)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(s, bins=80, color="#3b6fb6", alpha=0.8)
    for y in (-1.25, 1.25):
        ax.axvline(y, color="#c8553d", ls="--", lw=1)
    ax.set(xlabel="s-score (clipped at +/-6)", ylabel="Number of minutes",
           title=f"Distribution of s-scores, {SAMPLE}; dashed = entry cutoffs")
    save(fig, "s_score_hist")


def cumulative_pnl():
    t = pd.read_csv(f"trades_{SAMPLE}.csv")
    t["time"] = pd.to_datetime(t["exit_ts"], unit="s", utc=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, exit_mode, title in [(axes[0], "revert", "Exit when gap closes"),
                                 (axes[1], "settle", "Hold to settlement")]:
        for cost, label in [("mid", "Mid, no fees, no delay"), ("bidask", "Bid/ask + fees"),
                            ("delay", "Bid/ask + fees + 1-min delay")]:
            g = t[t["variant"] == f"{exit_mode}/{cost}"].sort_values("exit_ts")
            ax.plot(g["time"], g["pnl"].cumsum(), color=COLORS[cost],
                    label=f"{label} ({len(g)} trades)")
        ax.axhline(0, color="k", lw=0.8)
        ax.set(title=title, xlabel="Date (UTC)")
        ax.legend(fontsize=7)
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Cumulative P&L ($ per contract)")
    fig.suptitle(f"Cumulative P&L, {SAMPLE} days")
    save(fig, "cumulative_pnl")


def ar_scatter(df):
    d = df[df["sample"] == "train"].sort_values(["ticker", "ts"])
    nxt = d.groupby("ticker")[["X", "ts"]].shift(-1)
    ok = d["X"].notna() & nxt["X"].notna() & (nxt["ts"] == d["ts"] + 60)
    x, y = d.loc[ok, "X"], nxt.loc[ok, "X"]
    b, a = np.polyfit(x, y, 1)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(x, y, s=2, alpha=0.15)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a + b * xs, "r", label=f"X[t+1] = {a:.4f} + {b:.3f} X[t]")
    ax.set(xlabel="Gap X at minute t", ylabel="Gap X at minute t+1",
           title="AR(1) fit of the gap (training)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/ar1_fit_train.png")
    plt.close(fig)
    print(f"  {OUT}/ar1_fit_train.png")


def main():
    df = pd.read_csv("kalshi_fv.csv")
    ar = json.load(open(f"ar1_{SAMPLE}.json"))["ar1"]
    calibration(df)
    example_window(df, ar)
    s_hist(df, ar)
    cumulative_pnl()
    ar_scatter(df)


if __name__ == "__main__":
    main()
