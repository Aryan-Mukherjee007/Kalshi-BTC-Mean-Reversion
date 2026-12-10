"""Step 5: extra statistics quoted in the paper.

    python paper_stats.py      (run after backtest.py and backtest.py --test)

Prints:
  - sample facts for the Dataset section (dates, window counts, YES share, BTC range)
  - Brier scores and spread for the Results section (calibration)
  - per-trade t-tests (Table 3/4 "t" column)
  - paired settle-minus-revert t-tests on identical entries (Table 5)
"""
import pandas as pd
from scipy import stats

from fair_value import calibration_table


def sample_facts(df):
    for s in ("train", "test"):
        d = df[df["sample"] == s]
        w = d.drop_duplicates("ticker")
        print(f"{s:5s} {pd.to_datetime(d.open_ts.min(), unit='s')} to "
              f"{pd.to_datetime(d.close_ts.max(), unit='s')}  windows {d.ticker.nunique()}  "
              f"YES share {(w.result == 'yes').mean():.3f}")
    cb = pd.read_csv("coinbase_minutes.csv")
    print(f"BTC min {cb.close.min():.2f}  max {cb.close.max():.2f}  "
          f"first {cb.close.iloc[0]:.2f}  last {cb.close.iloc[-1]:.2f}")
    print(f"Share of minutes with a two-sided quote: {df.quoted.mean():.3f}")


def calibration_and_trades(df):
    for s in ("train", "test"):
        d = df[(df["sample"] == s) & df["quoted"] & (df["tau"] >= 1)]
        print(f"\n[{s}] quoted minutes {len(d)}  "
              f"Brier model {calibration_table(d, 'p')[1]:.4f}  "
              f"Brier Kalshi mid {calibration_table(d, 'mid')[1]:.4f}  "
              f"median spread {d.spread.median() * 100:.2f} cents")

        t = pd.read_csv(f"trades_{s}.csv")
        for v, g in t.groupby("variant"):          # H0: mean per-trade P&L = 0
            ts, p = stats.ttest_1samp(g.pnl, 0)
            print(f"  {v:14s} n={len(g):4d} mean={g.pnl.mean():+.4f}  t={ts:+.2f}  p={p:.3f}")

        for c in ("mid", "bidask", "delay"):       # same entries -> paired difference
            a = t[t.variant == f"settle/{c}"].set_index("ticker").pnl
            b = t[t.variant == f"revert/{c}"].set_index("ticker").pnl
            d_i = (a - b).dropna()
            ts, p = stats.ttest_1samp(d_i, 0)
            print(f"  settle-revert {c:6s}: mean diff {d_i.mean():+.4f}  "
                  f"t={ts:.2f}  p={p:.3f}  n={len(d_i)}")


if __name__ == "__main__":
    df = pd.read_csv("kalshi_fv.csv")
    sample_facts(df)
    calibration_and_trades(df)
