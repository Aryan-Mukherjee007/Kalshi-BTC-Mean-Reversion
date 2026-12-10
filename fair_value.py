"""Step 2: fair value of each Kalshi BTC 15-minute contract, minute by minute.

    p = N( ln(btc / btc_ref) / (sigma * sqrt(tau - 2/3)) )

btc     = Coinbase close at the end of minute ts (known at ts)
btc_ref = Coinbase average of the minute before the open (known at the open)
sigma   = std of the last 60 one-minute Coinbase log returns, up to and including ts
tau     = minutes left until close. Only rows with tau >= 1 get a fair value.

Why tau - 2/3: settlement is the AVERAGE over the final minute. For a random walk,
the variance from now to that average is (tau - 1) full minutes plus 1/3 of the last
minute, i.e. tau - 2/3 minutes.

Input : kalshi_btc_minutes.csv, coinbase_minutes.csv (from step 1)
Output: kalshi_fv.csv  (adds sigma, tau, mid, spread, quoted, p, X, day, sample)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

TRAIN_DAYS = 14          # first 14 days = training, rest = test
VOL_WINDOW = 60          # minutes of returns used for sigma


def rolling_sigma(cb):
    """Per-minute std of 1-minute log returns over the last 60 minutes.
    Missing Coinbase minutes stay missing (no forward fill), so they do not
    show up as fake zero returns."""
    grid = np.arange(cb.index.min(), cb.index.max() + 60, 60)
    close = cb["close"].reindex(grid)
    r = np.log(close).diff()
    return r.rolling(VOL_WINDOW, min_periods=VOL_WINDOW // 2).std()


def add_fair_value(df, cb):
    df = df.copy()
    df["sigma"] = df["ts"].map(rolling_sigma(cb))
    df["tau"] = (df["close_ts"] - df["ts"]) / 60
    df["mid"] = (df["yes_bid"] + df["yes_ask"]) / 2
    df["spread"] = df["yes_ask"] - df["yes_bid"]
    # Two-sided quote: something to buy AND something to sell into.
    df["quoted"] = (df["yes_bid"] > 0) & (df["yes_ask"] < 1) & (df["spread"] > 0)

    ok = df["tau"] >= 1
    z = np.log(df["btc"] / df["btc_ref"]) / (df["sigma"] * np.sqrt(df["tau"] - 2 / 3))
    df["p"] = np.where(ok, norm.cdf(z), np.nan)
    df.loc[df["sigma"].isna() | df["btc"].isna() | df["btc_ref"].isna(), "p"] = np.nan
    df["X"] = np.where(df["quoted"], df["mid"] - df["p"], np.nan)

    # Train/test split by the window's open time (a window is never split).
    first_day = pd.to_datetime(df["open_ts"].min(), unit="s", utc=True).normalize()
    split_ts = int(first_day.timestamp()) + TRAIN_DAYS * 86400
    df["day"] = pd.to_datetime(df["open_ts"], unit="s", utc=True).dt.date
    df["sample"] = np.where(df["open_ts"] < split_ts, "train", "test")
    return df


def calibration_table(df, col, bins=10):
    """Predicted probability (binned) vs actual YES rate."""
    d = df.dropna(subset=[col]).copy()
    d["won"] = (d["result"] == "yes").astype(float)
    d["bin"] = pd.cut(d[col], np.linspace(0, 1, bins + 1), include_lowest=True)
    t = d.groupby("bin", observed=True).agg(pred=(col, "mean"), actual=("won", "mean"),
                                            n=("won", "size"))
    brier = ((d[col] - d["won"]) ** 2).mean()
    return t, brier


def main():
    df = pd.read_csv("kalshi_btc_minutes.csv")
    cb = pd.read_csv("coinbase_minutes.csv", index_col="ts")
    df = add_fair_value(df, cb)
    df.to_csv("kalshi_fv.csv", index=False)

    train = df[(df["sample"] == "train") & df["quoted"]]
    print(f"Rows: {len(df)}  with fair value: {df['p'].notna().sum()}  "
          f"quoted with X: {df['X'].notna().sum()}")
    print(f"Train windows: {df[df['sample']=='train']['ticker'].nunique()}  "
          f"Test windows: {df[df['sample']=='test']['ticker'].nunique()}")
    print(f"Median sigma (1-min): {df['sigma'].median()*1e4:.2f} bps")

    print("\n=== Calibration on TRAINING rows (tau >= 1) ===")
    for col, name in [("p", "Model fair value"), ("mid", "Kalshi mid")]:
        sub = train[train["tau"] >= 1]
        t, brier = calibration_table(sub, col)
        print(f"\n{name}: Brier score {brier:.4f} (lower is better)")
        print(t.round(3).to_string())
    print(f"\nGap X on training: mean {train['X'].mean():.4f}, "
          f"std {train['X'].std():.4f}")


if __name__ == "__main__":
    main()
