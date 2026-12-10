"""Step 1: pull Kalshi BTC 15-minute markets and Coinbase 1-minute candles,
then check whether Coinbase is a good enough stand-in for the settlement index.

Run in Google Colab (paste into one cell). No API keys needed.
Output: kalshi_btc_minutes.csv  (one row per market per minute)
        coinbase_minutes.csv    (full BTC series: ts, close, avg)
"""
import time

import pandas as pd
import requests

KALSHI = "https://external-api.kalshi.com/trade-api/v2"
COINBASE = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
SERIES = "KXBTC15M"
DAYS = 21


def get(url, params=None):
    """GET with retries for rate limits and temporary server errors."""
    for attempt in range(6):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    raise RuntimeError(f"Gave up on {url}")


def to_ts(iso):
    return int(pd.Timestamp(iso).timestamp())


def settled_markets(start_ts, end_ts):
    rows, cursor = [], None
    while True:
        params = {"series_ticker": SERIES, "limit": 1000,
                  "min_close_ts": start_ts, "max_close_ts": end_ts}
        if cursor:
            params["cursor"] = cursor
        data = get(f"{KALSHI}/markets", params)
        rows += data["markets"]
        cursor = data.get("cursor")
        if not cursor:
            break
    return [m for m in rows if m.get("result") in ("yes", "no")]


def price(side):
    """Closing quote in dollars, or None if there was no quote."""
    value = (side or {}).get("close_dollars")
    return None if value is None else float(value)


def kalshi_minutes(market):
    open_ts, close_ts = to_ts(market["open_time"]), to_ts(market["close_time"])
    url = f"{KALSHI}/series/{SERIES}/markets/{market['ticker']}/candlesticks"
    data = get(url, {"start_ts": open_ts, "end_ts": close_ts, "period_interval": 1})
    return [{"ticker": market["ticker"], "open_ts": open_ts, "close_ts": close_ts,
             "ts": c["end_period_ts"],                # END of the minute
             "yes_bid": price(c.get("yes_bid")),
             "yes_ask": price(c.get("yes_ask")),
             "result": market["result"],
             "strike": market.get("floor_strike"),
             # actual BRTI settlement average (OUTCOME, never use in a signal)
             "brti_final": float(market["expiration_value"])
                           if market.get("expiration_value") else None}
            for c in data.get("candlesticks", [])]


def coinbase_minutes(start_ts, end_ts):
    rows = []
    for t in range(start_ts, end_ts, 300 * 60):       # max 300 candles per call
        iso = lambda x: pd.Timestamp(x, unit="s", tz="UTC").isoformat()
        rows += get(COINBASE, {"granularity": 60, "start": iso(t),
                               "end": iso(min(t + 299 * 60, end_ts))})
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["start", "low", "high", "open", "close", "volume"])
    df = df.drop_duplicates("start").sort_values("start")
    df["ts"] = df["start"] + 60                       # label by END, like Kalshi
    df["avg"] = df[["open", "high", "low", "close"]].mean(axis=1)
    return df.set_index("ts")[["close", "avg"]]


def main():
    end_ts = int(time.time()) // 900 * 900 - 3600
    start_ts = end_ts - DAYS * 86400

    print("Coinbase...")
    btc = coinbase_minutes(start_ts - 7200, end_ts)
    btc.to_csv("coinbase_minutes.csv")                 # full series, for volatility

    print("Kalshi market list...")
    markets = settled_markets(start_ts, end_ts)
    print(f"{len(markets)} settled markets. Pulling minutes (several minutes)...")
    if not markets:
        raise SystemExit("No markets returned. Check the series ticker, or whether "
                         "these dates moved to Kalshi's /historical endpoints.")

    rows = []
    for i, m in enumerate(markets, 1):
        rows += kalshi_minutes(m)
        time.sleep(0.1)
        if i % 200 == 0:
            print(f"  {i}/{len(markets)}")

    df = pd.DataFrame(rows)
    df = df.join(btc.rename(columns={"close": "btc", "avg": "btc_avg"}), on="ts")
    # Coinbase version of the two settlement averages: minute before open / close
    df["btc_ref"] = df["open_ts"].map(btc["avg"])
    df["btc_final"] = df["close_ts"].map(btc["avg"])
    df.to_csv("kalshi_btc_minutes.csv", index=False)

    w = df.drop_duplicates("ticker").dropna(subset=["btc_ref", "btc_final"])
    match = (w["btc_final"] >= w["btc_ref"]) == (w["result"] == "yes")
    move = (w["btc_final"] / w["btc_ref"] - 1).abs() * 1e4     # basis points
    spread = (df["yes_ask"] - df["yes_bid"]).dropna()

    print("\n=== GO / NO-GO ===")
    print(f"Windows checked:              {len(w)}")
    print(f"Coinbase matches settlement:  {match.mean():.1%}")
    print(f"  when BTC moved > 2 bps:     {match[move > 2].mean():.1%}")
    print(f"Median spread:                {spread.median() * 100:.1f} cents")
    print(f"90th percentile spread:       {spread.quantile(0.9) * 100:.1f} cents")
    print(f"Minutes missing BTC price:    {df['btc'].isna().mean():.1%}")
    gap = (w["btc_ref"] / w["strike"] - 1).abs() * 1e4
    print(f"Coinbase vs BRTI strike gap:  median {gap.median():.2f} bps, "
          f"90th pct {gap.quantile(0.9):.2f} bps")
    true_move = (w["brti_final"] / w["strike"] - 1).abs() * 1e4
    print(f"Windows with BRTI move < gap: {(true_move < gap).mean():.1%} "
          f"(where Coinbase can't be trusted to call direction)")


if __name__ == "__main__":
    main()
