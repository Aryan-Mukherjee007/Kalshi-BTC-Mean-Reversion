# Mean Reversion Against a Model Price in Kalshi 15-Minute Bitcoin Contracts

Shashwat Joshi, Anna Liu, Aryan Mukherjee, Nash Wu (December 2026)

IEOR 198 final project.

## Question

Does exiting when the gap between the Kalshi mid price and a model price closes give better risk-adjusted returns than holding the contract to settlement, after fees, the bid-ask spread and a one-minute delay?

## Method

- Fair value: a driftless random-walk digital price from Coinbase BTC-USD one-minute candles
- Gap: Kalshi mid minus model price, fit as AR(1) and turned into an s-score (following Avellaneda and Lee, 2010)
- Entry when the absolute s-score exceeds 1.25 and the gap exceeds the round-trip cost
- 1,993 settled windows, 16 Nov to 7 Dec 2026: settings fixed on the first 13 days, tested once on the last 8

## Out-of-sample results (PnL per contract)

| Exit | Costs | Trades | Per trade | t | Sharpe |
|---|---|---|---|---|---|
| Revert | Mid | 404 | 0.0107 | 0.68 | 5.02 |
| Revert | Bid/ask | 404 | -0.0144 | -0.92 | -6.78 |
| Revert | + Delay | 380 | -0.0120 | -0.79 | -5.44 |
| Settle | Mid | 404 | 0.0379 | 1.77 | 10.73 |
| Settle | Bid/ask | 404 | 0.0205 | 0.95 | 5.85 |
| Settle | + Delay | 380 | 0.0115 | 0.58 | 3.50 |

The gap mean-reverts quickly (AR coefficient 0.80, half-life about 3 minutes). Holding beats exiting by 3.5 cents per trade with bid/ask and fees (t = 2.57, p = 0.011), but the profit from holding is not statistically different from zero. We do not claim a profitable strategy.

## Contents

- Mean_Reversion_in_Kalshi_15-Minute_Bitcoin_Contracts.pdf: the full paper
- fair_value_and_trading_rules.py: the code excerpts printed in the paper

The full pipeline scripts described in the paper are not in this repository yet.
