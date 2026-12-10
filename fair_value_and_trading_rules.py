# Code excerpts as printed in the paper (Sections 3.1 and 3.3).
# These are fragments, not a runnable pipeline: inputs such as close, btc,
# btc_ref, tau, quotes and s are defined elsewhere.

# --- 3.1 Fair value and gap ---
sigma = log(close).diff().rolling(60, min_periods=30).std()  # data up to ts only
z = log(btc / btc_ref) / (sigma * sqrt(tau - 2/3))
p = norm.cdf(z)  # only for tau >= 1
X = (yes_bid + yes_ask) / 2 - p


# --- 3.3 Trading rules ---
def fee(price, c=100):  # Kalshi quadratic taker fee, per contract
    return ceil(0.07 * c * price * (1 - price) * 100 - 1e-9) / 100 / c


side = "YES" if s < -1.25 else "NO" if s > 1.25 else None
if side and abs(X - m) > spread + 2 * fee(mid):
    fill = quotes[t + lag]  # lag = 1 minute in the delay variant
