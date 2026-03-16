import pandas as pd
import yfinance as yf
import warnings
import io
import re
import contextlib

from utils.helpers import combine_positions, ensure_exchange_suffix
from utils.plotting import plot_backtest

def _fetch_data(ticker: str, period: str = "1y") -> tuple[pd.DataFrame, str]:
    """Fetch historical data for a given ticker."""
    if not isinstance(ticker, str):
        ticker = "".join(ticker) if isinstance(ticker, (list, tuple)) else str(ticker)

    resolved_ticker = ensure_exchange_suffix(ticker)

    fractional_match = re.match(r"(\d*\.?\d+)y", period)
    if fractional_match:
        years = float(fractional_match.group(1))
        end = pd.Timestamp.today()
        start = end - pd.DateOffset(days=int(years * 365))
        with warnings.catch_warnings(), io.StringIO() as f, contextlib.redirect_stderr(f):
            warnings.simplefilter("ignore", FutureWarning)
            df = yf.download(resolved_ticker, start=start, end=end, progress=False)
        if df.empty:
            raise ValueError(f"No data found for {resolved_ticker}")
        return df, resolved_ticker

    with warnings.catch_warnings(), io.StringIO() as f, contextlib.redirect_stderr(f):
        warnings.simplefilter("ignore", FutureWarning)
        df = yf.download(resolved_ticker, period=period, progress=False)
    if df.empty:
        raise ValueError(f"No data found for {resolved_ticker}")
    return df, resolved_ticker

def _compute_returns(df: pd.DataFrame) -> tuple[float, float, pd.DataFrame]:
    """Compute strategy and buy & hold returns, add cumulative columns."""
    df = df.copy()
    df["position"] = df.get("position", 0.0)
    df["returns"] = df["Close"].pct_change().fillna(0)
    df["strategy_returns"] = df["returns"] * df["position"].shift(1).fillna(0)
    df["Cumulative_Strategy"] = (1 + df["strategy_returns"]).cumprod()
    df["Cumulative_Market"] = (1 + df["returns"]).cumprod()
    total_return = df["Cumulative_Strategy"].iloc[-1] - 1
    buy_hold = df["Cumulative_Market"].iloc[-1] - 1
    return total_return * 100, buy_hold * 100, df

def backtesting_agent(state: dict) -> dict:
    """Run backtests for each ticker and display interactive plots."""
    results = []
    state.setdefault("warnings", [])

    for raw_ticker in state.get("tickers", []):
        try:
            df, resolved_ticker = _fetch_data(raw_ticker, state.get("duration", "1y"))
        except Exception as e:
            state["warnings"].append(f"{raw_ticker}: failed to fetch data: {e}")
            continue

        positions = []
        for fn in state.get("part_functions", []):
            try:
                dfp = fn(df.copy())
                if "position" in dfp.columns:
                    positions.append(dfp["position"].fillna(0).astype(float))
                else:
                    state["warnings"].append(f"{resolved_ticker}: strategy function did not return 'position'")
            except Exception as e:
                state["warnings"].append(f"{resolved_ticker}: strategy function failed: {e}")

        # Combine positions safely
        if positions:
            df["position"] = combine_positions(positions, method="all")
        else:
            df["position"] = pd.Series(0.0, index=df.index)
            state["warnings"].append(f"{resolved_ticker}: no valid positions; defaulting to flat 0s")

        # Compute returns
        strat_ret, bh_ret, df = _compute_returns(df)

        # Display interactive plot
        try:
            plot_backtest(df, resolved_ticker)
        except Exception as e:
            state["warnings"].append(f"{resolved_ticker}: plotting failed: {e}")

        # Save results
        results.append({
            "ticker": resolved_ticker,
            "strategy_label": state.get("strategy_label", ""),
            "strategy_return": strat_ret,
            "buy_hold_return": bh_ret,
            "period": state.get("duration", "1y"),
            "start_date": str(df.index.min().date()),
            "end_date": str(df.index.max().date())
        })

    state["results"] = results
    return state
