import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# -----------------------------
# Metric Computations
# -----------------------------

def compute_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if r.std(ddof=0) == 0 or len(r) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=0) * np.sqrt(periods_per_year))


def compute_sortino(returns: pd.Series, periods_per_year: int = 252) -> float:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    downside = r[r < 0]
    denom = downside.std(ddof=0)
    if denom == 0 or len(r) == 0:
        return float("nan")
    return float(r.mean() / denom * np.sqrt(periods_per_year))


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    ec = pd.to_numeric(equity_curve, errors="coerce").dropna()
    if len(ec) == 0:
        return float("nan")
    running_max = ec.cummax()
    drawdown = ec / running_max - 1.0
    return float(drawdown.min())


def compute_volatility(returns: pd.Series, periods_per_year: int) -> float:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if len(r) == 0:
        return float("nan")
    return float(r.std(ddof=0) * np.sqrt(periods_per_year))


def ensure_returns_columns(df: pd.DataFrame) -> pd.DataFrame:
    dff = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(dff.index):
        dff.index = pd.to_datetime(dff.index)
    if "returns" not in dff.columns and "Close" in dff.columns:
        dff["returns"] = dff["Close"].pct_change().fillna(0)
    if "strategy_returns" not in dff.columns:
        pos = dff.get("position", 0.0)
        dff["strategy_returns"] = dff.get("returns", 0.0) * pd.Series(pos).shift(1).fillna(0)
    if "Cumulative_Strategy" not in dff.columns:
        dff["Cumulative_Strategy"] = (1 + dff["strategy_returns"]).cumprod()
    if "Cumulative_Market" not in dff.columns and "returns" in dff.columns:
        dff["Cumulative_Market"] = (1 + dff["returns"]).cumprod()
    return dff


def summarize_metrics(df: pd.DataFrame) -> Dict[str, float]:
    dff = ensure_returns_columns(df)
    sharpe = compute_sharpe(dff["strategy_returns"]) if "strategy_returns" in dff else float("nan")
    sortino = compute_sortino(dff["strategy_returns"]) if "strategy_returns" in dff else float("nan")
    max_dd = compute_max_drawdown(dff["Cumulative_Strategy"]) if "Cumulative_Strategy" in dff else float("nan")
    vol_daily = compute_volatility(dff["strategy_returns"], periods_per_year=252) if "strategy_returns" in dff else float("nan")
    vol_weekly = compute_volatility(dff["strategy_returns"].resample("W").sum(), periods_per_year=52) if pd.api.types.is_datetime64_any_dtype(dff.index) else float("nan")
    return {
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_dd,
        "Volatility (Daily)": vol_daily,
        "Volatility (Weekly)": vol_weekly,
    }


# -----------------------------
# Charts
# -----------------------------

def drawdown_series(equity_curve: pd.Series) -> pd.Series:
    ec = pd.to_numeric(equity_curve, errors="coerce").dropna()
    if not pd.api.types.is_datetime64_any_dtype(ec.index):
        ec.index = pd.to_datetime(ec.index)
    running_max = ec.cummax()
    return ec / running_max - 1.0


def plot_drawdown(df: pd.DataFrame, ticker: str) -> go.Figure:
    dff = ensure_returns_columns(df)
    dd = drawdown_series(dff["Cumulative_Strategy"]) if "Cumulative_Strategy" in dff else pd.Series(dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd.index, y=dd * 100, mode="lines", name="Drawdown (%)", line=dict(color="crimson")))
    fig.update_layout(title=f"{ticker} - Strategy Drawdown", xaxis_title="Date", yaxis_title="Drawdown (%)")
    return fig


def plot_cumulative(df: pd.DataFrame, ticker: str) -> go.Figure:
    dff = ensure_returns_columns(df)
    fig = make_subplots(rows=1, cols=1)
    if "Cumulative_Strategy" in dff:
        fig.add_trace(go.Scatter(x=dff.index, y=dff["Cumulative_Strategy"], mode="lines", name="Cumulative Strategy", line=dict(color="green")))
    if "Cumulative_Market" in dff:
        fig.add_trace(go.Scatter(x=dff.index, y=dff["Cumulative_Market"], mode="lines", name="Cumulative Buy & Hold", line=dict(color="gray", dash="dot")))
    fig.update_layout(title=f"{ticker} - Cumulative Returns", xaxis_title="Date", yaxis_title="Cumulative Return")
    return fig


def plot_comparison_heatmap(rows: Sequence[Dict[str, Any]], value_key: str = "strategy_return") -> go.Figure:
    # rows: list of result dicts with keys: ticker, strategy_label (optional), and value_key
    tickers = sorted({r.get("ticker", "-") for r in rows})
    strategies = sorted({r.get("strategy_label", "Strategy") for r in rows})
    matrix = []
    for strat in strategies:
        row_vals = []
        for t in tickers:
            val = next((r.get(value_key) for r in rows if r.get("ticker") == t and r.get("strategy_label", "Strategy") == strat), None)
            row_vals.append(val if val is not None else np.nan)
        matrix.append(row_vals)

    fig = go.Figure(data=go.Heatmap(
        z=np.array(matrix, dtype=float),
        x=tickers,
        y=strategies,
        colorscale="Viridis",
        colorbar=dict(title=value_key),
    ))
    fig.update_layout(title=f"Comparison Heatmap ({value_key})")
    return fig


# -----------------------------
# Save helpers
# -----------------------------

def save_figure(fig: go.Figure, base_path: str) -> Dict[str, Optional[str]]:
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    html_path = base_path + ".html"
    pdf_path = base_path + ".pdf"
    # HTML
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(fig.to_html(full_html=True, include_plotlyjs='cdn'))
    # PDF (optional)
    pdf_written = False
    try:
        fig.write_image(pdf_path)
        pdf_written = True
    except Exception:
        try:
            import plotly.io as pio  # type: ignore
            img_bytes = pio.to_image(fig, format="pdf")
            with open(pdf_path, "wb") as f:
                f.write(img_bytes)
            pdf_written = True
        except Exception:
            pass
    return {"html": html_path, "pdf": pdf_path if pdf_written else None}


# -----------------------------
# Public API
# -----------------------------

def _coerce_results_input(df_results: Union[pd.DataFrame, Sequence[Dict[str, Any]]]) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    if isinstance(df_results, pd.DataFrame):
        rows = df_results.to_dict(orient="records")
        return df_results, rows
    rows = list(df_results)
    df = pd.DataFrame(rows)
    return df, rows


def generate_analytics(df_results: Union[pd.DataFrame, Sequence[Dict[str, Any]]], per_ticker_data: Optional[Dict[str, pd.DataFrame]] = None, output_dir: str = "analytics") -> Dict[str, Any]:
    """
    Compute advanced metrics and produce charts for embedding.
    - df_results: DataFrame or list of dicts with keys like ticker, strategy_return, buy_hold_return, start_date, end_date, strategy_label
    - per_ticker_data: optional map ticker -> DataFrame containing time series to compute metrics/charts
    - output_dir: where to write HTML/PDF figures
    Returns a dict with metric tables and file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    df, rows = _coerce_results_input(df_results)

    # Compute metrics per ticker using time series when available
    metrics_records: List[Dict[str, Any]] = []
    for ticker in sorted({r.get("ticker", "-") for r in rows}):
        series_df = None
        if per_ticker_data and ticker in per_ticker_data:
            series_df = per_ticker_data[ticker]
        # Try to find a row with an attached df
        if series_df is None:
            series_df = next((r.get("df") for r in rows if r.get("ticker") == ticker and isinstance(r.get("df"), pd.DataFrame)), None)
        if isinstance(series_df, pd.DataFrame):
            sm = summarize_metrics(series_df)
        else:
            sm = {"Sharpe": float("nan"), "Sortino": float("nan"), "Max Drawdown": float("nan"), "Volatility (Daily)": float("nan"), "Volatility (Weekly)": float("nan")}
        record = {"ticker": ticker, **sm}
        metrics_records.append(record)

    metrics_df = pd.DataFrame(metrics_records)

    # Generate and save charts
    file_index: Dict[str, Dict[str, Optional[str]]] = {}
    for ticker in metrics_df["ticker"].dropna().unique():
        series_df = None
        if per_ticker_data and ticker in per_ticker_data:
            series_df = per_ticker_data[ticker]
        if series_df is None:
            series_df = next((r.get("df") for r in rows if r.get("ticker") == ticker and isinstance(r.get("df"), pd.DataFrame)), None)
        if isinstance(series_df, pd.DataFrame):
            dd_fig = plot_drawdown(series_df, ticker)
            cu_fig = plot_cumulative(series_df, ticker)
            file_index[f"{ticker}_drawdown"] = save_figure(dd_fig, os.path.join(output_dir, f"{ticker}_drawdown"))
            file_index[f"{ticker}_cumulative"] = save_figure(cu_fig, os.path.join(output_dir, f"{ticker}_cumulative"))

    # Heatmap across tickers/strategies
    if len(rows) > 0:
        heatmap_fig = plot_comparison_heatmap(rows, value_key="strategy_return")
        file_index["comparison_heatmap"] = save_figure(heatmap_fig, os.path.join(output_dir, "comparison_heatmap"))

    return {
        "metrics": metrics_df,
        "files": file_index,
    }


