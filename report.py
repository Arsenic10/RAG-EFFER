import os
from typing import Any, Dict, Optional, List

import pandas as pd


def _coerce_results_to_dict(results: Any, ticker: str) -> Dict[str, Any]:
    """
    Normalize various `results` shapes into a dict we can work with.
    Accepted inputs:
    - dict with keys like 'ticker', 'strategy_return', 'buy_hold_return', 'period', 'start_date', 'end_date', 'df', 'figure'
    - pandas DataFrame that includes columns needed for plotting and metrics
    """
    # Already a mapping
    if isinstance(results, dict):
        out = dict(results)
        out.setdefault("ticker", ticker)
        return out

    # A DataFrame from the pipeline
    if isinstance(results, pd.DataFrame):
        df = results
        df_index = pd.to_datetime(df.index)
        info: Dict[str, Any] = {
            "ticker": ticker,
            "df": df,
            "start_date": str(df_index.min().date()) if len(df_index) else "-",
            "end_date": str(df_index.max().date()) if len(df_index) else "-",
        }
        return info

    # Unknown shape
    return {"ticker": ticker}


def _build_summary_dataframe(res: Dict[str, Any]) -> pd.DataFrame:
    """Create a 1-row DataFrame summary from result dict fields if present."""
    data = {
        "Ticker": [res.get("ticker", "-")],
        "Strategy Return (%)": [res.get("strategy_return")],
        "Buy & Hold (%)": [res.get("buy_hold_return")],
        "Period": [res.get("period")],
        "Start": [res.get("start_date") or res.get("start")],
        "End": [res.get("end_date") or res.get("end")],
    }
    return pd.DataFrame(data)


def _resolve_figure(res: Dict[str, Any]) -> Optional[Any]:
    """
    Try to obtain a Plotly figure to include in the report:
    1) Use `results["figure"]` if provided by the pipeline.
    2) If a DataFrame is present, reuse existing figure builder from `report_generator`.
    3) As a last resort, call the plotting helper (which displays the chart but does not return a figure),
       in which case we will skip embedding in the HTML/PDF.
    """
    fig = res.get("figure")
    if fig is not None:
        return fig

    df = res.get("df")
    ticker = res.get("ticker", "-")
    if isinstance(df, pd.DataFrame) and len(df) > 0:
        # Ensure required columns exist for plotting
        try:
            dff = df.copy()
            if not pd.api.types.is_datetime64_any_dtype(dff.index):
                dff.index = pd.to_datetime(dff.index)
            if "returns" not in dff.columns and "Close" in dff.columns:
                dff["returns"] = dff["Close"].pct_change().fillna(0)
            if "strategy_returns" not in dff.columns:
                # If no explicit strategy returns, derive from returns and position if available
                pos = dff.get("position", 0.0)
                dff["strategy_returns"] = dff.get("strategy_returns", dff.get("returns", 0.0) * pd.Series(pos).shift(1).fillna(0)).astype(float)
            if "Cumulative_Strategy" not in dff.columns:
                dff["Cumulative_Strategy"] = (1 + dff["strategy_returns"]).cumprod()
            if "Cumulative_Market" not in dff.columns:
                base_returns = dff.get("returns")
                if base_returns is not None:
                    dff["Cumulative_Market"] = (1 + base_returns).cumprod()
        except Exception:
            dff = df

        try:
            # Use plotting utility that now returns a figure
            from utils.plotting import plot_backtest  # type: ignore

            return plot_backtest(dff, ticker, show=False)
        except Exception:
            pass

    # Fallback: if no df or figure, try using the last on-screen plot for this ticker
    if fig is None:
        try:
            from utils.plotting import get_last_plot  # type: ignore

            cached = get_last_plot(ticker)
            if cached is not None:
                return cached
        except Exception:
            pass

    return None


def _compose_html(summary_df: pd.DataFrame, fig: Optional[Any], title: str, extra_sections: Optional[List[str]] = None) -> str:
    """Assemble a self-contained HTML with summary table, main figure, and optional extra sections."""
    table_html = summary_df.to_html(index=False, float_format=lambda x: f"{x:.2f}" if isinstance(x, (int, float)) else str(x))
    sections: List[str] = [
        f"<h1 style='font-family:Segoe UI,Arial'>{title}</h1>",
        table_html,
    ]

    if fig is not None:
        try:
            fig_html = fig.to_html(full_html=False, include_plotlyjs=True)
            sections.append(fig_html)
        except Exception:
            pass

    if extra_sections:
        sections.extend(extra_sections)

    html = (
        "<!DOCTYPE html>\n"
        "<html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{title}</title>"
        "</head><body style='margin:24px'>"
        + "\n".join(sections)
        + "</body></html>"
    )
    return html


def _write_pdf_from_fig(fig: Any, pdf_path: str) -> bool:
    """
    Try to write a PDF using Plotly's Kaleido engine if available.
    Returns True on success, False otherwise.
    """
    try:
        # fig.write_image infers format from extension; requires kaleido
        fig.write_image(pdf_path)
        return True
    except Exception:
        try:
            # Alternative using plotly.io
            import plotly.io as pio  # type: ignore

            img_bytes = pio.to_image(fig, format="pdf")
            with open(pdf_path, "wb") as f:
                f.write(img_bytes)
            return True
        except Exception:
            return False


def generate_report(results, ticker: str):
    """
    Generate an HTML and PDF report for the given backtesting results.

    Inputs: results (dict or DataFrame) containing at minimum: ticker, strategy return %, buy & hold %,
            period, start, end, and optionally 'df' (DataFrame) and 'figure' (Plotly Figure).

    Outputs: Save reports to reports/<ticker>_report.html and reports/<ticker>_report.pdf.
    """
    # Normalize results shape
    res = _coerce_results_to_dict(results, ticker)

    # Build summary table
    summary_df = _build_summary_dataframe(res)

    # Resolve or build a figure by reusing existing plotting code
    fig = _resolve_figure(res)

    # Compose HTML
    safe_ticker = (res.get("ticker") or ticker or "REPORT").replace("/", "-")
    out_dir = os.path.join("reports")
    os.makedirs(out_dir, exist_ok=True)
    html_path = os.path.join(out_dir, f"{safe_ticker}_report.html")
    pdf_path = os.path.join(out_dir, f"{safe_ticker}_report.pdf")

    # Build analytics extras (metrics and additional charts)
    extra_sections: List[str] = []
    df_for_analytics = res.get("df")
    if not isinstance(df_for_analytics, pd.DataFrame):
        # Try from plotting cache
        try:
            from utils.plotting import get_last_data  # type: ignore
            df_for_analytics = get_last_data(safe_ticker) or df_for_analytics
        except Exception:
            pass
    if isinstance(df_for_analytics, pd.DataFrame) and len(df_for_analytics) > 0:
        try:
            from utils.analytics import ensure_returns_columns, summarize_metrics, plot_drawdown, plot_cumulative  # type: ignore

            dff = ensure_returns_columns(df_for_analytics)
            metrics = summarize_metrics(dff)
            metrics_df = pd.DataFrame([{**{"Ticker": safe_ticker}, **metrics}])
            extra_sections.append("<h2 style='margin-top:24px'>Analytics</h2>")
            extra_sections.append(metrics_df.to_html(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else str(x)))

            # Additional figures; include Plotly JS even if main fig missing
            try:
                dd_fig = plot_drawdown(dff, safe_ticker)
                extra_sections.append("<h3 style='margin-top:16px'>Drawdown</h3>")
                extra_sections.append(dd_fig.to_html(full_html=False, include_plotlyjs=(True if fig is None else False)))
            except Exception:
                pass
            try:
                cu_fig = plot_cumulative(dff, safe_ticker)
                extra_sections.append("<h3 style='margin-top:16px'>Cumulative Returns</h3>")
                extra_sections.append(cu_fig.to_html(full_html=False, include_plotlyjs=False))
            except Exception:
                pass
        except Exception:
            pass

    html = _compose_html(summary_df, fig, title=f"Backtest Report - {safe_ticker}", extra_sections=extra_sections)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    # Prefer generating PDF from full HTML so all charts are included
    pdf_written = False
    try:
        import pdfkit  # type: ignore
        pdfkit.from_string(html, pdf_path)
        pdf_written = True
    except Exception:
        # Fallback to single-figure export if possible
        if fig is not None:
            pdf_written = _write_pdf_from_fig(fig, pdf_path)

    return {
        "html_path": html_path,
        "pdf_path": pdf_path if pdf_written else None,
    }


