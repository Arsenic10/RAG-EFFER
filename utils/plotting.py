import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Cache last created figures by ticker so reports can reuse them
_LAST_FIGURES: dict[str, go.Figure] = {}
_LAST_DATAFRAMES: dict[str, pd.DataFrame] = {}

def get_last_plot(ticker: str) -> go.Figure | None:
    return _LAST_FIGURES.get(ticker)

def get_last_data(ticker: str) -> pd.DataFrame | None:
    return _LAST_DATAFRAMES.get(ticker)

def plot_backtest(df: pd.DataFrame, ticker: str, show: bool = True) -> go.Figure:
    """
    Build two interactive graphs for a backtest and optionally display them:
    1. Daily Strategy Returns (%)
    2. Cumulative Returns (Strategy vs Buy & Hold)
    Returns the Plotly Figure object.
    """
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        df.index = pd.to_datetime(df.index)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.15,
        subplot_titles=(f"{ticker} - Strategy Returns (%)", f"{ticker} - Cumulative Returns")
    )

    # 🔹 Graph 1: Daily Strategy Returns (%)
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["strategy_returns"] * 100,  # convert to %
            mode="lines",
            name="Strategy Returns (%)",
            line=dict(color='orange')
        ),
        row=1, col=1
    )
    fig.update_yaxes(title_text="Returns (%)", row=1, col=1)

    # 🔹 Graph 2: Cumulative Returns
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Cumulative_Strategy"],
            mode="lines",
            name="Cumulative Strategy",
            line=dict(color='green', width=2)
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Cumulative_Market"],
            mode="lines",
            name="Cumulative Buy & Hold",
            line=dict(color='red', width=2, dash="dot")
        ),
        row=2, col=1
    )

    fig.update_yaxes(title_text="Cumulative Returns", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)

    fig.update_layout(height=800, showlegend=True)
    # store for reuse in reports
    try:
        _LAST_FIGURES[ticker] = fig
        _LAST_DATAFRAMES[ticker] = df.copy()
    except Exception:
        pass
    if show:
        fig.show()
    return fig
