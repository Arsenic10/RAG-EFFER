import pandas as pd
import ta

def compute_rsi_position(df: pd.DataFrame, rsi_period: int, rsi_low: int, rsi_high: int) -> pd.DataFrame:
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.squeeze()  # ensure 1D
    rsi_obj = ta.momentum.RSIIndicator(close, window=int(rsi_period))
    rsi = rsi_obj.rsi()
    pos = pd.Series(0.0, index=df.index)
    pos[rsi < rsi_low] = 1.0
    pos[rsi > rsi_high] = -1.0
    pos = pos.shift(1).fillna(0.0)
    return pd.DataFrame({"position": pos})

def compute_macd_position(df: pd.DataFrame, macd_fast: int, macd_slow: int, macd_signal: int) -> pd.DataFrame:
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.squeeze()
    macd_obj = ta.trend.MACD(
        close,
        window_fast=int(macd_fast),
        window_slow=int(macd_slow),
        window_sign=int(macd_signal)
    )
    macd = macd_obj.macd()
    signal = macd_obj.macd_signal()
    pos = pd.Series(0.0, index=df.index)
    pos[(macd > signal) & (macd.shift(1) <= signal.shift(1))] = 1.0
    pos[(macd < signal) & (macd.shift(1) >= signal.shift(1))] = -1.0
    pos = pos.shift(1).fillna(0.0)
    return pd.DataFrame({"position": pos})

def compute_bollinger_position(df: pd.DataFrame, boll_window: int) -> pd.DataFrame:
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.squeeze()
    boll = ta.volatility.BollingerBands(close, window=int(boll_window))
    bb_high = boll.bollinger_hband()
    bb_low = boll.bollinger_lband()
    pos = pd.Series(0.0, index=df.index)
    pos[close < bb_low] = 1.0
    pos[close > bb_high] = -1.0
    pos = pos.shift(1).fillna(0.0)
    return pd.DataFrame({"position": pos})

def compute_ma_crossover_position(df: pd.DataFrame, short_window: int, long_window: int) -> pd.DataFrame:
    df = df.copy()
    df[f"{short_window}d_ma"] = df["Close"].rolling(window=int(short_window)).mean()
    df[f"{long_window}d_ma"] = df["Close"].rolling(window=int(long_window)).mean()
    signal = pd.Series(0.0, index=df.index)
    signal[df[f"{short_window}d_ma"] > df[f"{long_window}d_ma"]] = 1.0
    position = signal.diff().fillna(0.0)
    return pd.DataFrame({"position": position})
