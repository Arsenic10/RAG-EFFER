import re
import pandas as pd
import yfinance as yf

def safe_int(value, default=0):
    try:
        if value is None:
            return default
        s = str(value).strip()
        if s.lower() in {"", "none", "null"}:
            return default
        return int(float(s))
    except Exception:
        return default

def normalize_strategy_name(name: str) -> str:
    normalized = re.sub(r"\W+", "_", str(name).lower()).strip("_")
    return normalized or "custom_strategy"

def split_combined_strategies(strategy_str: str):
    if not strategy_str:
        return []
    cleaned = strategy_str.lower()
    cleaned = cleaned.replace("+", ",").replace("&", ",")
    cleaned = re.sub(r"\band\b", ",", cleaned)
    return [s.strip() for s in cleaned.split(",") if s.strip()]

def extract_code_from_response(response: str) -> str:
    code_blocks = re.findall(r"```(?:python)?\n(.*?)```", response, re.DOTALL | re.IGNORECASE)
    return code_blocks[0].strip() if code_blocks else response.strip()

def is_code_safe(code: str) -> bool:
    forbidden = [r"\bimport\b", r"\bexec\b", r"\beval\b", r"__import__", r"open\(", r"os\.", r"sys\."]
    return not any(re.search(p, code) for p in forbidden)

def combine_positions(positions, method="all") -> pd.Series:
    if not positions:
        raise ValueError("No positions to combine.")
    idx = positions[0].index
    dfp = pd.concat([p.reindex(idx).fillna(0) for p in positions], axis=1)
    combined = pd.Series(0.0, index=idx)
    if method == "all":
        combined[(dfp == 1).all(axis=1)] = 1.0
        combined[(dfp == -1).any(axis=1)] = -1.0
    elif method == "any":
        combined[(dfp == 1).any(axis=1)] = 1.0
        combined[(dfp == -1).any(axis=1)] = -1.0
    else:
        combined = dfp.iloc[:,0].copy()
    return combined.fillna(0.0)

def ensure_exchange_suffix(ticker: str) -> str:
    """
    Ensure the given ticker has the correct exchange suffix.
    Tries raw US ticker first, then NSE (.NS).
    Suppresses Yahoo Finance's 'Failed download' messages.
    """
    import io, contextlib, warnings
    import yfinance as yf

    t = ticker.strip().upper()

    def _try_download(symbol: str) -> bool:
        with warnings.catch_warnings(), io.StringIO() as f, contextlib.redirect_stderr(f):
            warnings.simplefilter("ignore", FutureWarning)
            df = yf.download(symbol, period="1d", interval="1d", progress=False, auto_adjust=True)
        return df is not None and not df.empty

    # Case 1: User already provided suffix (.NS, .BO, .NSE, .BSE, .US)
    if t.endswith((".NS", ".BO", ".NSE", ".BSE", ".US")):
        if _try_download(t):
            return t
        raise ValueError(f"No data found for ticker {t}")

    # Case 2: Try raw US ticker
    if _try_download(t):
        return t

    # Case 3: Try NSE ticker
    nse_ticker = f"{t}.NS"
    if _try_download(nse_ticker):
        return nse_ticker

    raise ValueError(f"Ticker '{ticker}' not found on Yahoo Finance (US or NSE)")
