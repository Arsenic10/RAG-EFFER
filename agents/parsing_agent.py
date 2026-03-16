import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from utils.helpers import safe_int, split_combined_strategies

load_dotenv()
_llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

PROMPT = """
You are a strict parser. Extract the following from the user query:
- Tickers (1+; raw, user may omit .NS/.BO suffix)
- Strategy: a single string that may mention multiple parts
- Duration as a Yahoo Finance period (1mo,3mo,6mo,1y,2y,5y,10y,max). Default 1y.

Return EXACTLY in this format:

Tickers: AAPL, RELIANCE
Strategy: rsi + macd
Duration: 1y
"""

def _parse_response(text: str) -> dict:
    values = {}
    for line in text.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            values[k.strip()] = v.strip()
    return {
        "tickers": [t.strip().upper() for t in values.get("Tickers", "").split(",") if t.strip()],
        "strategy_raw": values.get("Strategy", ""),
        "duration": values.get("Duration", "1y"),
    }

def parsing_agent(state: dict) -> dict:
    query = state["query"]
    resp = _llm.invoke(f'{PROMPT}\n\nQuery: "{query}"').content
    parsed = _parse_response(resp)
    strategy_parts = split_combined_strategies(parsed["strategy_raw"])
    state.update({
        "tickers": parsed["tickers"],
        "strategy_parts": strategy_parts,
        "duration": parsed["duration"],
        "strategy_label": parsed["strategy_raw"],
        "raw_llm_parse": resp,
    })
    return state
