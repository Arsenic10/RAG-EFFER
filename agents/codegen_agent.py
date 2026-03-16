import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from utils.helpers import extract_code_from_response, is_code_safe

load_dotenv()
_llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

CODEGEN_PROMPT = """
You are a Python trading strategy code generator.

Given a strategy type and its parameters, generate a Python function implementing it.

Strategy_Type: {strategy_type}   # e.g., RSI, MA_CROSSOVER, MACD, BOLLINGER
Parameters: {params}             # e.g., RSI_Low=25, RSI_High=75, RSI_Period=14

Guidelines:
1. Function must accept a pandas DataFrame with ['Open','High','Low','Close','Volume'].
2. Function must return the same DataFrame with a new column 'position':
   - 1 = long
   - -1 = short
   - 0 = neutral
3. Do NOT include import statements.
4. Implement fully in code; do not rely on pre-built indicators.
5. Add inline comments.
6. Name the function 'strategy'.
7. Output only the complete Python function.
"""

def _llm_generate_strategy_fn(strategy_type: str, params: dict):
    """Generate a strategy function using LLM based on type and params."""
    prompt_filled = CODEGEN_PROMPT.format(strategy_type=strategy_type, params=params)
    code = _llm.invoke(prompt_filled).content
    code_only = extract_code_from_response(code)

    # Print the generated code
    print("\n=== Generated Strategy Code ===")
    print(code_only)
    print("================================\n")

    # Safety check
    if not is_code_safe(code_only):
        raise ValueError("Unsafe code detected.")

    local_scope = {}
    exec(code_only, {"__builtins__": __builtins__}, local_scope)
    fn = local_scope.get("strategy")
    if fn is None:
        raise ValueError("LLM did not generate a function named 'strategy'")

    # Wrap to ensure 'position' exists
    def wrapped(df):
        out = fn(df)
        if "position" not in out.columns:
            raise ValueError("Strategy did not create 'position' column.")
        out["position"] = out["position"].reindex(out.index, fill_value=0)
        return out

    return wrapped


def codegen_agent(state: dict) -> dict:
    """Replace strategy parts with LLM-generated functions, avoiding duplicates."""
    part_functions = {}
    strategy_parts = state.get("strategy_parts", [])

    for part in strategy_parts:
        key = part.upper().split()[0]  # e.g., "RSI STRATEGY" → "RSI"
        params = state.get("params", {})
        fn = _llm_generate_strategy_fn(part.upper(), params)
        # overwrite older duplicate (keeps only last one)
        part_functions[key] = fn

    # keep only deduplicated functions
    state["part_functions"] = list(part_functions.values())
    return state
