from pipeline import build_app
# 🔹 import the report generator
from report import generate_report  

def main():
    app = build_app()
    print("LLM Backtesting (type 'exit' to quit)")

    while True:
        query = input("\nEnter your backtest query: ").strip()
        if query.lower() in {"exit", "quit"}:
            break

        try:
            final_state = app.invoke({"query": query})
            results = final_state.get("results", [])

            if not results:
                print("No results.")
                continue

            print("\nResults")
            for r in results:
                print(
                    f"- {r['ticker']}: Strategy={r['strategy_label']}, "
                    f"Strategy Return={r['strategy_return']:.2f}% | "
                    f"Buy&Hold={r['buy_hold_return']:.2f}% | "
                    f"Period={r['period']} "
                    f"({r['start_date']} → {r['end_date']})"
                )

            # 🔹 Call report generator for each ticker’s results
            for r in results:
                generate_report(r, r['ticker'])  

            if "charts" in final_state and final_state["charts"]:
                print("\nCharts generated:")
                for c in final_state["charts"]:
                    print("-", c)

            if "warnings" in final_state and final_state["warnings"]:
                print("\nWarnings:")
                for w in final_state["warnings"]:
                    print("-", w)

        except Exception as e:
            print("Error:", e)

if __name__ == "__main__":
    main()
