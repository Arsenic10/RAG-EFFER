from langgraph.graph import StateGraph, END
from agents.parsing_agent import parsing_agent
from agents.codegen_agent import codegen_agent
from agents.backtesting_agent import backtesting_agent

def build_app():
    graph = StateGraph(dict)
    graph.add_node("parsing_agent", parsing_agent)
    graph.add_node("codegen_agent", codegen_agent)
    graph.add_node("backtesting_agent", backtesting_agent)

    graph.set_entry_point("parsing_agent")
    graph.add_edge("parsing_agent", "codegen_agent")
    graph.add_edge("codegen_agent", "backtesting_agent")
    graph.add_edge("backtesting_agent", END)

    return graph.compile()
