from typing import TypedDict
from langgraph.graph import StateGraph, END
from src.nodes.retrieval_node import retrieval_node
from src.nodes.refusal_node import refusal_node
from src.nodes.llm_node import llm_node

# ✅ Define schema using TypedDict
class HRState(TypedDict):
    question: str
    context: str
    answer: str
    refuse: bool

def build_hr_graph(debug: bool = False):
    graph = StateGraph(state_schema=HRState)

    graph.add_node("retrieval", retrieval_node)
    graph.add_node("refusal", refusal_node)
    graph.add_node("llm", llm_node)

    graph.add_edge("retrieval", "refusal")
    graph.add_edge("refusal", "llm")
    graph.add_edge("llm", END)
    graph.set_entry_point("retrieval")

    runnable = graph.compile()
    if debug:
        print("✅ LangGraph built successfully (retrieval → refusal → llm)")
    return runnable
