from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (
    analyze_market_node,
    broaden_search_node,
    clarify_node,
    fetch_postings_node,
    intake_node,
    plan_search_node,
    route_after_fetch,
    route_after_intake,
    write_brief_node,
)
from src.state import AgentState


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyze_market", analyze_market_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "analyze_market": "analyze_market"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyze_market", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=InMemorySaver())
