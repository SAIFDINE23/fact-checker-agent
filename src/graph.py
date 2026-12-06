from langgraph.graph import END, START, StateGraph

from src.nodes.analysis import analysis_node
from src.nodes.critic import critic_node
from src.nodes.human_review import human_review_node
from src.nodes.retrieval import retrieval_node
from src.routing import route_after_critic, route_after_retrieval
from src.state import FactCheckState


def build_graph(checkpointer=None):
    builder = StateGraph(FactCheckState)

    builder.add_node("retrieval", retrieval_node)
    builder.add_node("analysis", analysis_node)
    builder.add_node("critic", critic_node)
    builder.add_node("human_review", human_review_node)

    builder.add_edge(START, "retrieval")
    builder.add_conditional_edges(
        "retrieval",
        route_after_retrieval,
        {"analysis": "analysis", "human_review": "human_review"},
    )
    builder.add_edge("analysis", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {"analysis": "analysis", "human_review": "human_review", END: END},
    )
    builder.add_edge("human_review", END)

    return builder.compile(checkpointer=checkpointer)
