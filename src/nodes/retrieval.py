from src.clients import search_tool
from src.state import FactCheckState


def retrieval_node(state: FactCheckState) -> dict:
    response = search_tool.invoke({"query": state["claim"]})
    results = response.get("results", [])
    evidence = [
        {"url": r.get("url", ""), "content": r.get("content", "")}
        for r in results
        if r.get("content")
    ]
    return {"evidence": evidence}
