from src.search_cache import cached_search
from src.state import FactCheckState


def retrieval_node(state: FactCheckState) -> dict:
    return {"evidence": cached_search(state["claim"])}
