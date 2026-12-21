from src.guardrails import scan_evidence_for_injection
from src.search_cache import cached_search
from src.state import FactCheckState


def retrieval_node(state: FactCheckState) -> dict:
    evidence = cached_search(state["claim"])
    safe_evidence, flagged_urls = scan_evidence_for_injection(evidence)
    return {"evidence": safe_evidence, "flagged_sources": flagged_urls}
