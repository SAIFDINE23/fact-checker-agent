from src.state import Evidence


def format_evidence(evidence: list[Evidence]) -> str:
    if not evidence:
        return "No evidence found."
    return "\n\n".join(
        f"[{i}] ({item['url']})\n{item['content']}"
        for i, item in enumerate(evidence, start=1)
    )
