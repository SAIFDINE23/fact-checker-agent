import sys
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph import build_graph

VALID_VERDICTS = {"supported", "refuted", "not_enough_evidence"}


def ask_human(payload: dict) -> dict:
    print("\n--- Human review needed ---")
    print(f"Claim        : {payload['claim']}")
    print(f"AI verdict   : {payload['verdict']} (confidence {payload['confidence']})")
    print(f"Justification: {payload['justification']}")
    for i, item in enumerate(payload["evidence"], start=1):
        print(f"  [{i}] {item['url']}")

    decision = {}
    verdict = input("Your verdict (supported / refuted / not_enough_evidence, Enter to keep): ").strip()
    if verdict in VALID_VERDICTS:
        decision["verdict"] = verdict
    decision["feedback"] = input("Comment (optional): ").strip()
    return decision


def main():
    claim = " ".join(sys.argv[1:]) or input("Claim to verify: ")
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"claim": claim}, config=config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=ask_human(payload)), config=config)

    print("\n--- Result ---")
    print(f"Verdict      : {result['verdict']}")
    print(f"Confidence   : {result.get('confidence', 'n/a')}")
    print(f"Justification: {result.get('justification', '')}")
    for i, item in enumerate(result.get("evidence", []), start=1):
        print(f"  [{i}] {item['url']}")


if __name__ == "__main__":
    main()
