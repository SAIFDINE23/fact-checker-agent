import argparse
import csv
import os
import sys
import time
import uuid
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph import build_graph

LABELS = ["supported", "refuted", "not_enough_evidence"]


def run_one(graph, claim):
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    escalated = False
    state = graph.invoke({"claim": claim}, config=config)
    while "__interrupt__" in state:
        escalated = True
        payload = state["__interrupt__"][0].value
        state = graph.invoke(
            Command(resume={"verdict": payload["verdict"], "feedback": "auto-eval"}),
            config=config,
        )
    return state.get("verdict", "not_enough_evidence"), state.get("iteration_count", 0), escalated


def evaluate(limit, delay):
    graph = build_graph(checkpointer=MemorySaver())
    with open("evals/dataset.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]

    results = []
    for i, row in enumerate(rows, start=1):
        claim, gold = row["claim"], row["gold_label"]
        pred, iters, escalated = "error", 0, False
        for attempt in range(3):
            try:
                pred, iters, escalated = run_one(graph, claim)
                break
            except Exception as e:
                if attempt < 2:
                    print(f"   retry in 20s ({e})")
                    time.sleep(20)
                else:
                    print(f"   ERROR: {e}")
        ok = pred == gold
        results.append({"claim": claim, "gold": gold, "pred": pred,
                        "correct": ok, "escalated": escalated, "iterations": iters})
        print(f"[{i}/{len(rows)}] {'OK ' if ok else 'ERR'} gold={gold:<20} pred={pred}")
        time.sleep(delay)
    return results


def report(results):
    n = len(results)
    correct = sum(r["correct"] for r in results)
    escalated = sum(r["escalated"] for r in results)
    valid = [r for r in results if r["pred"] != "error"]
    avg_iter = sum(r["iterations"] for r in valid) / len(valid) if valid else 0

    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for r in results:
        if r["pred"] == "error":
            fn[r["gold"]] += 1
            continue
        if r["pred"] == r["gold"]:
            tp[r["gold"]] += 1
        else:
            fp[r["pred"]] += 1
            fn[r["gold"]] += 1

    print("\n" + "=" * 60)
    print(f"Accuracy        : {correct}/{n} ({correct / n:.1%})")
    print(f"Escalation rate : {escalated}/{n} ({escalated / n:.1%})")
    print(f"Avg iterations  : {avg_iter:.2f}")
    print("-" * 60)
    f1s = []
    for lab in LABELS:
        p = tp[lab] / (tp[lab] + fp[lab]) if (tp[lab] + fp[lab]) else 0
        rec = tp[lab] / (tp[lab] + fn[lab]) if (tp[lab] + fn[lab]) else 0
        f1 = 2 * p * rec / (p + rec) if (p + rec) else 0
        f1s.append(f1)
        print(f"{lab:<22} P={p:.2f} R={rec:.2f} F1={f1:.2f}")
    print(f"{'macro-F1':<22} {sum(f1s) / len(f1s):.2f}")
    print("=" * 60)


def save(results):
    with open("evals/results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["claim", "gold", "pred", "correct", "escalated", "iterations"])
        w.writeheader()
        w.writerows(results)
    print("Saved evals/results.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--delay", type=float, default=5.0)
    args = ap.parse_args()
    res = evaluate(args.limit, args.delay)
    report(res)
    save(res)
