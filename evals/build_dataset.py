import csv
import json
import random

random.seed(42)

LABEL_MAP = {
    "Supported": "supported",
    "Refuted": "refuted",
    "Not Enough Evidence": "not_enough_evidence",
}
PER_CLASS = 35

with open("evals/dev.json", encoding="utf-8") as f:
    data = json.load(f)

by_label = {"supported": [], "refuted": [], "not_enough_evidence": []}
for item in data:
    mapped = LABEL_MAP.get(item.get("label"))
    if mapped:
        by_label[mapped].append(item["claim"])

rows = []
for label, claims in by_label.items():
    random.shuffle(claims)
    for claim in claims[:PER_CLASS]:
        rows.append({"claim": claim, "gold_label": label})

random.shuffle(rows)

with open("evals/dataset.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["claim", "gold_label"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} claims to evals/dataset.csv")
for label in by_label:
    print(f"  {label}: {min(len(by_label[label]), PER_CLASS)}")
