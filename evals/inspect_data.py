import json

with open("evals/dev.json", encoding="utf-8") as f:
    data = json.load(f)

print("Type:", type(data).__name__)
print("Nombre d examples:", len(data))
print("\nCles du premier example:")
print(list(data[0].keys()))

print("\nExemple de claim:")
print(data[0].get("claim"))

labels = {}
for item in data:
    lab = item.get("label")
    labels[lab] = labels.get(lab, 0) + 1
print("\nRepartition des labels:")
for lab, n in labels.items():
    print(f"  {lab}: {n}")
