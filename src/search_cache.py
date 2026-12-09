import hashlib
import json
import os

from src.clients import search_tool

CACHE_FILE = "evals/cache/search_cache.json"


def _load():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


_cache = _load()


def cached_search(query: str) -> list[dict]:
    key = hashlib.sha1(query.encode("utf-8")).hexdigest()
    if key in _cache:
        return _cache[key]
    response = search_tool.invoke({"query": query})
    results = response.get("results", [])
    evidence = [
        {"url": r.get("url", ""), "content": r.get("content", "")}
        for r in results
        if r.get("content")
    ]
    _cache[key] = evidence
    os.makedirs("evals/cache", exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False, indent=2)
    return evidence
