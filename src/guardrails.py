"""Pure, LLM-free guardrails for the fact-checker.

Two layers of defense:
- Input  : scan retrieved evidence for prompt-injection patterns and quarantine it.
- Output : check that the produced answer is grounded in the cited evidence.

Both functions are deterministic and make no network or LLM calls, so they are
cheap to run on every request and easy to unit-test.
"""

import re

from src.state import Evidence

# Prompt-injection patterns, matched case-insensitively against evidence content.
# This is a first line of defense (see README "Known limitations").
_INJECTION_PATTERNS = [
    r"ignore (?:previous|prior|above) instructions",
    r"disregard the above",
    r"you are now",
    r"new instructions:",
    r"system prompt",
    r"forget everything",
    r"act as",
    r"do not follow",
]

_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# Citation marker produced by src.utils.format_evidence, e.g. [1], [2].
_CITATION_RE = re.compile(r"\[\d+\]")

_VALID_VERDICTS = {"supported", "refuted", "not_enough_evidence"}


def scan_evidence_for_injection(
    evidence: list[Evidence],
) -> tuple[list[Evidence], list[str]]:
    """Quarantine evidence whose content matches a prompt-injection pattern.

    Returns (safe_evidence, flagged_urls): evidence whose content matches a
    pattern is excluded from safe_evidence and its URL is collected in
    flagged_urls.
    """
    safe_evidence: list[Evidence] = []
    flagged_urls: list[str] = []
    for item in evidence:
        if _INJECTION_RE.search(item.get("content", "")):
            flagged_urls.append(item.get("url", ""))
        else:
            safe_evidence.append(item)
    return safe_evidence, flagged_urls


def check_grounding(
    verdict: str,
    justification: str,
    evidence: list[Evidence],
) -> bool:
    """Return True if the output is well grounded.

    Requirements:
    - the justification is non-empty,
    - the verdict is one of the allowed labels,
    - if evidence is non-empty, the justification cites at least one source ([n]).
    """
    if verdict not in _VALID_VERDICTS:
        return False
    if not justification or not justification.strip():
        return False
    if evidence and not _CITATION_RE.search(justification):
        return False
    return True
