"""LLM-as-judge for factual grounding (RAGAS-style faithfulness): split the answer into claims
and ask whether each claim is supported by the retrieved context. Uses the configured LLM,
so it stays free. Small local judges are noisy; the report says which judge produced the score."""
from __future__ import annotations

import logging

from services.llm import LLM, LLMError, parse_json

log = logging.getLogger(__name__)

JUDGE_PROMPT = """You are a strict fact-checker. Decide whether each factual claim in the ANSWER is supported by the CONTEXT.
A claim is supported only if the CONTEXT states it (or it is a correct calculation from stated numbers).
Ignore citation markers like [S1].

CONTEXT:
{context}

ANSWER:
{answer}

Return JSON only: {{"claims": [{{"claim": "...", "supported": true}}]}}"""


def judge_grounding(llm: LLM, answer: str, context: str) -> tuple[float | None, list[dict]]:
    try:
        raw = llm.complete([{"role": "user", "content": JUDGE_PROMPT.format(context=context[:6000], answer=answer)}],
                           json_mode=True, max_tokens=400)
        claims = parse_json(raw).get("claims", [])
    except (LLMError, ValueError, AttributeError) as e:
        log.warning("Judge failed: %s", e)
        return None, []
    claims = [c for c in claims if isinstance(c, dict) and "supported" in c]
    if not claims:
        return None, []
    score = sum(bool(c["supported"]) for c in claims) / len(claims)
    return score, claims
