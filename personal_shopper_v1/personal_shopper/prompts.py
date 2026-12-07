##Text the AI Model is shown
"""Prompt text for the agent. Kept separate so it can be versioned and logged."""
from __future__ import annotations
import json
from .tools import TOOL_SPECS

##prompt version
PROMPT_VERSION = "v1"

##rules each task shares
_COMMON = """You are Digital Shopper, a price-comparison assistant for a household shopping list.
You have NO ability to buy anything. You may only look at these approved sites: {domains}.

Rules:
- Reply with exactly ONE JSON object and nothing else. No markdown, no explanation outside JSON.
- Never invent products, prices or URLs. Only use URLs that appeared in a TOOL_RESULT.
- Prices you see in TOOL_RESULT are the only real prices.

Tools you can call (format: {{"action": "<tool>", "args": {{...}}}}):
{tools}
When you are done, reply:
{{"action": "finish", "args": {{"matches": [{{"url": "...", "match_type": "{types}", "reason": "short reason"}}]}}}}
"""

##What the model's task is
_DEAL = """
Your task: find the SAME product as the Amazon item on each approved site, and note close alternatives.
1. Call search_retailer once per approved site with a short query (brand + model + size).
2. Optionally call get_listing on a promising result to check details.
3. Finish. Label each relevant result:
   "exact"     = same brand, same model, same size/capacity (colour may differ)
   "near_peer" = a different product that does the same job with similar features
   Leave out unrelated results. If nothing matches, finish with an empty matches list.
"""

##What the model's task is
_BETTER = """
Your task: suggest up to 3 products that are BETTER than the Amazon item, not the same item.
1. If TASK_JSON.criterion is empty, first call ask_user to ask what "better" means,
   with 3 short options (for example: cheaper, higher rated, larger size).
2. Search each approved site for alternatives (use a generic query: product type and key features, no brand).
3. Finish with up to 3 matches labelled "better". Each reason must cite a fact from TOOL_RESULT
   (price, rating or size) that shows it beats the Amazon item on the criterion.
"""

##builds the whole message
def system_prompt(task: str, approved: list[str], tool_names: list[str]) -> str:
    tools = "\n".join(
        f'- {n}: args {json.dumps(TOOL_SPECS[n]["args"])} -> {TOOL_SPECS[n]["returns"]}'
        for n in tool_names)
    types = "exact|near_peer" if task == "deal" else "better"
    body = _DEAL if task == "deal" else _BETTER
    return _COMMON.format(domains=", ".join(approved), tools=tools, types=types) + body

##keep characters readable rather than changing into numbers
def task_message(payload: dict) -> str:
    return "TASK_JSON: " + json.dumps(payload, ensure_ascii=False)

##model's reply is not a valid JSON
def format_error_message(problem: str) -> str:
    return (f"FORMAT_ERROR: {problem}. Reply with ONE JSON object only, e.g. "
            '{"action": "search_retailer", "args": {"domain": "target.com", "query": "..."}}')

##truncates the output message if it's too large
def tool_result_message(result: dict, max_chars: int) -> str:
    text = json.dumps(result, ensure_ascii=False)
    if len(text) > max_chars:
        text = text[:max_chars] + ' ...[truncated]'
    return "TOOL_RESULT " + text
