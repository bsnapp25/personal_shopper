##Reads Model's reply safely

"""Stage: Model inference as a bounded agent loop.

    loop (max AGENT_MAX_STEPS):
        model -> one JSON action
        if action == finish: stop
        else: ToolBox runs the tool (approved-site policy enforced in code)
              and the result goes back to the model as TOOL_RESULT

The loop always ends in an AgentResult (Boundary 4). Timeouts, bad JSON and
running out of steps become status="failed" with an error message instead of
exceptions, so postprocessing can fall back cleanly.
"""
from __future__ import annotations
import json
import re
from . import config, prompts
from .contracts import AgentResult, MatchClaim
from .llm import LLMError, LLMTimeout, call_with_timeout
from .tools import ToolBox

##Removes model's thinking blocks
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
##Removes model's tool call blocks
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

##
class ActionParseError(ValueError):
    pass

##reads the models replies
def extract_json(text: str) -> dict:
    """Model text -> the first JSON object in it. Tolerates <think> blocks, ``` fences and
    Qwen <tool_call> tags. Used by both agents (Deal Finder and Verifier)."""
    if not isinstance(text, str) or not text.strip():
        raise ActionParseError("empty reply")
    t = THINK_RE.sub("", text)
    if "</think>" in t:                     #unterminated opening tag
        t = t.split("</think>", 1)[1]
    m = TOOL_CALL_RE.search(t)
    if m:
        t = m.group(1)
    t = t.replace("```json", "").replace("```", "")
    start = t.find("{")
    if start < 0:
        raise ActionParseError("no JSON object found")
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError as e:
        raise ActionParseError(f"invalid JSON ({e.msg})") from e
    if not isinstance(obj, dict):
        raise ActionParseError("JSON must be an object")
    return obj


def parse_action(text: str) -> tuple[str, dict]:
    """Model text -> (action, args)."""
    obj = extract_json(text)
    action = obj.get("action") or obj.get("name") or obj.get("tool")
    args = obj.get("args", obj.get("arguments", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            raise ActionParseError("args is a string that is not JSON")
    if not isinstance(action, str) or not action:
        raise ActionParseError('missing "action"')
    if not isinstance(args, dict):
        raise ActionParseError('"args" must be an object')
    return action, args

##reads the final answer
def parse_claims(args: dict, allowed_types: tuple, notes: list, resolve=None) -> list[MatchClaim]:
    raw = args.get("matches", [])
    if not isinstance(raw, list):
        notes.append("finish.matches was not a list; treated as empty")
        return []
    claims = []
    for i, m in enumerate(raw):
        ref = m.get("id") if isinstance(m, dict) and m.get("id") is not None else (m.get("url") if isinstance(m, dict) else None)
        if not isinstance(ref, str) or not ref.strip():
            notes.append(f"match {i} dropped: missing id")
            continue
        url = (resolve(ref) if resolve else None) or ref.strip()
        if url == ref.strip() and not url.startswith("https://"):
            url = f"unknown-id:{url}"        # an id no tool returned: postprocess drops it as invented
        mt = str(m.get("match_type", "")).strip().lower().replace("-", "_").replace(" ", "_")
        if mt not in allowed_types:
            notes.append(f"match {i} dropped: match_type {m.get('match_type')!r} not in {allowed_types}")
            continue
        price = m.get("price")
        claims.append(MatchClaim(url=url, match_type=mt, reason=str(m.get("reason", ""))[:200],
                                 claimed_price=price if isinstance(price, (int, float)) else None))
    return claims

##defines the agent
class Agent:
    def __init__(self, backend, toolbox: ToolBox, max_steps: int = config.AGENT_MAX_STEPS,
                 timeout_s: float = config.MODEL_TIMEOUT_S):
        self.backend = backend
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.model_calls: list[dict] = []
        self.parse_errors = 0
        self.bad_replies: list[str] = []      # the model's unreadable replies, kept for the run log
        self.transcript: list[dict] = []

    def stats(self) -> dict:
        lat = [c["latency_ms"] for c in self.model_calls]
        return {
            "model_calls": len(self.model_calls),
            "model_latency_ms_total": round(sum(lat), 1),
            "prompt_tokens_total": sum(c.get("prompt_tokens") or 0 for c in self.model_calls),
            "completion_tokens_total": sum(c.get("completion_tokens") or 0 for c in self.model_calls),
            "parse_errors": self.parse_errors,
            "bad_replies": self.bad_replies,
            "tool_calls": self.toolbox.calls,
        }

    def run(self, task: str, payload: dict) -> AgentResult:
        allowed = ("exact", "similar") if task == "deal" else ("better",)
        messages = [
            {"role": "system", "content": prompts.system_prompt(task, self.toolbox.approved,
                                                                self.toolbox.available())},
            {"role": "user", "content": prompts.task_message(payload)},
        ]
        self.transcript = messages
        notes: list = []
        consecutive_bad = 0

        def failed(msg, step):
            return AgentResult(status="failed", claims=[], seen=dict(self.toolbox.seen), steps=step,
                               error=msg, clarification=self.toolbox.clarification, notes=notes)

        for step in range(1, self.max_steps + 1):
            try:
                resp = call_with_timeout(lambda: self.backend.generate(messages), self.timeout_s)
            except LLMTimeout as e:
                return failed(f"timeout: {e}", step)
            except LLMError as e:
                return failed(f"model error: {e}", step)
            self.model_calls.append({"step": step, "latency_ms": resp.latency_ms,
                                     "prompt_tokens": resp.prompt_tokens,
                                     "completion_tokens": resp.completion_tokens})
            messages.append({"role": "assistant", "content": resp.text})
            try:
                action, args = parse_action(resp.text)
            except ActionParseError as e:
                self.parse_errors += 1
                text = resp.text or ""
                self.bad_replies.append(text[:300] + (f" ...[{len(text)} chars]" if len(text) > 300 else ""))
                consecutive_bad += 1
                if consecutive_bad > config.AGENT_MAX_PARSE_RETRIES:
                    return failed(f"model output was not valid JSON {consecutive_bad} times in a row ({e})", step)
                messages.append({"role": "user", "content": prompts.format_error_message(str(e))})
                continue
            consecutive_bad = 0
            if action == "finish":
                claims = parse_claims(args, allowed, notes, resolve=self.toolbox.resolve)
                return AgentResult(status="finished", claims=claims, seen=dict(self.toolbox.seen),
                                   steps=step, clarification=self.toolbox.clarification, notes=notes)
            result = self.toolbox.run(action, args)
            messages.append({"role": "user",
                             "content": prompts.tool_result_message(result, config.TOOL_RESULT_MAX_CHARS)})
        return failed(f"no finish after {self.max_steps} steps", self.max_steps)
