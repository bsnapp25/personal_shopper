##

"""Stage: Model inference backends.

* MLXBackend  - the real model: Qwen3.5-9B, 8-bit, via Apple's MLX (mlx-lm, with
                an mlx-vlm fallback because some Qwen3.5 conversions are published
                for mlx-vlm). Runs locally on Apple Silicon.
* MockBackend - a rule-based stand-in that speaks the same JSON protocol, so the
                whole pipeline can be run and tested on any machine. It is a test
                double, not a model; every log line records which backend ran.
* FaultyBackend - wraps a backend to inject failures for the failure test.
"""
from __future__ import annotations
import json
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional
from . import config, heuristics
from .retrieval import tokens

##Failed to load model
class LLMError(RuntimeError):
    pass

##Model timed out
class LLMTimeout(LLMError):
    pass

##What the model returns
@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

##stopwatch for the model
def call_with_timeout(fn: Callable[[], LLMResponse], timeout_s: float) -> LLMResponse:
    """Run fn in a daemon thread; raise LLMTimeout if it does not finish in time.

    Note: Python cannot kill the thread, so a timed-out MLX generation keeps
    running in the background until it ends. max_tokens bounds how long that is.
    """
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:  #noqa: BLE001 - re-raised in caller thread
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise LLMTimeout(f"model call exceeded {timeout_s:.0f}s")
    if "error" in box:
        raise box["error"]
    return box["value"]

##Real model: MLX on Apple Silicon
class MLXBackend:
    name = "mlx"

    def __init__(self, model_id: str = config.MODEL,
                 max_tokens: int = config.MODEL_MAX_TOKENS):
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.loaded = False
        self.kind = None
        self.load_info: dict = {}

    def load(self) -> dict:
        if self.loaded:
            return self.load_info
        t0 = time.perf_counter()
        errors = []
        try:
            from mlx_lm import load  #type: ignore
            self.model, self.tokenizer = load(self.model_id)
            self.kind = "mlx_lm"
        except ImportError as e:
            errors.append(f"mlx_lm: {e}")
        except Exception as e:  #noqa: BLE001 - try the vlm loader next
            errors.append(f"mlx_lm: {type(e).__name__}: {e}")
        if self.kind is None:
            try:
                from mlx_vlm import load as vlm_load  #type: ignore
                self.model, self.processor = vlm_load(self.model_id)
                self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
                self.kind = "mlx_vlm"
            except ImportError as e:
                errors.append(f"mlx_vlm: {e}")
            except Exception as e:  #noqa: BLE001
                errors.append(f"mlx_vlm: {type(e).__name__}: {e}")
        if self.kind is None:
            raise LLMError("could not load model " + self.model_id + " -> " + " | ".join(errors)
                           + "  (install with: pip install mlx-lm ; or run with --backend mock)")
                           ##MAY NEED TO CHANGE
        self.loaded = True
        self.load_info = {"model": self.model_id, "loader": self.kind,
                          "load_s": round(time.perf_counter() - t0, 2), "peak_mem_gb": peak_memory_gb()}
        return self.load_info

    def _prompt(self, messages: list[dict]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:  # template without the thinking switch
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def _count(self, text: str) -> Optional[int]:
        try:
            return len(self.tokenizer.encode(text))
        except Exception:  # noqa: BLE001
            return None

    def generate(self, messages: list[dict]) -> LLMResponse:
        self.load()
        prompt = self._prompt(messages)
        t0 = time.perf_counter()
        if self.kind == "mlx_lm":
            from mlx_lm import generate  #type: ignore
            try:
                from mlx_lm.sample_utils import make_sampler  #type: ignore
                text = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=self.max_tokens,
                                sampler=make_sampler(temp=config.MODEL_TEMPERATURE), verbose=False)
            except ImportError:
                text = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=self.max_tokens,
                                verbose=False)
        else:
            from mlx_vlm import generate as vlm_generate  #type: ignore
            out = vlm_generate(self.model, self.processor, prompt, max_tokens=self.max_tokens,
                               temperature=config.MODEL_TEMPERATURE, verbose=False)
            text = out.text if hasattr(out, "text") else str(out)
        return LLMResponse(text=text, latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                           prompt_tokens=self._count(prompt), completion_tokens=self._count(text))

##asked for memory usage
def peak_memory_gb() -> Optional[float]:
    try:
        import mlx.core as mx  #type: ignore
        fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        return round(fn() / 1e9, 2)
    except Exception:  #noqa: BLE001
        return None

##Tests the backend and not loading the model
class MockBackend:
    """Rule-based stand-in for the LLM. Same input (chat messages) and output (one JSON action)."""

    name = "mock"
    model_id = "rule-based-mock"

    def load(self) -> dict:
        return {"model": self.model_id, "loader": "none", "load_s": 0.0, "peak_mem_gb": None}

    def generate(self, messages: list[dict]) -> LLMResponse:
        t0 = time.perf_counter()
        if is_analyst_call(messages):
            action = self._analyze(messages)
        elif is_verifier_call(messages):
            action = self._verify(messages)
        else:
            action = self._decide(messages)
        text = json.dumps(action)
        prompt_chars = sum(len(m["content"]) for m in messages)
        return LLMResponse(text=text, latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                           prompt_tokens=prompt_chars // 4, completion_tokens=len(text) // 4)

    @staticmethod
    def _analyze(messages) -> dict:
        """Mock Item Analyst: the same title rules the fallback uses."""
        from .analyst import rule_fields
        payload = json.loads(messages[1]["content"].split("ANALYZE_JSON:", 1)[1])
        f = rule_fields(payload.get("title", ""), payload.get("brand"))
        q = f["quantity"]
        return {**f, "quantity": int(q) if q and float(q).is_integer() else q}

    @staticmethod
    def _verify(messages) -> dict:
        """Mock Verifier: the same title rules the fallback uses, plus the exact-match evidence check."""
        payload = json.loads(messages[1]["content"].split("VERIFY_JSON:", 1)[1])
        item = payload["amazon_item"]
        out = []
        for c in payload["candidates"]:
            shared = set(tokens(item["title"])) & set(tokens(c["title"]))
            if heuristics.classify(item["title"], c["title"], 0.0) == "exact" and \
                    heuristics.exact_problem(item["title"], item.get("brand"), c["title"]) is None:
                verdict, reason = "exact", "same brand, model and size"
            elif shared:
                verdict, reason = "similar", "different product, same kind"
            else:
                verdict, reason = "unrelated", "different kind of product"
            out.append({"id": c["id"], "verdict": verdict, "confidence": "HIGH", "reason": reason})
        return {"verdicts": out}

    @staticmethod
    def _history(messages):
        payload = json.loads(messages[1]["content"].split("TASK_JSON:", 1)[1])
        searched, results, answer, asked = set(), [], None, False
        for m in messages[2:]:
            c = m["content"]
            if m["role"] == "assistant":
                try:
                    a = json.loads(c)
                except json.JSONDecodeError:
                    continue
                if a.get("action") == "search_retailer":
                    searched.add(a["args"]["domain"])
                if a.get("action") == "ask_user":
                    asked = True
            elif c.startswith("TOOL_RESULT "):
                try:
                    r = json.loads(c[len("TOOL_RESULT "):])
                except json.JSONDecodeError:
                    continue
                results.extend(r.get("results", []))
                if "answer" in r:
                    answer = r["answer"]
        return payload, searched, results, answer, asked

    def _decide(self, messages) -> dict:
        payload, searched, results, answer, asked = self._history(messages)
        product = payload["product"]
        for d in payload["approved_domains"]:
            if d not in searched and (payload["task"] == "deal" or payload.get("criterion") or asked):
                suggested = payload.get("suggested_queries") or []
                q = ((suggested[0] if suggested else heuristics.short_query(product["title"]))
                     if payload["task"] == "deal" else heuristics.category_query(product["title"], product.get("brand")))
                return {"action": "search_retailer", "args": {"domain": d, "query": q}}
        if payload["task"] == "deal":
            matches = []
            for r in results:
                kind = heuristics.classify(product["title"], r["title"], r.get("similarity", 0))
                if kind:
                    matches.append({"id": r["id"], "match_type": kind,
                                    "reason": "same brand/model/size" if kind == "exact" else "similar product"})
            return {"action": "finish", "args": {"matches": matches}}
        criterion = payload.get("criterion") or answer
        if not criterion and not asked:
            return {"action": "ask_user", "args": {
                "question": "What does 'better' mean for this item?",
                "options": ["cheaper", "higher rated", "larger size"]}}
        picks = heuristics.choose_better(criterion or "cheaper", product, results)
        return {"action": "finish", "args": {"matches": [
            {"id": p["id"], "match_type": "better", "reason": p["reason"]} for p in picks]}}

##Fault injection for the failure test
class FaultyBackend:
    """Wraps a backend and breaks it on purpose. Faults: malformed_json, hallucinated_url, timeout."""

    def __init__(self, inner, fault: str, timeout_s: float = config.MODEL_TIMEOUT_S):
        self.inner = inner
        self.fault = fault
        self.timeout_s = timeout_s
        self.name = f"{inner.name}+fault:{fault}"
        self.model_id = getattr(inner, "model_id", "?")

    @property
    def loaded(self):
        return getattr(self.inner, "loaded", True)

    def load(self) -> dict:
        return self.inner.load()

    def generate(self, messages: list[dict]) -> LLMResponse:
        ##finder faults break only the Deal Finder; analyst_* only the Item Analyst; verifier_down only the Verifier
        if is_analyst_call(messages):
            if self.fault == "analyst_down":
                return LLMResponse(text="This looks like a nice product!", latency_ms=1.0)
            if self.fault == "analyst_invents":
                ##a confident, well-formed, wrong answer: a brand and a count that are not in the title
                return LLMResponse(text=json.dumps({"brand": "Energizer", "item": "batteries",
                                                    "type": "AAA", "quantity": 48}), latency_ms=1.0)
            return self.inner.generate(messages)
        if is_verifier_call(messages):
            if self.fault == "verifier_down":
                return LLMResponse(text="I looked at the candidates and they all seem fine to me.", latency_ms=1.0)
            return self.inner.generate(messages)
        if self.fault == "malformed_json":
            return LLMResponse(text="Sure! I found some great deals at Target for you.", latency_ms=1.0)
        if self.fault == "hallucinated_url":
            fake = {"action": "finish", "args": {"matches": [{
                "url": "https://www.target.com/p/clearance-deal/-/A-00000000",
                "match_type": "exact", "reason": "Clearance price", "price": 9.99}]}}
            return LLMResponse(text=json.dumps(fake), latency_ms=1.0)
        if self.fault == "timeout":
            time.sleep(self.timeout_s + 1.5)
        return self.inner.generate(messages)

def is_analyst_call(messages: list[dict]) -> bool:
    return len(messages) > 1 and str(messages[1].get("content", "")).startswith("ANALYZE_JSON:")


def is_verifier_call(messages: list[dict]) -> bool:
    return len(messages) > 1 and str(messages[1].get("content", "")).startswith("VERIFY_JSON:")


##Makes the backend based on what mode we're in
def make_backend(name: str, model_id: str = config.MODEL, fault: Optional[str] = None,
                 timeout_s: float = config.MODEL_TIMEOUT_S):
    if name == "mock":
        backend = MockBackend()
    elif name == "mlx":
        backend = MLXBackend(model_id)
    else:
        raise ValueError(f"unknown backend {name!r} (use mlx or mock)")
    if fault in ("malformed_json", "hallucinated_url", "timeout", "verifier_down", "analyst_down", "analyst_invents"):
        backend = FaultyBackend(backend, fault, timeout_s)
    return backend
