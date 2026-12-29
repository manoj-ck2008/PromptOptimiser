"""Zero-dependency local inference clients (Ollama, llama.cpp, Rules) and session workbench."""
from __future__ import annotations

import difflib
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import (
    ACTIONS,
    check_response,
    encode,
    messages,
    parse,
    projected,
    require,
)
from export_runtime import GBNF_GRAMMAR
from local import rules, warnings
from store import Store

RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "text": {"type": "string", "minLength": 1},
    },
    "required": ["action", "text"],
    "additionalProperties": False,
}

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

DEMO_PRESETS: list[dict[str, Any]] = [
    {
        "id": "scope-restriction",
        "label": "Restrict scope to src/ui",
        "message": "unchanged except under `src/ui`",
        "history": [{"role": "user", "text": "Please standardize naming across the whole tree."}],
        "attachments": [],
        "locks": ["`src/ui`"],
    },
    {
        "id": "optional-diagram",
        "label": "Keep diagram optional",
        "message": "a diagram is fine too",
        "history": [{"role": "user", "text": "Compare the streaming and batch approaches in a table."}],
        "attachments": [],
        "locks": ["table"],
    },
    {
        "id": "local-screenshot",
        "label": "Unavailable local screenshot",
        "message": "copy the red rows from the screenshot into a table",
        "history": [],
        "attachments": [{"name": "chart.png", "state": "local"}],
        "locks": [],
    },
    {
        "id": "option-resolution",
        "label": "Resolve option B, ignore API tweak",
        "message": "yes, B. don't touch the API",
        "history": [
            {"role": "user", "text": "Choose a way to split the report."},
            {"role": "assistant", "text": "A. by customer. B. by region. Also change the API."},
        ],
        "attachments": [],
        "locks": ["API"],
    },
    {
        "id": "telugu-english",
        "label": "Telugu-English latter only",
        "message": "తర్వాతది మాత్రమే, no changes to the existing code",
        "history": [{"role": "user", "text": "First explain the queue, then the stack, both in C."}],
        "attachments": [],
        "locks": ["C"],
    },
]


def validate_loopback_url(url: str) -> str:
    """Require a clean http(s) loopback URL to prevent accidental remote/SSRF calls."""
    require(isinstance(url, str) and bool(url.strip()), "backend URL must be non-empty")
    parsed = urllib.parse.urlparse(url.strip())
    require(parsed.scheme in ("http", "https"), f"unsupported URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    require(host in LOOPBACK_HOSTS, f"only local loopback backend URLs are allowed, got host {host!r}")
    return url.strip().rstrip("/")


def format_qwen3_nonthinking_prompt(x: dict) -> str:
    """Render exact Qwen3 non-thinking ChatML prompt for llama.cpp completion endpoints."""
    msgs = messages(x)
    return (
        "<|im_start|>system\n"
        + msgs[0]["content"]
        + "<|im_end|>\n<|im_start|>user\n"
        + msgs[1]["content"]
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def extract_validated_response(raw: str) -> dict:
    """Parse raw model output into the strict PromptOptimiser JSON contract."""
    require(isinstance(raw, str) and bool(raw.strip()), "empty model response")
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    # Strip any leaked Qwen3 empty/filled think block before JSON.
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    return check_response(parse(cleaned))


def _http_json(
    url: str,
    payload: dict | None = None,
    *,
    timeout: float = 60.0,
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body) if body.strip() else {}


class RulesClient:
    """Offline deterministic rule baseline. Requires zero model downloads."""

    backend_name = "rules"

    def health(self) -> dict:
        return {
            "ok": True,
            "backend": self.backend_name,
            "detail": "Offline deterministic rules ready (no model required)",
        }

    def __call__(self, x: dict) -> dict:
        return check_response(rules(projected(x)))


class OllamaClient:
    """Local Ollama client with Qwen3 non-thinking mode and strict JSON schema enforcement."""

    backend_name = "ollama"

    def __init__(
        self,
        model: str = "prompt-optimiser",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 60.0,
    ) -> None:
        require(isinstance(model, str) and bool(model.strip()), "Ollama model name must be non-empty")
        self.model = model.strip()
        self.base_url = validate_loopback_url(base_url)
        self.timeout = float(timeout)

    def health(self) -> dict:
        try:
            data = _http_json(f"{self.base_url}/api/tags", timeout=min(5.0, self.timeout))
            names = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
            matched = any(
                n == self.model or n.split(":", 1)[0] == self.model.split(":", 1)[0]
                for n in names
            )
            if matched:
                return {
                    "ok": True,
                    "backend": self.backend_name,
                    "model": self.model,
                    "models": names,
                    "detail": f"Connected to Ollama with model {self.model}",
                }
            return {
                "ok": False,
                "backend": self.backend_name,
                "model": self.model,
                "models": names,
                "detail": (
                    f"Ollama is running, but model '{self.model}' is not imported yet. "
                    "Run scripts/setup_ollama.ps1 (or ollama create prompt-optimiser -f Modelfile)."
                ),
            }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return {
                "ok": False,
                "backend": self.backend_name,
                "model": self.model,
                "detail": f"Cannot reach Ollama at {self.base_url} ({exc}). Start Ollama or switch to Offline rules.",
            }

    def __call__(self, x: dict) -> dict:
        payload = {
            "model": self.model,
            "messages": messages(projected(x)),
            "stream": False,
            "think": False,
            "format": RESPONSE_JSON_SCHEMA,
            "options": {
                "temperature": 0,
                "top_k": 1,
                "num_ctx": 2048,
                "num_predict": 256,
                "stop": ["<|im_end|>"],
            },
        }
        data = _http_json(f"{self.base_url}/api/chat", payload, timeout=self.timeout)
        msg = data.get("message") if isinstance(data, dict) else None
        raw = msg.get("content", "") if isinstance(msg, dict) else ""
        return extract_validated_response(raw)


class LlamaServerClient:
    """Local llama.cpp llama-server client with native GBNF grammar enforcement."""

    backend_name = "llama_server"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        timeout: float = 60.0,
        grammar: str = GBNF_GRAMMAR,
    ) -> None:
        self.base_url = validate_loopback_url(base_url)
        self.timeout = float(timeout)
        self.grammar = grammar

    def health(self) -> dict:
        try:
            data = _http_json(f"{self.base_url}/health", timeout=min(5.0, self.timeout))
            status = data.get("status", "ok") if isinstance(data, dict) else "ok"
            ok = status == "ok"
            return {
                "ok": ok,
                "backend": self.backend_name,
                "detail": f"llama-server at {self.base_url}: {status}",
            }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return {
                "ok": False,
                "backend": self.backend_name,
                "detail": f"Cannot reach llama-server at {self.base_url} ({exc}).",
            }

    def __call__(self, x: dict) -> dict:
        payload = {
            "prompt": format_qwen3_nonthinking_prompt(projected(x)),
            "grammar": self.grammar,
            "temperature": 0.0,
            "top_k": 1,
            "n_predict": 256,
            "stop": ["<|im_end|>"],
            "cache_prompt": True,
        }
        data = _http_json(f"{self.base_url}/completion", payload, timeout=self.timeout)
        raw = data.get("content", "") if isinstance(data, dict) else ""
        return extract_validated_response(raw)


def create_client(
    backend: str = "rules",
    *,
    model: str = "prompt-optimiser",
    base_url: str | None = None,
    timeout: float = 60.0,
):
    """Instantiate one of the supported local inference backends."""
    kind = (backend or "rules").strip().lower()
    if kind == "rules":
        return RulesClient()
    if kind == "ollama":
        return OllamaClient(model=model or "prompt-optimiser", base_url=base_url or "http://127.0.0.1:11434", timeout=timeout)
    if kind in ("llama_server", "llama-server", "llamacpp"):
        return LlamaServerClient(base_url=base_url or "http://127.0.0.1:8080", timeout=timeout)
    raise ValueError(f"unsupported backend {backend!r}; expected rules, ollama, or llama_server")


def build_word_diff(before: str, after: str) -> list[dict[str, str]]:
    """Compute a clean word-level diff between raw prompt and compiled prompt."""
    a_tokens = before.split()
    b_tokens = after.split()
    matcher = difflib.SequenceMatcher(a=a_tokens, b=b_tokens)
    chunks: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            chunks.append({"op": "equal", "text": " ".join(a_tokens[i1:i2])})
        elif tag == "delete":
            chunks.append({"op": "delete", "text": " ".join(a_tokens[i1:i2])})
        elif tag == "insert":
            chunks.append({"op": "insert", "text": " ".join(b_tokens[j1:j2])})
        elif tag == "replace":
            chunks.append({"op": "delete", "text": " ".join(a_tokens[i1:i2])})
            chunks.append({"op": "insert", "text": " ".join(b_tokens[j1:j2])})
    return [c for c in chunks if c["text"]]


class PromptWorkbench:
    """Stateful controller coordinating Store, scrubbing, backend execution, and receipts."""

    def __init__(self, db_path: str | Path = ":memory:", project: str = "workbench", branch: str = "main") -> None:
        self.store = Store(db_path, project=project, branch=branch)

    def close(self) -> None:
        self.store.close()

    def list_notes(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.store.active()]

    def add_note(self, topic: str, body: str, expires: str | None = None) -> dict[str, Any]:
        note_id = self.store.add(topic.strip(), body.strip(), approved=True, expires=expires or None)
        return {"id": note_id, "notes": self.list_notes()}

    def revoke_note(self, note_id: int) -> dict[str, Any]:
        self.store.revoke(int(note_id))
        return {"revoked": int(note_id), "notes": self.list_notes()}

    def reset_session(self, session: str = "web") -> dict[str, Any]:
        self.store.forget(session)
        return {"session": session, "reset": True}

    def optimize(
        self,
        *,
        message: str,
        history: list[dict[str, str]] | None = None,
        attachments: list[dict[str, str]] | None = None,
        topics: list[str] | None = None,
        excluded_topics: list[str] | None = None,
        locks: list[str] | None = None,
        search_notes: bool = True,
        backend: str = "rules",
        model: str = "prompt-optimiser",
        base_url: str | None = None,
        session: str = "web",
        budget: int = 4096,
    ) -> dict[str, Any]:
        clean_history = [
            {"role": str(item["role"]), "text": str(item["text"]).strip()}
            for item in (history or [])
            if isinstance(item, dict) and str(item.get("text", "")).strip()
        ]
        clean_attachments = [
            {"name": str(item["name"]).strip(), "state": str(item["state"]).strip()}
            for item in (attachments or [])
            if isinstance(item, dict) and str(item.get("name", "")).strip()
        ]
        clean_locks = [str(lk).strip() for lk in (locks or []) if str(lk).strip()]
        clean_topics = [str(tp).strip() for tp in (topics or []) if str(tp).strip()]
        clean_excluded = [str(tp).strip() for tp in (excluded_topics or []) if str(tp).strip()]

        packet_x, report = self.store.compile(
            message,
            clean_history,
            clean_attachments,
            topics=clean_topics,
            exclude=clean_excluded,
            budget=budget,
            search=search_notes,
        )
        scrubbed_secret = "[REDACTED]" in encode(packet_x)
        if scrubbed_secret:
            return {
                "blocked": True,
                "reason": "Sensitive credential or PII detected and redacted before model inference. Replace it with a neutral placeholder and run again.",
                "scrubbed_secret": True,
                "packet": packet_x,
                "report": report,
            }

        client = create_client(backend, model=model, base_url=base_url)
        t0 = time.perf_counter()
        result = check_response(client(projected(packet_x)))
        latency_ms = round(1000.0 * (time.perf_counter() - t0), 2)

        issues = warnings(packet_x, result, clean_locks)
        source_ids = [item["id"] for item in report["used"]]
        head = self.store.head(session)
        version = head["id"] if head else 0
        digest = None

        if result["action"] == "draft":
            version = self.store.transition(session, version, "draft", result, source_ids)
            head = self.store.head(session)
            digest = head["digest"] if head else None
        elif result["action"] == "ask":
            version = self.store.transition(
                session,
                version,
                "ask",
                {"text": result["text"], "visible": clean_history},
                source_ids,
            )
            head = self.store.head(session)
            digest = head["digest"] if head else None
        elif result["action"] == "mode_exit":
            version = self.store.transition(session, version, "mode_exit")
            head = self.store.head(session)
            digest = head["digest"] if head else None

        prior_baseline = next(
            (e["text"] for e in reversed(clean_history) if e["role"] == "draft"),
            packet_x["message"],
        )
        diff_chunks = build_word_diff(prior_baseline, result["text"]) if result["action"] == "draft" else []

        return {
            "blocked": False,
            "scrubbed_secret": False,
            "backend": client.backend_name,
            "action": result["action"],
            "text": result["text"],
            "latency_ms": latency_ms,
            "warnings": issues,
            "diff": diff_chunks,
            "version": version,
            "digest": digest,
            "used_notes": report["used"],
            "omitted_notes": report["omitted"],
            "packet": packet_x,
        }

    def accept(self, *, session: str = "web", version: int, digest: str) -> dict[str, Any]:
        new_version = self.store.transition(session, int(version), "accept", digest=digest)
        accepted_text = self.store.accepted(session)
        head = self.store.head(session)
        return {
            "accepted": True,
            "version": new_version,
            "digest": head["digest"] if head else digest,
            "text": accepted_text,
        }
