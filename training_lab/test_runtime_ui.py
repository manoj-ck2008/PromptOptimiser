"""Unit and live HTTP integration tests for runtime_client.py and web_ui.py."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.error
import urllib.request

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import packet
from runtime_client import (
    LlamaServerClient,
    OllamaClient,
    PromptWorkbench,
    RulesClient,
    build_word_diff,
    extract_validated_response,
    format_qwen3_nonthinking_prompt,
    validate_loopback_url,
)
from web_ui import HTML_PAGE, create_server


class RuntimeClientTests(unittest.TestCase):
    def test_loopback_guard_rejects_remote_hosts(self):
        self.assertEqual(validate_loopback_url("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")
        self.assertEqual(validate_loopback_url("http://localhost:8080"), "http://localhost:8080")
        with self.assertRaises(ValueError):
            validate_loopback_url("https://example.com/api")
        with self.assertRaises(ValueError):
            validate_loopback_url("http://169.254.169.254/latest/meta-data")

    def test_extract_validated_response_handles_clean_json_and_think_tags(self):
        clean = extract_validated_response('{"action":"draft","text":"Use a checklist."}')
        self.assertEqual(clean, {"action": "draft", "text": "Use a checklist."})

        with_think = extract_validated_response('<think>\n</think>\n{"action":"ask","text":"Which export?"}')
        self.assertEqual(with_think, {"action": "ask", "text": "Which export?"})

        with self.assertRaises(ValueError):
            extract_validated_response('{"action":"run","text":"rm -rf /"}')

    def test_qwen3_nonthinking_prompt_has_empty_think_block(self):
        prompt = format_qwen3_nonthinking_prompt(packet("Use a table."))
        self.assertIn("<|im_start|>system\n", prompt)
        self.assertIn("<|im_start|>user\n", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_mock_ollama_and_llama_server_clients(self):
        captured: list[tuple[str, dict]] = []

        class _MockHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": "prompt-optimiser:latest"}]}).encode()
                elif self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode()
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode())
                captured.append((self.path, req_json))
                if self.path == "/api/chat":
                    reply = {"message": {"content": '{"action":"draft","text":"Standardize names only under `src/ui`."}'}}
                else:
                    reply = {"content": '{"action":"ask","text":"Can you send chart.png to the recipient?"}'}
                body = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), _MockHandler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            oc = OllamaClient(model="prompt-optimiser", base_url=f"http://127.0.0.1:{port}")
            self.assertTrue(oc.health()["ok"])
            res_o = oc(packet("unchanged except under `src/ui`"))
            self.assertEqual(res_o["action"], "draft")
            self.assertIn("`src/ui`", res_o["text"])

            lc = LlamaServerClient(base_url=f"http://127.0.0.1:{port}")
            self.assertTrue(lc.health()["ok"])
            res_l = lc(packet("copy screenshot", attachments=[{"name": "chart.png", "state": "local"}]))
            self.assertEqual(res_l["action"], "ask")

            # Verify Qwen3 think=False + strict schema + GBNF grammar sent
            ollama_req = next(p for path, p in captured if path == "/api/chat")
            self.assertIs(ollama_req["think"], False)
            self.assertEqual(ollama_req["options"]["temperature"], 0)
            self.assertIn("format", ollama_req)

            llama_req = next(p for path, p in captured if path == "/completion")
            self.assertIn("root ::=", llama_req["grammar"])
            self.assertEqual(llama_req["temperature"], 0.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_workbench_scrubs_secrets_and_enforces_stale_acceptance(self):
        wb = PromptWorkbench(":memory:")
        try:
            synthetic_token = "sk_live_" + "A" * 27
            blocked = wb.optimize(message="Use " + synthetic_token, backend="rules")
            self.assertTrue(blocked["blocked"])
            self.assertTrue(blocked["scrubbed_secret"])

            wb.add_note("format", "Prefer concise tables.")
            self.assertEqual(len(wb.list_notes()), 1)

            r1 = wb.optimize(
                message="use a checklist",
                history=[{"role": "user", "text": "Review the queue. Keep `push_id()` unchanged. Use a table."}],
                locks=["`push_id()`"],
                backend="rules",
            )
            self.assertFalse(r1["blocked"])
            self.assertEqual(r1["action"], "draft")
            self.assertIn("checklist", r1["text"])
            self.assertEqual(r1["warnings"], [])

            # Supersede with second draft, then ensure stale digest acceptance fails.
            r2 = wb.optimize(
                message="use plain text",
                history=[{"role": "user", "text": "Review the queue. Keep `push_id()` unchanged. Use a table."}],
                locks=["`push_id()`"],
                backend="rules",
            )
            with self.assertRaises(ValueError):
                wb.accept(version=r1["version"], digest=r1["digest"])

            acc = wb.accept(version=r2["version"], digest=r2["digest"])
            self.assertTrue(acc["accepted"])
            self.assertIn("plain text", acc["text"])
        finally:
            wb.close()

    def test_web_ui_http_endpoints_and_zero_emdash_offline_html(self):
        self.assertNotIn("\u2014", HTML_PAGE)
        self.assertNotIn("https://fonts.googleapis.com", HTML_PAGE)
        self.assertNotIn("cdn.jsdelivr.net", HTML_PAGE)

        with self.assertRaises(ValueError):
            create_server("0.0.0.0", 0)

        server, wb = create_server("127.0.0.1", 0, default_backend="rules")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("PromptOptimiser Workbench", html)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health?backend=rules", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["ok"])

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/optimize",
                data=json.dumps({
                    "message": "use a checklist",
                    "history": [{"role": "user", "text": "Review queue. Use a table."}],
                    "backend": "rules",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                out = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(out["action"], "draft")
                self.assertIn("checklist", out["text"])
                self.assertTrue(len(out["diff"]) > 0)
        finally:
            server.shutdown()
            server.server_close()
            wb.close()

    def test_word_diff_marks_edits(self):
        chunks = build_word_diff("Use a table.", "Use a checklist.")
        ops = {c["op"] for c in chunks}
        self.assertIn("delete", ops)
        self.assertIn("insert", ops)


if __name__ == "__main__":
    unittest.main()
