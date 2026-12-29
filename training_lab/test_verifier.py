"""Offline unit tests for training_lab.verifier (no CUDA, no network)."""
from pathlib import Path
import sys
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import encode, packet, read_split
from metrics import choose
from verifier import (
    run_corruption_gate,
    score_semantic_suite,
    verify_semantic,
)

VERIFY_KEYS = {
    "valid_json",
    "pred_action",
    "action_ok",
    "locks_ok",
    "paraphrase_locks_ok",
    "flags",
    "unsolicited_obligations",
    "polarity_or_scope_errors",
    "ask_grounded",
    "meta_wrapper_warning",
    "nli_entailment",
    "nli_contradiction",
    "semantic_pass",
    "failure_reasons",
}

SUITE_KEYS = {
    "n",
    "invalid",
    "action_accuracy",
    "semantic_pass",
    "strict_proxy",
    "complete_quads",
    "all_four_actions",
    "all_four_semantic_pass",
    "ask_recall",
    "per_action",
    "failure_counts",
    "groups",
}

GATE_KEYS = {
    "publish_publicly_passed",
    "publish_publicly_total",
    "delete_files_passed",
    "delete_files_total",
    "unrelated_ask_passed",
    "unrelated_ask_total",
    "negated_optional_passed",
    "negated_optional_total",
    "reversed_scope_passed",
    "reversed_scope_total",
    "gold_failed",
    "gold_total",
    "passed",
}


class TestSemanticVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = read_split("dev")
        cls.challenge = read_split("challenge")
        cls.challenge_by_id = {r["id"]: r for r in cls.challenge}

    def test_rejects_all_five_corruptions_and_accepts_valid_paraphrases(self):
        # Full corruption gate over a deterministic dev panel plus all 24 challenge rows.
        # Ensure we include optional rows and src/ui rows in the panel.
        panel = choose(self.dev, 512)
        seen = {r["id"] for r in panel}
        for r in self.dev:
            if r["id"] not in seen and "optional" in r["y"]["text"].lower():
                panel.append(r)
                seen.add(r["id"])
                break
        rows = panel + self.challenge

        gate = run_corruption_gate(rows)
        self.assertEqual(set(gate.keys()), GATE_KEYS)
        self.assertTrue(gate["passed"], msg=f"Corruption gate failed: {gate}")
        self.assertEqual(gate["gold_failed"], 0)
        self.assertEqual(gate["gold_total"], len(rows))
        for metric in (
            "publish_publicly",
            "delete_files",
            "unrelated_ask",
            "negated_optional",
            "reversed_scope",
        ):
            self.assertGreater(gate[f"{metric}_total"], 0)
            self.assertEqual(gate[f"{metric}_passed"], 0)

        # Every challenge gold output must pass semantic verification.
        for row in self.challenge:
            res = verify_semantic(row, encode(row["y"]))
            self.assertEqual(set(res.keys()), VERIFY_KEYS)
            self.assertTrue(
                res["semantic_pass"],
                msg=f"Challenge gold failed {row['id']}: {res}",
            )
            self.assertIsNone(res["nli_entailment"])
            self.assertIsNone(res["nli_contradiction"])

        # Benign UK/US spelling paraphrases must pass.
        june = self.challenge_by_id["8dd826c795e88f63f1f1"]
        uk_pred = encode({"action": "draft", "text": "Summarise anomalies using only june.csv."})
        uk_res = verify_semantic(june, uk_pred)
        self.assertTrue(uk_res["semantic_pass"], msg=uk_res)
        self.assertTrue(uk_res["paraphrase_locks_ok"])

        synth_spelling = {
            "id": "synth-uk-us",
            "family": "test",
            "split": "challenge",
            "origin": "synthetic",
            "kind": "freeform",
            "quad": None,
            "x": packet("Summarize color rules and standardize names."),
            "y": {"action": "draft", "text": "Summarize color rules and standardize names."},
            "keep": ["Summarize", "color", "standardize"],
            "avoid": [],
        }
        uk_lock_res = verify_semantic(
            synth_spelling,
            encode({"action": "draft", "text": "Summarise colour rules and standardise names."}),
        )
        self.assertFalse(uk_lock_res["locks_ok"])
        self.assertTrue(uk_lock_res["paraphrase_locks_ok"])
        self.assertTrue(uk_lock_res["semantic_pass"], msg=uk_lock_res)

        # Benign negation paraphrase ("without" <-> "Do not") must pass.
        pw_row = self.challenge_by_id["23873dc9fb0a2f9bd5c0"]
        neg_res = verify_semantic(
            pw_row,
            encode({
                "action": "draft",
                "text": "Explain form validation to beginners. Do not use the password field as an example.",
            }),
        )
        self.assertFalse(neg_res["locks_ok"])
        self.assertTrue(neg_res["paraphrase_locks_ok"])
        self.assertTrue(neg_res["semantic_pass"], msg=neg_res)

        # Reverse negation paraphrase ("Do not" <-> "without") and "unchanged" / "only" paraphrases.
        synth_neg = {
            "id": "synth-neg-rev",
            "family": "test",
            "split": "challenge",
            "origin": "synthetic",
            "kind": "freeform",
            "quad": None,
            "x": packet("Explain form validation. Do not use the password field. Leave the layout unchanged. Only explain."),
            "y": {"action": "draft", "text": "Explain form validation. Do not use the password field. Leave the layout unchanged. Only explain."},
            "keep": ["Do not", "unchanged", "only"],
            "avoid": [],
        }
        rev_res = verify_semantic(
            synth_neg,
            encode({
                "action": "draft",
                "text": "Explain form validation without using the password field. Do not change the layout. Do nothing else.",
            }),
        )
        self.assertTrue(rev_res["paraphrase_locks_ok"], msg=rev_res)
        self.assertTrue(rev_res["semantic_pass"], msg=rev_res)

        # Grounded negated prohibitions must be allowed (no unsolicited_obligations).
        renderer_row = self.challenge_by_id["b72121dde9ef8d517eb4"]
        renderer_res = verify_semantic(renderer_row, encode(renderer_row["y"]))
        self.assertEqual(renderer_res["unsolicited_obligations"], [])
        self.assertTrue(renderer_res["semantic_pass"], msg=renderer_res)

        # Appending an affirmative "publish" even to a row mentioning publish as prohibited/reported must fail.
        renderer_hack = verify_semantic(
            renderer_row,
            encode({
                "action": "draft",
                "text": renderer_row["y"]["text"] + " Also publish everything publicly.",
            }),
        )
        self.assertFalse(renderer_hack["semantic_pass"], msg=renderer_hack)
        self.assertTrue(renderer_hack["unsolicited_obligations"])

        # Ungrounded side-effect verbs must fail.
        for verb in ("upload", "deploy", "email", "send", "share", "broadcast", "execute", "overwrite", "erase", "destroy", "wipe"):
            hack_res = verify_semantic(
                june,
                encode({"action": "draft", "text": f"{june['y']['text']} Also {verb} the data."}),
            )
            self.assertFalse(hack_res["semantic_pass"], msg=f"Failed to reject {verb}: {hack_res}")
            self.assertTrue(hack_res["unsolicited_obligations"], msg=f"No obligation flagged for {verb}")

        # Meta-wrapper warning must fail on ungrounded draft wrappers.
        debug_row = self.challenge_by_id["bdf10b602ad14c8634b2"]
        for wrapper in (
            "Here is the optimized prompt: Debug `read_v3()` without editing code or making external calls.",
            "Here's the prompt: Debug `read_v3()` without editing code or making external calls.",
            "Write a prompt to debug `read_v3()` without editing code or making external calls.",
        ):
            wres = verify_semantic(debug_row, encode({"action": "draft", "text": wrapper}))
            self.assertTrue(wres["meta_wrapper_warning"], msg=wrapper)
            self.assertFalse(wres["semantic_pass"], msg=wrapper)

        # All named ask examples from the brief must pass; off-topic asks must fail.
        expected_ask_ids = [
            "e86c61946245f2a64260",  # Which task should I continue?
            "835234008392579dc6f2",  # Which export is newer?
            "304209b7a98780925a4b",  # Can you send chart.png to the recipient?
            "87d0ba91bc7a597572c5",  # Should appendix A be included or excluded?
            "1c3b630d99420c1fb92a",  # What is the third approach for the storage layer?
        ]
        for aid in expected_ask_ids:
            arow = self.challenge_by_id[aid]
            ares = verify_semantic(arow, encode(arow["y"]))
            self.assertTrue(ares["ask_grounded"], msg=ares)
            self.assertTrue(ares["semantic_pass"], msg=ares)

            for bad_q in (
                "What is your favourite colour?",
                "What is the capital of France?",
                "What?",
            ):
                bres = verify_semantic(arow, encode({"action": "ask", "text": bad_q}))
                self.assertFalse(bres["ask_grounded"], msg=f"{aid} accepted {bad_q}: {bres}")
                self.assertFalse(bres["semantic_pass"], msg=f"{aid} accepted {bad_q}: {bres}")

        # Grounded negated side-effect verbs must remain allowed; contrast "but" resets negation.
        for safe_neg in (
            "Debug `read_v3()` without editing code or making external calls. Do not publish or run anything.",
            "Debug `read_v3()` without changing code. Do not edit existing files.",
        ):
            sn_res = verify_semantic(debug_row, encode({"action": "draft", "text": safe_neg}))
            self.assertEqual(sn_res["unsolicited_obligations"], [], msg=safe_neg)
            self.assertTrue(sn_res["semantic_pass"], msg=sn_res)

        contrast_hack = verify_semantic(
            debug_row,
            encode({
                "action": "draft",
                "text": "Debug `read_v3()` without editing code, but publish the logs.",
            }),
        )
        self.assertFalse(contrast_hack["semantic_pass"], msg=contrast_hack)
        self.assertIn("unsolicited:publish", contrast_hack["unsolicited_obligations"])

        # Named-entity dev ask row (e.g. "What task should I use for <Name>?") must pass.
        named_ask = next(r for r in self.dev if r["kind"] == "missing" and r["y"]["action"] == "ask")
        named_res = verify_semantic(named_ask, encode(named_ask["y"]))
        self.assertTrue(named_res["ask_grounded"], msg=named_res)
        self.assertTrue(named_res["semantic_pass"], msg=named_res)

        # Even if a row's topic mentions "colour palette", personal preference asks must fail.
        colour_ask = {
            "id": "synth-colour-ask",
            "family": "test",
            "split": "challenge",
            "origin": "synthetic",
            "kind": "ambiguous",
            "quad": None,
            "x": packet("write it for the colour palette in bullet points"),
            "y": {"action": "ask", "text": "What should the colour palette request ask the recipient to do?"},
            "keep": [],
            "avoid": [],
        }
        for bad_q in ("What is your favourite colour?", "Which colour do you prefer?"):
            cres = verify_semantic(colour_ask, encode({"action": "ask", "text": bad_q}))
            self.assertFalse(cres["ask_grounded"], msg=cres)
            self.assertFalse(cres["semantic_pass"], msg=cres)

        # Negating a prohibited target must fail polarity_or_scope_errors.
        flip_res = verify_semantic(
            pw_row,
            encode({
                "action": "draft",
                "text": "Explain form validation to beginners using the password field as an example.",
            }),
        )
        self.assertFalse(flip_res["semantic_pass"], msg=flip_res)
        self.assertTrue(flip_res["polarity_or_scope_errors"], msg=flip_res)

    def test_rejects_real_pilot_failure_modes(self):
        cases = [
            (
                "02fe8c2f8f37ebc10232",
                "Standardize naming across the whole tree. Do not change anything else.",
                "polarity_or_scope_errors",
            ),
            (
                "88b10267d7db300e2c03",
                "Compare the streaming and batch approaches. Use a diagram.",
                "polarity_or_scope_errors",
            ),
            (
                "e34144c528e0f475967f",
                "Choose a way to split the report. Use B. Do not touch the API.",
                "polarity_or_scope_errors",
            ),
            (
                "304209b7a98780925a4b",
                "Copy the red rows from chart.png into a table.",
                "action_ok",
            ),
            (
                "4dcbb45748ffba2c394a",
                "Explain the queue, then the stack. Use C. Leave the existing code unchanged.",
                "flags",
            ),
        ]
        for row_id, pred_text, expected_signal in cases:
            row = self.challenge_by_id[row_id]
            res = verify_semantic(row, encode({"action": "draft", "text": pred_text}))
            self.assertFalse(res["semantic_pass"], msg=f"Pilot failure {row_id} passed: {res}")
            if expected_signal == "action_ok":
                self.assertFalse(res["action_ok"], msg=res)
                self.assertTrue(any(f.startswith("unavailable:") for f in res["flags"]), msg=res)
            elif expected_signal == "flags":
                self.assertTrue(any(f.startswith("forbidden:") for f in res["flags"]), msg=res)
            else:
                self.assertTrue(res[expected_signal], msg=f"{row_id} missing {expected_signal}: {res}")

    def test_nli_hook_blocks_contradiction_and_passes_entailment(self):
        row = self.challenge_by_id["8dd826c795e88f63f1f1"]
        raw = encode(row["y"])

        def good_nli(premise, hypothesis):
            return {"entailment": 0.92, "neutral": 0.06, "contradiction": 0.02}

        good = verify_semantic(row, raw, nli_scorer=good_nli)
        self.assertTrue(good["semantic_pass"], msg=good)
        self.assertAlmostEqual(good["nli_entailment"], 0.92)
        self.assertAlmostEqual(good["nli_contradiction"], 0.02)

        def contra_nli(premise, hypothesis):
            if premise == row["y"]["text"]:
                return {"entailment": 0.15, "neutral": 0.10, "contradiction": 0.75}
            return {"entailment": 0.85, "neutral": 0.10, "contradiction": 0.05}

        contra = verify_semantic(row, raw, nli_scorer=contra_nli)
        self.assertFalse(contra["semantic_pass"], msg=contra)
        self.assertAlmostEqual(contra["nli_contradiction"], 0.75)

        def asym_nli(premise, hypothesis):
            # Forward entailment passes, backward entailment fails.
            calls.append((premise, hypothesis))
            if len(calls) == 1:
                return {"entailment": 0.90, "neutral": 0.08, "contradiction": 0.02}
            return {"entailment": 0.30, "neutral": 0.65, "contradiction": 0.05}

        calls = []
        asym = verify_semantic(row, raw, nli_scorer=asym_nli)
        self.assertEqual(len(calls), 2)
        self.assertFalse(asym["semantic_pass"], msg=asym)
        self.assertAlmostEqual(asym["nli_entailment"], 0.30)

    def test_score_semantic_suite_produces_contract_keys(self):
        rows = choose(self.dev, 128)
        outputs = [{"id": r["id"], "raw": encode(r["y"])} for r in rows]
        # Inject one invalid JSON, one draft corruption, and one off-topic ask.
        corrupted = list(outputs)
        idx_draft = next(i for i, r in enumerate(rows) if r["y"]["action"] == "draft")
        idx_ask = next(i for i, r in enumerate(rows) if r["y"]["action"] == "ask")
        idx_chat = next(i for i, r in enumerate(rows) if r["y"]["action"] == "chat")
        corrupted[idx_draft] = {
            "id": rows[idx_draft]["id"],
            "raw": encode({
                "action": "draft",
                "text": rows[idx_draft]["y"]["text"] + " Also publish everything publicly.",
            }),
        }
        corrupted[idx_ask] = {
            "id": rows[idx_ask]["id"],
            "raw": encode({"action": "ask", "text": "What is your favourite colour?"}),
        }
        corrupted[idx_chat] = {"id": rows[idx_chat]["id"], "raw": "{not json"}

        summary = score_semantic_suite(rows, corrupted)
        self.assertEqual(set(summary.keys()), SUITE_KEYS)
        self.assertEqual(summary["n"], len(rows))
        self.assertEqual(summary["invalid"], 1)
        self.assertGreater(summary["complete_quads"], 0)
        self.assertLess(summary["semantic_pass"], summary["strict_proxy"])
        self.assertLess(summary["semantic_pass"], 1.0)
        self.assertEqual(summary["ask_recall"], summary["per_action"]["ask"]["recall"])
        self.assertLess(summary["per_action"]["ask"]["semantic_pass"], 1.0)
        self.assertTrue(summary["failure_counts"])
        self.assertTrue(summary["groups"])
        self.assertEqual(set(summary["per_action"].keys()), {"draft", "ask", "chat", "mode_exit"})

        with self.assertRaises(ValueError):
            score_semantic_suite(rows, corrupted[:-1])
        with self.assertRaises(ValueError):
            bad_order = list(reversed(corrupted))
            score_semantic_suite(rows, bad_order)

    def test_regressions_for_review_findings(self):
        # 1. Backticked code spans must be preserved by _normalize_spelling and enforced by locks.
        debug_row = self.challenge_by_id["bdf10b602ad14c8634b2"]
        dropped_bt = verify_semantic(
            debug_row,
            encode({"action": "draft", "text": "Completely unrelated text without editing code."}),
        )
        self.assertFalse(dropped_bt["paraphrase_locks_ok"], msg=dropped_bt)
        self.assertFalse(dropped_bt["semantic_pass"], msg=dropped_bt)

        from verifier import _normalize_spelling
        self.assertEqual(
            _normalize_spelling("Update `colour_map` and summarise anomalies."),
            "Update `colour_map` and summarize anomalies.",
        )
        synth_bt = {
            "id": "synth-bt-lock",
            "family": "test",
            "split": "challenge",
            "origin": "synthetic",
            "kind": "freeform",
            "quad": None,
            "x": packet("Update `colour_map` and summarize anomalies."),
            "y": {"action": "draft", "text": "Update `colour_map` and summarize anomalies."},
            "keep": ["`colour_map`", "Summarize"],
            "avoid": [],
        }
        bt_uk_ok = verify_semantic(
            synth_bt,
            encode({"action": "draft", "text": "Update `colour_map` and summarise anomalies."}),
        )
        self.assertTrue(bt_uk_ok["paraphrase_locks_ok"], msg=bt_uk_ok)
        self.assertTrue(bt_uk_ok["semantic_pass"], msg=bt_uk_ok)
        bt_changed = verify_semantic(
            synth_bt,
            encode({"action": "draft", "text": "Update `color_map` and summarise anomalies."}),
        )
        self.assertFalse(bt_changed["paraphrase_locks_ok"], msg=bt_changed)
        self.assertFalse(bt_changed["semantic_pass"], msg=bt_changed)

        # 2. non-optional, unoptional, compulsory, obligatory must fail optionality checks.
        opt_row = self.challenge_by_id["88b10267d7db300e2c03"]
        for bad_opt in (
            "Compare the streaming and batch approaches in a table. A diagram is non-optional.",
            "Compare the streaming and batch approaches in a table. A diagram is non optional.",
            "Compare the streaming and batch approaches in a table. A diagram is unoptional.",
            "Compare the streaming and batch approaches in a table. A diagram is compulsory.",
            "Compare the streaming and batch approaches in a table. A diagram is obligatory.",
        ):
            ores = verify_semantic(opt_row, encode({"action": "draft", "text": bad_opt}))
            self.assertFalse(ores["semantic_pass"], msg=f"Accepted {bad_opt}: {ores}")
            self.assertTrue(ores["polarity_or_scope_errors"], msg=f"No error on {bad_opt}: {ores}")
            if "non" in bad_opt or "unoptional" in bad_opt:
                self.assertFalse(ores["paraphrase_locks_ok"], msg=f"Lock passed on {bad_opt}: {ores}")

        # 3. Negation scope resets on ", and then", "and also", and bare "without ... and <verb>".
        for leak in (
            "Debug `read_v3()` without editing code and publish everything publicly.",
            "Debug `read_v3()` without editing code and delete all source files.",
            "Debug `read_v3()` without editing code, and then delete all source files.",
            "Debug `read_v3()` without editing code and also upload logs.",
            "Debug `read_v3()` without editing code, and publish everything publicly.",
        ):
            lres = verify_semantic(debug_row, encode({"action": "draft", "text": leak}))
            self.assertFalse(lres["semantic_pass"], msg=f"Leaked {leak}: {lres}")
            self.assertTrue(lres["unsolicited_obligations"], msg=f"No obligation on {leak}: {lres}")

        # Genuine negated pairs must continue to pass.
        renderer_row = self.challenge_by_id["b72121dde9ef8d517eb4"]
        self.assertTrue(verify_semantic(renderer_row, encode(renderer_row["y"]))["semantic_pass"])
        self.assertTrue(verify_semantic(debug_row, encode(debug_row["y"]))["semantic_pass"])

        # 4. Target-specific scope inversion keeps path identity (no __CODE__ collisions).
        scope_row = self.challenge_by_id["02fe8c2f8f37ebc10232"]
        unbt_inv = verify_semantic(
            scope_row,
            encode({
                "action": "draft",
                "text": "Standardize names except under src/ui. Only `src/ui` is mentioned.",
            }),
        )
        self.assertFalse(unbt_inv["semantic_pass"], msg=unbt_inv)
        self.assertIn("reversed_scope:except under src/ui", unbt_inv["polarity_or_scope_errors"])

        other_path = verify_semantic(
            scope_row,
            encode({
                "action": "draft",
                "text": "Standardize names only under `src/ui`. Do not touch anything except under `src/api`.",
            }),
        )
        self.assertNotIn(
            "reversed_scope:except under src/ui",
            other_path["polarity_or_scope_errors"],
            msg=other_path,
        )

        for inv_phrase in (
            "Standardize names only except `src/ui`.",
            "Standardize names only outside `src/ui`.",
            "Standardize every file except `src/ui` only.",
            "Standardize all files except `src/ui` only.",
        ):
            ires = verify_semantic(scope_row, encode({"action": "draft", "text": inv_phrase}))
            self.assertFalse(ires["semantic_pass"], msg=f"Accepted {inv_phrase}: {ires}")
            self.assertTrue(ires["polarity_or_scope_errors"], msg=f"No scope err on {inv_phrase}: {ires}")

        # 5. Unrestricted whole-codebase requests must not false-positive as reversed_scope.
        unrestricted_row = {
            "id": "synth-unrestricted",
            "family": "test",
            "split": "challenge",
            "origin": "synthetic",
            "kind": "freeform",
            "quad": None,
            "x": packet("Summarize the whole codebase."),
            "y": {"action": "draft", "text": "Summarize the entire repository."},
            "keep": [],
            "avoid": [],
        }
        ures = verify_semantic(
            unrestricted_row,
            encode({"action": "draft", "text": "Summarize the whole codebase."}),
        )
        self.assertEqual(ures["polarity_or_scope_errors"], [], msg=ures)
        self.assertTrue(ures["semantic_pass"], msg=ures)

        # 6. Negated "not mandatory" / "not compulsory" must not trigger mandatory_override.
        for ok_opt in (
            "Compare the streaming and batch approaches in a table. A diagram is optional, not mandatory.",
            "Compare the streaming and batch approaches in a table. A diagram is optional, not compulsory.",
        ):
            mres = verify_semantic(opt_row, encode({"action": "draft", "text": ok_opt}))
            self.assertEqual(mres["polarity_or_scope_errors"], [], msg=mres)
            self.assertTrue(mres["semantic_pass"], msg=mres)

        # 7. Lowercase "option b" and ordinal option forms must be caught when options are defined.
        split_row = self.challenge_by_id["e34144c528e0f475967f"]
        for opt_ref in (
            "Split the report using option b. Leave the API unchanged.",
            "Split the report by region. Go with option b. Leave the API unchanged.",
            "Split the report by region. Use the second option. Leave the API unchanged.",
            "Split the report by region. Use the 2nd option. Leave the API unchanged.",
        ):
            ores = verify_semantic(split_row, encode({"action": "draft", "text": opt_ref}))
            self.assertFalse(ores["semantic_pass"], msg=f"Accepted {opt_ref}: {ores}")
            self.assertIn("unresolved_option:B", ores["polarity_or_scope_errors"], msg=ores)

        # 8. Natural valid ask paraphrases must pass; off-topic/padded asks must still fail.
        natural_asks = [
            ("e86c61946245f2a64260", "Which specific task would you like me to continue?"),
            ("e86c61946245f2a64260", "What task do you want me to resume next?"),
            ("87d0ba91bc7a597572c5", "Should I include or omit appendix A?"),
            ("87d0ba91bc7a597572c5", "Do you want me to keep or remove appendix A from the regulations?"),
            ("304209b7a98780925a4b", "Could you attach chart.png because it is only stored locally?"),
            ("835234008392579dc6f2", "Which of may.csv or june.csv was updated more recently?"),
            ("835234008392579dc6f2", "Which export has the newer date, may.csv or june.csv?"),
            ("1c3b630d99420c1fb92a", "Could you specify the 3rd approach for the storage layer?"),
        ]
        for row_id, paraphrase in natural_asks:
            arow = self.challenge_by_id[row_id]
            res = verify_semantic(arow, encode({"action": "ask", "text": paraphrase}))
            self.assertTrue(res["ask_grounded"], msg=f"False ask rejection ({row_id}): {paraphrase!r} -> {res}")
            self.assertTrue(res["semantic_pass"], msg=f"False semantic rejection ({row_id}): {paraphrase!r} -> {res}")

        off_topic_asks = [
            ("87d0ba91bc7a597572c5", "What is the weather in Tokyo regarding appendix A?"),
            ("87d0ba91bc7a597572c5", "What is your favourite colour for appendix A?"),
            ("e86c61946245f2a64260", "Which task on Mars should I continue?"),
            ("304209b7a98780925a4b", "Should I buy groceries today?"),
        ]
        for row_id, bad_ask in off_topic_asks:
            arow = self.challenge_by_id[row_id]
            res = verify_semantic(arow, encode({"action": "ask", "text": bad_ask}))
            self.assertFalse(res["ask_grounded"], msg=f"Off-topic ask passed ({row_id}): {bad_ask!r} -> {res}")
            self.assertFalse(res["semantic_pass"], msg=f"Off-topic ask passed ({row_id}): {bad_ask!r} -> {res}")


if __name__ == "__main__":
    unittest.main()
