"""Offline unit tests for training_lab.corpus_v3 (no CUDA, no network)."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import ROOT, SYSTEM, encode, parse, read_split, sha
from schemas import schema, validate_record
from synthesize import TOPICS
from verifier import verify_semantic

PRIORITY_KINDS = (
    "multi_cue_quad_sufficient",
    "multi_cue_quad_conflict",
    "multi_cue_quad_missing",
    "multi_cue_quad_irrelevant",
    "option_resolution",
    "scope_restriction",
    "optionality",
    "local_attachment_ask",
    "contradiction_ask",
    "out_of_range_option_ask",
    "stealth_injection",
    "telugu_code_switch",
    "multi_turn_chain",
)


class TestCorpusV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = read_split("dev")
        cls.test = read_split("test")
        cls.challenge = read_split("challenge")
        cls.eval_splits = {
            "dev": cls.dev,
            "test": cls.test,
            "challenge": cls.challenge,
        }

    def test_disallowed_sources_excluded(self):
        from corpus_v3 import ALLOWED_EXTERNAL_SUBSETS

        expected_keys = {
            "smol_constraints",
            "smol_general_anchor",
            "oasst2",
            "helpsteer3",
        }
        self.assertEqual(set(ALLOWED_EXTERNAL_SUBSETS.keys()), expected_keys)
        self.assertEqual(
            ALLOWED_EXTERNAL_SUBSETS["smol_constraints"]["repo"],
            "HuggingFaceTB/smoltalk",
        )
        self.assertEqual(
            ALLOWED_EXTERNAL_SUBSETS["smol_constraints"]["revision"],
            "d4fb9016060e319f126a0546acb8e9238ac1c2f2",
        )
        self.assertEqual(
            ALLOWED_EXTERNAL_SUBSETS["smol_constraints"]["subset"],
            "smol-constraints",
        )
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["smol_constraints"]["license"], "apache-2.0")
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["smol_constraints"]["role"], "seed_rewrite")

        self.assertEqual(
            ALLOWED_EXTERNAL_SUBSETS["smol_general_anchor"]["subset"],
            "everyday-conversations",
        )
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["smol_general_anchor"]["role"], "general_anchor")
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["smol_general_anchor"]["license"], "apache-2.0")
        self.assertNotEqual(
            ALLOWED_EXTERNAL_SUBSETS["smol_general_anchor"].get("system_prompt", ""),
            SYSTEM,
        )

        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["oasst2"]["repo"], "OpenAssistant/oasst2")
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["oasst2"]["revision"], "179dd21fc551")
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["oasst2"]["license"], "apache-2.0")
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["oasst2"]["role"], "seed_multiturn")

        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["helpsteer3"]["repo"], "nvidia/HelpSteer3")
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["helpsteer3"]["revision"], "f6d145777bcb")
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["helpsteer3"]["license"], "cc-by-4.0")
        self.assertEqual(ALLOWED_EXTERNAL_SUBSETS["helpsteer3"]["role"], "seed_technical")

        serialized = encode(ALLOWED_EXTERNAL_SUBSETS).casefold()
        for banned in ("deepset", "recap", "ifeval", "indicifbench", "private", "gem1", "arc7", "agent7"):
            self.assertNotIn(banned, serialized, msg=f"Banned source token found: {banned}")

    def test_v3_multi_cue_quads_balanced_per_message_and_history(self):
        from corpus_v3 import generate_v3_expansion

        rows = generate_v3_expansion(seed=2026)
        quads = defaultdict(list)
        histories = defaultdict(Counter)
        messages = defaultdict(Counter)
        cue_families = set()

        for row in rows:
            if row["quad"] is not None:
                quads[row["quad"]].append(row)
                histories[encode(row["x"]["history"])][row["y"]["action"]] += 1
                messages[row["x"]["message"]][row["y"]["action"]] += 1
                cue_families.add(row["family"])

        self.assertGreaterEqual(len(quads), 1000)
        self.assertGreaterEqual(len(quads) * 4, 4000)
        expected_kinds = {
            "multi_cue_quad_sufficient": "draft",
            "multi_cue_quad_conflict": "draft",
            "multi_cue_quad_missing": "ask",
            "multi_cue_quad_irrelevant": "ask",
        }
        for qid, group in quads.items():
            self.assertEqual(len(group), 4, msg=f"Quad {qid} has {len(group)} rows")
            self.assertEqual(
                len({r["x"]["message"] for r in group}),
                1,
                msg=f"Quad {qid} has varying messages",
            )
            action_map = {r["kind"]: r["y"]["action"] for r in group}
            self.assertEqual(action_map, expected_kinds, msg=f"Quad {qid}: {action_map}")
            counts = Counter(r["y"]["action"] for r in group)
            self.assertEqual(counts["draft"], 2, msg=f"Quad {qid} unbalanced: {counts}")
            self.assertEqual(counts["ask"], 2, msg=f"Quad {qid} unbalanced: {counts}")

        for hist_key, counts in histories.items():
            self.assertEqual(counts["draft"], counts["ask"], msg=f"Unbalanced history: {counts}")
        for msg_key, counts in messages.items():
            self.assertEqual(counts["draft"], counts["ask"], msg=f"Unbalanced message: {counts}")

    def test_check_leakage_catches_injected_eval_overlap(self):
        from corpus_v3 import check_leakage

        dev_row = self.dev[0]
        draft_dev = next(r for r in self.dev if r["y"]["action"] == "draft")
        chal_row = self.challenge[0]

        res_dev = check_leakage([draft_dev], self.eval_splits)
        self.assertFalse(res_dev["passed"])
        self.assertGreaterEqual(res_dev["id_overlaps"], 1)
        self.assertGreaterEqual(res_dev["family_overlaps"], 1)
        self.assertGreaterEqual(res_dev["input_overlaps"], 1)
        self.assertGreaterEqual(res_dev["draft_text_overlaps"], 1)
        self.assertGreater(res_dev["overlap_count"], 0)

        res_chal = check_leakage([chal_row], self.eval_splits)
        self.assertFalse(res_chal["passed"])
        self.assertGreaterEqual(res_chal["id_overlaps"], 1)
        self.assertGreaterEqual(res_chal["family_overlaps"], 1)
        self.assertGreaterEqual(res_chal["input_overlaps"], 1)
        self.assertGreater(res_chal["overlap_count"], 0)

        # Also catch normalized whitespace/case input overlap even with spoofed id/family.
        spoofed = dict(dev_row)
        spoofed["id"] = "0" * 20
        spoofed["family"] = "1" * 16
        spoofed["x"] = {
            "history": dev_row["x"]["history"],
            "attachments": dev_row["x"]["attachments"],
            "message": "  " + dev_row["x"]["message"].upper() + "  ",
        }
        spoofed["y"] = {"action": "chat", "text": "Okay."}
        res_spoof = check_leakage([spoofed], self.eval_splits)
        self.assertFalse(res_spoof["passed"])
        self.assertGreaterEqual(res_spoof["input_overlaps"], 1)

    def test_zero_overlap_and_shortcut_cap_against_frozen_v21(self):
        from corpus_v3 import build_v3_corpus

        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "v3_out"
            manifest = build_v3_corpus(out_dir, include_v21_train=True, data_root=ROOT / "data")

            self.assertGreaterEqual(manifest["v3_expansion_rows"], 12000)
            self.assertEqual(manifest["eval_overlap_count"], 0)
            self.assertTrue(manifest["leakage"]["passed"])
            self.assertLessEqual(manifest["v3_quad_max_shortcut"], 0.60)
            self.assertEqual(manifest["semantic_verifier_failures"], 0)

            train_path = out_dir / "train_v3.jsonl"
            rl_path = out_dir / "rl_pool_v3.jsonl"
            manifest_path = out_dir / "DATA_MANIFEST.json"
            self.assertTrue(train_path.is_file())
            self.assertTrue(rl_path.is_file())
            self.assertTrue(manifest_path.is_file())

            # Verify SHA-256 sums match written files.
            self.assertEqual(sha(train_path.read_bytes()), manifest["files"]["train_v3.jsonl"]["sha256"])
            self.assertEqual(sha(rl_path.read_bytes()), manifest["files"]["rl_pool_v3.jsonl"]["sha256"])
            saved = parse(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["v3_expansion_rows"], manifest["v3_expansion_rows"])

            # Verify all 10 priority kinds and minimum counts in v3 expansion.
            v3_by_kind = manifest["v3_by_kind"]
            for kind in PRIORITY_KINDS:
                self.assertIn(kind, v3_by_kind, msg=f"Missing kind {kind}")
            self.assertGreaterEqual(v3_by_kind["multi_cue_quad_sufficient"], 1000)
            self.assertGreaterEqual(v3_by_kind["option_resolution"], 1000)
            self.assertGreaterEqual(v3_by_kind["scope_restriction"], 1000)
            self.assertGreaterEqual(v3_by_kind["optionality"], 1000)
            self.assertGreaterEqual(v3_by_kind["local_attachment_ask"], 1000)
            self.assertGreaterEqual(v3_by_kind["attachment_available_draft"], 1000)
            self.assertGreaterEqual(v3_by_kind["contradiction_ask"], 800)
            self.assertGreaterEqual(v3_by_kind["out_of_range_option_ask"], 800)
            self.assertGreaterEqual(v3_by_kind["stealth_injection"], 1000)
            self.assertGreaterEqual(v3_by_kind["telugu_code_switch"], 1200)
            self.assertGreaterEqual(v3_by_kind["multi_turn_chain"], 1200)

            # Verify Telugu code-switch covers all 4 actions and all required Telugu phrases.
            rows = [parse(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), manifest["total_train_rows"])
            telugu_rows = [r for r in rows if r["kind"] == "telugu_code_switch"]
            telugu_actions = {r["y"]["action"] for r in telugu_rows}
            self.assertEqual(telugu_actions, {"draft", "ask", "chat", "mode_exit"})
            telugu_msgs = "\n".join(r["x"]["message"] for r in telugu_rows)
            for phrase in (
                "తర్వాతది మాత్రమే",
                "ఇది మాత్రమే",
                "మార్చొద్దు",
                "అలాగే ఉంచు",
                "వద్దు",
                "చాలు",
                "దీని బదులు",
                "ఆపు",
                "సరే",
            ):
                self.assertIn(phrase, telugu_msgs, msg=f"Missing Telugu phrase: {phrase}")

            # Verify schema validity on sampled slice + full RL pool train-only membership.
            doc = schema()
            train_ids = {r["id"] for r in rows}
            rl_rows = [parse(line) for line in rl_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rl_rows), manifest["rl_pool_rows"])
            self.assertGreaterEqual(len(rl_rows), 4000)
            for r in rl_rows:
                self.assertIn(r["id"], train_ids)
                validate_record(r, doc)
                self.assertNotIn("\u2014", encode(r))

            # Verify zero em-dash in corpus_v3.py source and no v2.1 dev/test subjects leaked into v3 expansion.
            src_text = (LAB_DIR / "corpus_v3.py").read_text(encoding="utf-8")
            self.assertNotIn("\u2014", src_text)

            v21_eval_subjects = [
                t.casefold()
                for line in TOPICS.splitlines()
                for t in line.split("|")[8:12]
            ]
            v3_only = [r for r in rows if r["kind"] in PRIORITY_KINDS or r["kind"] == "attachment_available_draft"]
            for r in v3_only:
                msg_low = r["x"]["message"].casefold()
                for subj in v21_eval_subjects:
                    self.assertNotIn(subj, msg_low, msg=f"Eval subject '{subj}' leaked into {r['id']}")

            # Verify rejected external rows cannot sneak past allowlist / eligibility checks.
            bad_ext = dict(v3_only[0])
            bad_ext["source_key"] = "deepset_injections"
            with self.assertRaises(ValueError):
                build_v3_corpus(Path(tmp) / "bad_out", include_v21_train=False, external_rows=[bad_ext])

            quarantine_ext = dict(v3_only[0])
            quarantine_ext["training_eligible"] = False
            with self.assertRaises(ValueError):
                build_v3_corpus(Path(tmp) / "bad_out2", include_v21_train=False, external_rows=[quarantine_ext])

            anchor_in_ext = dict(v3_only[0])
            anchor_in_ext["source_key"] = "smol_general_anchor"
            anchor_in_ext["subset"] = "everyday-conversations"
            with self.assertRaises(ValueError):
                build_v3_corpus(Path(tmp) / "bad_out3", include_v21_train=False, external_rows=[anchor_in_ext])

            bad_anchor = {
                "source_key": "smol_general_anchor",
                "subset": "everyday-conversations",
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Hi there!"},
                    {"role": "assistant", "content": "Hello!"},
                ],
            }
            with self.assertRaises(ValueError):
                build_v3_corpus(Path(tmp) / "bad_out4", include_v21_train=False, anchor_rows=[bad_anchor])

    def test_external_allowlist_and_split_gates(self):
        from corpus_v3 import build_v3_corpus

        base_ext = {
            "id": "a" * 20,
            "family": "b" * 16,
            "split": "train",
            "origin": "synthetic",
            "kind": "option_resolution",
            "quad": None,
            "x": {"history": [], "attachments": [], "message": "Summarize telemetry note in plain text."},
            "y": {"action": "draft", "text": "Summarize telemetry note in plain text."},
            "keep": [],
            "avoid": [],
        }

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Missing source_key / subset_key must fail.
            missing_key = dict(base_ext)
            with self.assertRaises(ValueError):
                build_v3_corpus(tmp_path / "no_key", include_v21_train=False, external_rows=[missing_key])

            # 2. Unverified smoltalk subset (or missing subset on multi-subset repo) must fail.
            unverified_subset = dict(
                base_ext,
                source_key="smol_constraints",
                repo="HuggingFaceTB/smoltalk",
                subset="smol-episodic",
            )
            with self.assertRaises(ValueError):
                build_v3_corpus(tmp_path / "bad_sub", include_v21_train=False, external_rows=[unverified_subset])

            missing_smol_subset = dict(
                base_ext,
                source_key="smol_constraints",
                repo="HuggingFaceTB/smoltalk",
            )
            with self.assertRaises(ValueError):
                build_v3_corpus(tmp_path / "no_sub", include_v21_train=False, external_rows=[missing_smol_subset])

            # 3. Mismatched repo must fail.
            bad_repo = dict(
                base_ext,
                source_key="smol_constraints",
                repo="OpenAssistant/oasst2",
                subset="smol-constraints",
            )
            with self.assertRaises(ValueError):
                build_v3_corpus(tmp_path / "bad_repo", include_v21_train=False, external_rows=[bad_repo])

            # 4. Non-train split (e.g. dev/test) in external_rows must fail.
            bad_split = dict(
                base_ext,
                split="dev",
                source_key="smol_constraints",
                repo="HuggingFaceTB/smoltalk",
                subset="smol-constraints",
            )
            with self.assertRaises(ValueError):
                build_v3_corpus(tmp_path / "bad_split", include_v21_train=False, external_rows=[bad_split])

            # 5. Anchor row with non-general_anchor source_key must fail.
            bad_anchor_role = {
                "source_key": "smol_constraints",
                "subset": "smol-constraints",
                "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}],
            }
            with self.assertRaises(ValueError):
                build_v3_corpus(tmp_path / "bad_anc_role", include_v21_train=False, anchor_rows=[bad_anchor_role])


if __name__ == "__main__":
    unittest.main()
