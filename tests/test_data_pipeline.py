#!/usr/bin/env python3
"""CPU unit tests for zero-leakage guard, multi-file gold ablation, Jinja formatting, and terse augmentation."""
from __future__ import annotations

import unittest

from q4_swe_lab.data import leakage_guard as lg
from q4_swe_lab.data import license_taxonomy as lt
from q4_swe_lab.data import multifile_ablation as ma
from q4_swe_lab.data import terse_augmenter as ta
from q4_swe_lab.data import trajectory_formatter as tf
from q4_swe_lab.data import five_tool_spec as f5


SAMPLE_MULTIFILE_DIFF = """diff --git a/pkg/a.py b/pkg/a.py
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -1,2 +1,3 @@
 def foo():
-    return 1
+    # updated
+    return 2
diff --git a/pkg/b.py b/pkg/b.py
--- a/pkg/b.py
+++ b/pkg/b.py
@@ -1,2 +1,2 @@
 def bar():
-    return foo()
+    return foo() + 1
"""


class TestDataPipeline(unittest.TestCase):
    def test_leakage_guard_repo_ban_and_13gram_detection(self) -> None:
        self.assertTrue(lg.is_banned_repo("tiangolo/fastapi")[0])
        self.assertTrue(lg.is_banned_repo("Textualize/rich")[0])
        self.assertFalse(lg.is_banned_repo("cleanorg/purepkg")[0])

        # Hunk-aware changed-line counting (counts actual +/- lines, ignores headers)
        self.assertEqual(tf.count_patch_changed_lines(SAMPLE_MULTIFILE_DIFF), 5)

        # License normalization & ecosystem taxonomy
        self.assertEqual(lt.normalize_license("The MIT License"), "MIT")
        self.assertIsNone(lt.normalize_license("GNU General Public License v3.0"))
        self.assertEqual(lt.classify_ecosystem_quadrant("pydantic/pydantic"), "web_typing")
        self.assertEqual(lt.classify_ecosystem_quadrant("scipy/scipy"), "scientific")

    def test_multifile_diff_split_and_single_file_gold_ablation(self) -> None:
        parts = ma.split_unified_diff_by_file(SAMPLE_MULTIFILE_DIFF)
        self.assertEqual(sorted(parts.keys()), ["pkg/a.py", "pkg/b.py"])
        self.assertIn("return 2", parts["pkg/a.py"])
        self.assertIn("return foo() + 1", parts["pkg/b.py"])

        # Case 1: True coupled multi-file bug (empty fails, full passes, every single file fails)
        def eval_coupled(patch_text: str, stage: str) -> ma.PatchEvalOutcome:
            if stage == "full_gold":
                return ma.PatchEvalOutcome(resolved=True)
            return ma.PatchEvalOutcome(resolved=False)

        rep = ma.verify_coupled_multifile_task("clean__pkg-1", SAMPLE_MULTIFILE_DIFF, eval_coupled)
        self.assertTrue(rep.calibrated)
        self.assertTrue(rep.true_coupled_multifile)

        # Case 2: Single file sufficient -> NOT true coupled
        def eval_single_ok(patch_text: str, stage: str) -> ma.PatchEvalOutcome:
            if stage in ("full_gold", "ablate:pkg/a.py"):
                return ma.PatchEvalOutcome(resolved=True)
            return ma.PatchEvalOutcome(resolved=False)

        rep2 = ma.verify_coupled_multifile_task("clean__pkg-2", SAMPLE_MULTIFILE_DIFF, eval_single_ok)
        self.assertTrue(rep2.calibrated)
        self.assertFalse(rep2.true_coupled_multifile)

        # Case 3: Infra error during ablation -> fail-closed
        def eval_infra_err(patch_text: str, stage: str) -> ma.PatchEvalOutcome:
            if stage == "full_gold":
                return ma.PatchEvalOutcome(resolved=True)
            if stage == "ablate:pkg/b.py":
                return ma.PatchEvalOutcome(resolved=False, infra_error=True)
            return ma.PatchEvalOutcome(resolved=False)

        rep3 = ma.verify_coupled_multifile_task("clean__pkg-3", SAMPLE_MULTIFILE_DIFF, eval_infra_err)
        self.assertFalse(rep3.true_coupled_multifile)

    def test_byte_exact_gemma4_jinja_template_rendering(self) -> None:
        tools = f5.get_f2_5tool_declarations()
        self.assertEqual(len(tools), 5)
        messages = [
            {"role": "system", "content": "You are a concise coding agent."},
            {"role": "user", "content": "Fix ValueError on empty input."},
            {
                "role": "assistant",
                "reasoning_content": "Locate the parser function.",
                "content": None,
                "tool_calls": [
                    {"function": {"name": "read_file", "arguments": {"filepath": "pkg/a.py", "start_line": 1, "end_line": 20}}}
                ],
            },
            {"role": "tool", "name": "read_file", "content": '{"content": "def foo(): return 1"}'},
        ]
        rendered = tf.render_vllm_v0_19_1_prompt(messages, tools=tools, enable_thinking=True, add_generation_prompt=True)
        self.assertTrue(rendered.startswith("<bos><|turn>system\n<|think|>"))
        self.assertIn("<|tool_call>call:read_file{", rendered)
        self.assertIn("<tool_call|><|tool_response>response:read_file{", rendered)
        self.assertNotIn("<tool_call|><turn|>", rendered)
        # vLLM v0.19.1 leaves <tool_response|> bare so the model autonomously emits <|channel>thought\n
        self.assertTrue(rendered.endswith("<tool_response|>"))

    def test_terse_prompt_anti_clairvoyance_validator(self) -> None:
        clean = "Fix incorrect default timeout handling when retry configuration omits backoff."
        v_ok = ta.validate_terse_prompt_no_leakage(clean, patch_files=["pkg/client.py"])
        self.assertTrue(v_ok.ok, v_ok.reasons)

        leaked = "Fix timeout bug inside pkg/client.py where retry loop ignores backoff setting."
        v_bad = ta.validate_terse_prompt_no_leakage(leaked, patch_files=["pkg/client.py"])
        self.assertFalse(v_bad.ok)


if __name__ == "__main__":
    unittest.main()
