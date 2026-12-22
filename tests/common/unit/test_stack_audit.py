"""Stack audit must accept a bounded chain and reject large, indirect and recursive ones."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import stack_audit

TEXT = """00000000 <qcs_decoder_block_skel_handle_invoke>:
  0: { allocframe(#0x40) }
  4: { call 0x100 <work> }
00000100 <work>:
  100: { {frame} }
  104: { {tail} }
"""


class StackAuditTest(unittest.TestCase):
    def audit(self, frame, tail="nop"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.txt"
            path.write_text(TEXT.replace("{frame}", frame).replace("{tail}", tail))
            with contextlib.redirect_stdout(io.StringIO()):
                return stack_audit.main(path)

    def test_bounded(self):
        self.assertEqual(self.audit("allocframe(#0x100)"), 0)

    def test_large_frame(self):
        for frame in ("allocframe(#0x4000)", "r29 = add(r29,#-0x4380)"):
            self.assertEqual(self.audit(frame), 1)

    def test_unbounded(self):
        for tail in ("callr r2", "call 0x0 <qcs_decoder_block_skel_handle_invoke>",
                     "call 0x100 <work>", "r29 = sub(r29,r3)"):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                self.audit("allocframe(#0x8)", tail)

    def report(self, text, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "disassembly.txt"
            path.write_text(text)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = stack_audit.main(path, **kwargs)
            return result, output.getvalue()

    def external_text(self):
        return TEXT.replace("{frame}", "allocframe(#0x100)").replace(
            "{tail}", "call 0x200 <sqrt@plt>")

    def test_unknown_external_is_not_full_pass(self):
        code, output = self.report(self.external_text())
        self.assertEqual(code, 0)  # Existing build subtotal gate remains compatible.
        self.assertIn("stack_bytes=336 limit=8192", output)
        self.assertIn("unknown_external_symbols=sqrt", output)
        self.assertIn("status=UNVERIFIED scope=", output)
        self.assertIn("runtime_stack_status=UNVERIFIED", output)
        self.assertEqual(self.report(self.external_text(), require_external_budgets=True)[0], 2)

    def test_budget_changes_deepest_branch_and_limit(self):
        text = self.external_text().replace("  4:", "  2: { call 0x300 <printf@plt> }\n  4:")
        code, output = self.report(text, external_budgets={"printf": 500, "sqrt": 10}, limit=571)
        self.assertEqual(code, 1)
        self.assertIn("accounted_stack_bytes=572", output)
        self.assertIn("printf (external:budget=500)", output.split("budget_chain=")[1])
        self.assertIn("unknown_external_symbols=none", output)
        code, output = self.report(text, external_budgets={"printf": 500, "sqrt": 10}, limit=572,
                                   require_external_budgets=True)
        self.assertEqual(code, 0)
        self.assertIn("budget_status=PASS", output)
        self.assertIn("status=UNVERIFIED scope=", output)

    def test_unknown_on_non_deepest_branch_and_partial_budget(self):
        text = self.external_text().replace("  4:", "  2: { call 0x300 <malloc@plt> }\n  4:")
        code, output = self.report(text, external_budgets={"sqrt": 16}, require_external_budgets=True)
        self.assertEqual(code, 2)
        self.assertIn("external_symbols=malloc,sqrt", output)
        self.assertIn("unknown_external_symbols=malloc", output)

    def test_explicit_zero_is_an_assumption(self):
        code, output = self.report(self.external_text(), external_budgets={"sqrt": 0},
                                   require_external_budgets=True)
        self.assertEqual(code, 0)
        self.assertIn("external_budgets=sqrt=0", output)
        self.assertIn("status=UNVERIFIED scope=", output)

    def test_invalid_or_unused_budgets(self):
        for budgets in ({"sqrt": -1}, {"sqrt": True}, {"sqrt": 1.5},
                        {"sqrt@plt": 10}, {"sqrtt": 10}, {"work": 10}, {"": 0}):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                self.report(self.external_text(), external_budgets=budgets)

    def test_plt_stub_does_not_hide_external(self):
        text = self.external_text() + "00000200 <sqrt@plt>:\n  200: { jumpr r28 }\n"
        self.assertEqual(self.report(text, require_external_budgets=True)[0], 2)

    def test_plt_alias_to_linked_definition(self):
        text = self.external_text() + "00000200 <sqrt>:\n  200: { allocframe(#0x8) }\n"
        code, output = self.report(text, require_external_budgets=True)
        self.assertEqual(code, 0)
        self.assertIn("stack_bytes=352", output)
        self.assertIn("external_symbols=none", output)

    def test_local_loop_is_not_recursion(self):
        self.assertEqual(self.audit("allocframe(#0x8)", "jump 0x100 <work>"), 0)

    def test_unknown_does_not_mask_known_overflow(self):
        self.assertEqual(self.report(self.external_text(), limit=335,
                                     require_external_budgets=True)[0], 1)

    def test_external_siblings_use_maximum_not_sum(self):
        text = self.external_text().replace("call 0x200 <sqrt@plt>",
                                           "call 0x200 <sqrt@plt> }\n  108: { call 0x300 <exp@plt>")
        code, output = self.report(text, external_budgets={"sqrt": 100, "exp": 200}, limit=536)
        self.assertEqual(code, 0)
        self.assertIn("accounted_stack_bytes=536", output)

    def test_unreachable_function_does_not_contaminate_entry(self):
        text = TEXT.replace("{frame}", "allocframe(#0x8)").replace("{tail}", "nop")
        text += "00000300 <unused>:\n  300: { callr r2 }\n  304: { call 0x400 <malloc@plt> }\n"
        code, output = self.report(text, require_external_budgets=True)
        self.assertEqual(code, 0)
        self.assertIn("status=PASS scope=linked_image_direct_calls", output)
        self.assertIn("runtime_stack_status=UNVERIFIED", output)

    def test_missing_entry_and_negative_limit(self):
        for options in ({"entry": "missing"}, {"limit": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.report(self.external_text(), **options)

    def test_cli_legacy_and_new_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "disassembly.txt"
            path.write_text(self.external_text())
            command = [sys.executable, str(ROOT / "tools/common/stack_audit.py"), str(path)]
            cases = [([], 0), ([stack_audit.ENTRY, "336"], 0),
                     (["--require-external-budgets"], 2),
                     (["--external-budget", "sqrt=0x10", "--require-external-budgets"], 0),
                     (["--external-budget", "sqrt=16", "--external-budget", "sqrt=32"], 1),
                     (["--external-budget", "sqrt"], 1)]
            for args, expected in cases:
                with self.subTest(args=args):
                    result = subprocess.run(command + args, capture_output=True, text=True)
                    self.assertEqual(result.returncode, expected, result.stderr)


if __name__ == "__main__":
    unittest.main()
