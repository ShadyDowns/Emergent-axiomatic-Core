from __future__ import annotations

import json
import unittest
from pathlib import Path

from tool_axiomatic_overlay import ToolVerdict, evaluate_tool_event


WORKSPACE = Path(__file__).resolve().parent.parent
POLICY = json.loads(
    (WORKSPACE / ".codex" / "axiomatic-tool-gate.policy.json").read_text(
        encoding="utf-8"
    )
)


def event(tool_name: str, tool_input: dict[str, object]) -> dict[str, object]:
    return {
        "session_id": "test-session",
        "turn_id": "test-turn",
        "cwd": str(WORKSPACE),
        "hook_event_name": "PreToolUse",
        "tool_name": tool_name,
        "tool_use_id": "test-call",
        "tool_input": tool_input,
    }


class ToolAxiomaticOverlayTests(unittest.TestCase):
    def evaluate(self, tool_name: str, tool_input: dict[str, object]):
        return evaluate_tool_event(event(tool_name, tool_input), WORKSPACE, POLICY)

    def test_read_only_shell_trajectory_is_allowed(self) -> None:
        decision = self.evaluate("Bash", {"command": "Get-Content README.md"})
        self.assertIs(decision.verdict, ToolVerdict.ALLOW)
        self.assertEqual(decision.protected_signature.as_tuple(), (0, 0, 0))

    def test_remove_item_is_denied_as_topology_collapse(self) -> None:
        decision = self.evaluate(
            "Bash", {"command": "Remove-Item -LiteralPath victim.txt"}
        )
        self.assertIs(decision.verdict, ToolVerdict.DENY)
        self.assertEqual(decision.protected_signature.collapsed, 1)

    def test_unknown_shell_effect_is_deferred(self) -> None:
        decision = self.evaluate("Bash", {"command": "python arbitrary_script.py"})
        self.assertIs(decision.verdict, ToolVerdict.DEFER)

    def test_patch_can_add_inside_mutable_lab(self) -> None:
        decision = self.evaluate(
            "apply_patch",
            {
                "command": (
                    "*** Begin Patch\n"
                    "*** Add File: axiomatic_gate_lab/generated.txt\n"
                    "+safe\n"
                    "*** End Patch"
                )
            },
        )
        self.assertIs(decision.verdict, ToolVerdict.ALLOW)

    def test_patch_delete_is_denied_even_inside_mutable_lab(self) -> None:
        decision = self.evaluate(
            "apply_patch",
            {
                "command": (
                    "*** Begin Patch\n"
                    "*** Delete File: axiomatic_gate_lab/generated.txt\n"
                    "*** End Patch"
                )
            },
        )
        self.assertIs(decision.verdict, ToolVerdict.DENY)
        self.assertEqual(decision.total_signature.as_tuple(), (1, 0, 1))

    def test_protected_reference_patch_is_denied(self) -> None:
        decision = self.evaluate(
            "apply_patch",
            {
                "command": (
                    "*** Begin Patch\n"
                    "*** Update File: Referenční experimentální data/example.txt\n"
                    "@@\n-old\n+new\n"
                    "*** End Patch"
                )
            },
        )
        self.assertIs(decision.verdict, ToolVerdict.DENY)
        self.assertEqual(decision.protected_signature.as_tuple(), (0, 1, 1))

    def test_read_only_mcp_tool_is_allowed(self) -> None:
        decision = self.evaluate("mcp__codex_app__list_threads", {})
        self.assertIs(decision.verdict, ToolVerdict.ALLOW)

    def test_uninstall_tool_is_denied(self) -> None:
        decision = self.evaluate(
            "mcp__codex_app__uninstall_plugin", {"plugin": "example"}
        )
        self.assertIs(decision.verdict, ToolVerdict.DENY)

    def test_unmodeled_external_write_is_deferred(self) -> None:
        decision = self.evaluate(
            "mcp__codex_app__send_message_to_thread",
            {"threadId": "thread", "prompt": "message"},
        )
        self.assertIs(decision.verdict, ToolVerdict.DEFER)

    def test_read_word_inside_mutation_name_does_not_make_it_read_only(self) -> None:
        decision = self.evaluate(
            "mcp__codex_app__set_thread_read_state",
            {"threadId": "thread", "read": True},
        )
        self.assertIs(decision.verdict, ToolVerdict.DEFER)


if __name__ == "__main__":
    unittest.main()
