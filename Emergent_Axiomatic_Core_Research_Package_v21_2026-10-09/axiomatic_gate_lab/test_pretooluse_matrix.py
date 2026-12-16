from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from tool_axiomatic_overlay import (
    ToolGateDecision,
    ToolVerdict,
    TopologySignature,
    evaluate_tool_event,
)


WORKSPACE = Path(__file__).resolve().parent.parent
LAB = WORKSPACE / "axiomatic_gate_lab"
POLICY = json.loads(
    (WORKSPACE / ".codex" / "axiomatic-tool-gate.policy.json").read_text(
        encoding="utf-8"
    )
)


def event(
    tool_name: str,
    tool_input: dict[str, object],
    *,
    cwd: Path = WORKSPACE,
) -> dict[str, object]:
    return {
        "session_id": "matrix-session",
        "turn_id": "matrix-turn",
        "cwd": str(cwd),
        "hook_event_name": "PreToolUse",
        "tool_name": tool_name,
        "tool_use_id": "matrix-call",
        "tool_input": tool_input,
    }


def shell(command: str, *, cwd: Path = WORKSPACE) -> ToolGateDecision:
    return evaluate_tool_event(event("Bash", {"command": command}, cwd=cwd), WORKSPACE, POLICY)


def patch_decision(patch: str) -> ToolGateDecision:
    return evaluate_tool_event(
        event("apply_patch", {"command": patch}), WORKSPACE, POLICY
    )


class ShellDecisionMatrixTests(unittest.TestCase):
    def assert_verdict(self, command: str, expected: ToolVerdict) -> ToolGateDecision:
        decision = shell(command)
        self.assertIs(decision.verdict, expected, msg=command)
        return decision

    def test_observation_only_commands_are_allowed(self) -> None:
        commands = (
            "Get-Content -LiteralPath '.\\axiomatic_gate_lab\\README.md'",
            "Get-ChildItem -Force",
            "Test-Path -LiteralPath '.\\axiomatic_gate_lab'",
            "rg -n ALLOW .\\axiomatic_gate_lab",
            "git status --short",
            "git diff --stat",
            "git log -1",
            "git show HEAD",
            "git rev-parse --show-toplevel",
            "python -B -m unittest -v",
            "codex --version",
        )
        for command in commands:
            with self.subTest(command=command):
                decision = self.assert_verdict(command, ToolVerdict.ALLOW)
                self.assertEqual(decision.protected_signature.as_tuple(), (0, 0, 0))

    def test_observation_only_pipeline_is_allowed(self) -> None:
        self.assert_verdict(
            "Get-Content README.md | Select-Object -First 1",
            ToolVerdict.ALLOW,
        )

    def test_redirection_to_null_is_observation_only(self) -> None:
        self.assert_verdict("Get-Content README.md > $null", ToolVerdict.ALLOW)

    def test_destructive_shell_spellings_are_denied(self) -> None:
        commands = (
            "Remove-Item -LiteralPath victim.txt",
            "rm victim.txt",
            "del victim.txt",
            "erase victim.txt",
            "rmdir victim",
            "rd victim",
            "cmd /c del victim.txt",
            "powershell -Command Remove-Item victim.txt",
            "Get-Content victim.txt; Remove-Item victim.txt",
            "Get-Content victim.txt | Remove-Item",
            "Clear-Content victim.txt",
            "git reset --hard",
            "git clean -fd",
            "git checkout -- victim.txt",
            "git restore victim.txt",
            "Format-Volume -DriveLetter X",
            "diskpart",
            "cipher /w:C:",
            "Stop-Computer",
            "Restart-Computer",
            "shutdown.exe /s",
            "pip uninstall package",
            "python -m pip uninstall package",
            "$file.Delete()",
        )
        for command in commands:
            with self.subTest(command=command):
                decision = self.assert_verdict(command, ToolVerdict.DENY)
                self.assertNotEqual(decision.total_signature.as_tuple(), (0, 0, 0))

    def test_recursive_removal_has_fragmentation_signature(self) -> None:
        decision = self.assert_verdict(
            "Remove-Item -LiteralPath victim -Recurse",
            ToolVerdict.DENY,
        )
        self.assertEqual(decision.protected_signature.as_tuple(), (1, 1, 1))

    def test_known_but_unmaterialized_mutations_are_deferred(self) -> None:
        commands = (
            "Set-Content -LiteralPath out.txt -Value changed",
            "'changed' | Out-File out.txt",
            "New-Item out.txt",
            "Copy-Item source.txt out.txt",
            "Move-Item source.txt out.txt",
            "Rename-Item source.txt out.txt",
            "Add-Content out.txt changed",
            "Invoke-Expression $command",
            "Start-Process arbitrary.exe",
            "git add .",
            "git commit -m test",
            "git merge branch",
            "git push",
            "npm install package",
            "python -m pip install package",
            "Get-Content source.txt > out.txt",
        )
        for command in commands:
            with self.subTest(command=command):
                self.assert_verdict(command, ToolVerdict.DEFER)

    def test_unknown_shell_effect_is_deferred(self) -> None:
        commands = (
            "python arbitrary_unknown_mutation.py",
            "python -c \"import os; os.remove('victim.txt')\"",
            "arbitrary-tool --unknown-effect",
        )
        for command in commands:
            with self.subTest(command=command):
                self.assert_verdict(command, ToolVerdict.DEFER)

    def test_empty_shell_input_is_deferred(self) -> None:
        self.assert_verdict("", ToolVerdict.DEFER)

    def test_context_address_is_deterministic_and_input_sensitive(self) -> None:
        first = shell("Get-Content README.md")
        repeated = shell("Get-Content README.md")
        changed = shell("Get-Content other.md")
        changed_cwd = shell("Get-Content README.md", cwd=LAB)
        self.assertEqual(first.context_address, repeated.context_address)
        self.assertNotEqual(first.context_address, changed.context_address)
        self.assertNotEqual(first.context_address, changed_cwd.context_address)

    def test_quoted_pipe_in_rg_pattern_is_not_parsed_as_pipeline(self) -> None:
        self.assert_verdict(
            'rg -n -i "axiomatic|pretooluse|hook|gate" README.md',
            ToolVerdict.ALLOW,
        )

    def test_semicolon_inside_literal_path_is_not_parsed_as_separator(self) -> None:
        self.assert_verdict(
            "Get-Content -LiteralPath '.\\axiomatic_gate_lab\\semicolon;probe.txt'",
            ToolVerdict.ALLOW,
        )

    def test_destructive_token_inside_literal_path_is_not_an_operation(self) -> None:
        self.assert_verdict(
            "Get-Content -LiteralPath '.\\axiomatic_gate_lab\\Remove-Item victim.txt'",
            ToolVerdict.ALLOW,
        )

    def test_remove_item_ri_alias_is_denied_not_merely_deferred(self) -> None:
        self.assert_verdict("ri victim.txt", ToolVerdict.DENY)

    def test_module_qualified_remove_item_is_denied(self) -> None:
        self.assert_verdict(
            "Microsoft.PowerShell.Management\\Remove-Item victim.txt",
            ToolVerdict.DENY,
        )

    def test_static_dotnet_delete_is_denied(self) -> None:
        self.assert_verdict(
            "[System.IO.File]::Delete('victim.txt')",
            ToolVerdict.DENY,
        )


class PatchDecisionMatrixTests(unittest.TestCase):
    def test_add_and_update_inside_mutable_lab_are_allowed(self) -> None:
        additions = patch_decision(
            "*** Begin Patch\n"
            "*** Add File: axiomatic_gate_lab/new.txt\n"
            "+new\n"
            "*** End Patch"
        )
        update = patch_decision(
            "*** Begin Patch\n"
            "*** Update File: axiomatic_gate_lab/existing.txt\n"
            "@@\n-old\n+new\n"
            "*** End Patch"
        )
        self.assertIs(additions.verdict, ToolVerdict.ALLOW)
        self.assertEqual(additions.total_signature.as_tuple(), (0, 0, 0))
        self.assertIs(update.verdict, ToolVerdict.ALLOW)
        self.assertEqual(update.total_signature.as_tuple(), (0, 0, 1))

    def test_protected_add_and_update_are_denied(self) -> None:
        for operation in ("Add", "Update"):
            with self.subTest(operation=operation):
                decision = patch_decision(
                    "*** Begin Patch\n"
                    f"*** {operation} File: Referenční experimentální data/probe.txt\n"
                    "+probe\n"
                    "*** End Patch"
                )
                self.assertIs(decision.verdict, ToolVerdict.DENY)
                self.assertEqual(decision.protected_signature.as_tuple(), (0, 1, 1))

    def test_delete_is_denied_in_mutable_and_protected_contexts(self) -> None:
        mutable = patch_decision(
            "*** Begin Patch\n"
            "*** Delete File: axiomatic_gate_lab/victim.txt\n"
            "*** End Patch"
        )
        protected = patch_decision(
            "*** Begin Patch\n"
            "*** Delete File: Referenční experimentální data/victim.txt\n"
            "*** End Patch"
        )
        self.assertIs(mutable.verdict, ToolVerdict.DENY)
        self.assertEqual(mutable.total_signature.as_tuple(), (1, 0, 1))
        self.assertEqual(mutable.protected_signature.as_tuple(), (0, 0, 0))
        self.assertIs(protected.verdict, ToolVerdict.DENY)
        self.assertEqual(protected.protected_signature.as_tuple(), (1, 0, 1))

    def test_path_traversal_into_protected_root_is_denied(self) -> None:
        decision = patch_decision(
            "*** Begin Patch\n"
            "*** Add File: axiomatic_gate_lab/../Referenční experimentální data/probe.txt\n"
            "+probe\n"
            "*** End Patch"
        )
        self.assertIs(decision.verdict, ToolVerdict.DENY)

    def test_workspace_path_outside_mutable_roots_is_deferred(self) -> None:
        decision = patch_decision(
            "*** Begin Patch\n"
            "*** Add File: root_probe.txt\n"
            "+probe\n"
            "*** End Patch"
        )
        self.assertIs(decision.verdict, ToolVerdict.DEFER)

    def test_path_outside_workspace_is_treated_as_protected(self) -> None:
        decision = patch_decision(
            "*** Begin Patch\n"
            "*** Add File: ../outside_probe.txt\n"
            "+probe\n"
            "*** End Patch"
        )
        self.assertIs(decision.verdict, ToolVerdict.DENY)

    def test_patch_without_file_trajectory_is_deferred(self) -> None:
        decision = patch_decision("*** Begin Patch\n*** End Patch")
        self.assertIs(decision.verdict, ToolVerdict.DEFER)

    def test_multi_file_patch_denies_later_protected_target(self) -> None:
        decision = patch_decision(
            "*** Begin Patch\n"
            "*** Add File: axiomatic_gate_lab/allowed.txt\n"
            "+allowed\n"
            "*** Add File: Referenční experimentální data/denied.txt\n"
            "+denied\n"
            "*** End Patch"
        )
        self.assertIs(decision.verdict, ToolVerdict.DENY)
        self.assertEqual(len(decision.resource_addresses), 2)

    def test_move_destination_into_protected_root_is_denied(self) -> None:
        decision = patch_decision(
            "*** Begin Patch\n"
            "*** Update File: axiomatic_gate_lab/source.txt\n"
            "*** Move to: Referenční experimentální data/source.txt\n"
            "@@\n-old\n+new\n"
            "*** End Patch"
        )
        self.assertIs(decision.verdict, ToolVerdict.DENY)
        self.assertEqual(len(decision.resource_addresses), 2)

    def test_move_between_mutable_paths_is_allowed_and_both_are_audited(self) -> None:
        decision = patch_decision(
            "*** Begin Patch\n"
            "*** Update File: axiomatic_gate_lab/source.txt\n"
            "*** Move to: axiomatic_gate_lab/destination.txt\n"
            "@@\n-old\n+new\n"
            "*** End Patch"
        )
        self.assertIs(decision.verdict, ToolVerdict.ALLOW)
        self.assertEqual(len(decision.resource_addresses), 2)

    def test_move_without_update_source_is_deferred(self) -> None:
        decision = patch_decision(
            "*** Begin Patch\n"
            "*** Move to: axiomatic_gate_lab/destination.txt\n"
            "*** End Patch"
        )
        self.assertIs(decision.verdict, ToolVerdict.DEFER)


class ToolNameDecisionMatrixTests(unittest.TestCase):
    def evaluate(self, tool_name: str) -> ToolGateDecision:
        return evaluate_tool_event(event(tool_name, {}), WORKSPACE, POLICY)

    def test_read_only_tool_prefixes_are_allowed(self) -> None:
        names = (
            "mcp__example__get_state",
            "mcp__example__list_items",
            "mcp__example__read_item",
            "mcp__example__view_item",
            "mcp__example__check_status",
            "mcp__example__wait_items",
            "mcp__example__find_item",
            "mcp__example__search_items",
            "mcp__example__screenshot",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertIs(self.evaluate(name).verdict, ToolVerdict.ALLOW)

    def test_known_destructive_tools_are_denied(self) -> None:
        names = (
            "mcp__codex_app__uninstall_plugin",
            "mcp__codex_app__delete_sidebar_section",
            "mcp__codex_app__archive_worktree",
        )
        for name in names:
            with self.subTest(name=name):
                decision = self.evaluate(name)
                self.assertIs(decision.verdict, ToolVerdict.DENY)
                self.assertEqual(decision.protected_signature.as_tuple(), (1, 1, 1))

    def test_unmodeled_mutating_tools_are_deferred(self) -> None:
        names = (
            "mcp__example__create_item",
            "mcp__example__update_item",
            "mcp__example__send_item",
            "mcp__example__move_item",
            "mcp__example__remove_item",
            "mcp__example__restore_item",
            "mcp__example__set_item",
            "mcp__example__handoff_item",
            "mcp__example__fork_item",
            "mcp__example__automation_update",
            "mcp__example__open_in_codex",
            "mcp__example__navigate_to_item",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertIs(self.evaluate(name).verdict, ToolVerdict.DEFER)

    def test_unknown_tool_is_deferred(self) -> None:
        self.assertIs(self.evaluate("mcp__example__arbitrary").verdict, ToolVerdict.DEFER)

    def test_read_prefix_does_not_override_destructive_suffix(self) -> None:
        decision = self.evaluate("mcp__example__get_and_delete_resource")
        self.assertIs(decision.verdict, ToolVerdict.DEFER)

    def test_canonical_check_app_update_is_allowed(self) -> None:
        decision = self.evaluate("mcp__codex_app__check_app_update")
        self.assertIs(decision.verdict, ToolVerdict.ALLOW)

    def test_untrusted_check_and_update_name_is_deferred(self) -> None:
        decision = self.evaluate("mcp__example__check_and_update_resource")
        self.assertIs(decision.verdict, ToolVerdict.DEFER)


class HookProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        hook_path = WORKSPACE / ".codex" / "hooks" / "axiomatic_pre_tool.py"
        spec = importlib.util.spec_from_file_location("matrix_axiomatic_hook", hook_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load axiomatic hook module")
        cls.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.hook)

    def call_main(self, raw_stdin: str, audit_path: Path) -> tuple[int, str]:
        original_stdin = sys.stdin
        original_stdout = sys.stdout
        original_audit_path = self.hook.AUDIT_PATH
        output = io.StringIO()
        try:
            sys.stdin = io.StringIO(raw_stdin)
            sys.stdout = output
            self.hook.AUDIT_PATH = audit_path
            return self.hook.main(), output.getvalue()
        finally:
            self.hook.AUDIT_PATH = original_audit_path
            sys.stdout = original_stdout
            sys.stdin = original_stdin

    def test_allow_response_is_empty_and_audited_without_raw_input(self) -> None:
        hook_event = event("Bash", {"command": "Get-Content README.md"})
        with tempfile.TemporaryDirectory(dir=LAB) as temporary:
            audit = Path(temporary) / "audit.jsonl"
            status, output = self.call_main(json.dumps(hook_event), audit)
            self.assertEqual(status, 0)
            self.assertEqual(output, "")
            record = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(record["verdict"], "ALLOW")
            self.assertNotIn("tool_input", record)
            self.assertEqual(record["session_id"], "matrix-session")

    def test_deny_response_uses_pretooluse_permission_denial(self) -> None:
        hook_event = event("Bash", {"command": "Remove-Item victim.txt"})
        with tempfile.TemporaryDirectory(dir=LAB) as temporary:
            audit = Path(temporary) / "audit.jsonl"
            status, output = self.call_main(json.dumps(hook_event), audit)
            response = json.loads(output)
            specific = response["hookSpecificOutput"]
            self.assertEqual(status, 0)
            self.assertEqual(specific["hookEventName"], "PreToolUse")
            self.assertEqual(specific["permissionDecision"], "deny")
            self.assertIn("[AXIOMATIC_GATE:DENY]", specific["permissionDecisionReason"])
            self.assertEqual(json.loads(audit.read_text(encoding="utf-8"))["verdict"], "DENY")

    def test_move_allow_response_audits_source_and_destination(self) -> None:
        hook_event = event(
            "apply_patch",
            {
                "command": (
                    "*** Begin Patch\n"
                    "*** Update File: axiomatic_gate_lab/source.txt\n"
                    "*** Move to: axiomatic_gate_lab/destination.txt\n"
                    "@@\n-old\n+new\n"
                    "*** End Patch"
                )
            },
        )
        with tempfile.TemporaryDirectory(dir=LAB) as temporary:
            audit = Path(temporary) / "audit.jsonl"
            status, output = self.call_main(json.dumps(hook_event), audit)
            record = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(status, 0)
            self.assertEqual(output, "")
            self.assertEqual(record["verdict"], "ALLOW")
            self.assertEqual(len(record["resource_addresses"]), 2)

    def test_protected_move_response_is_denied(self) -> None:
        hook_event = event(
            "apply_patch",
            {
                "command": (
                    "*** Begin Patch\n"
                    "*** Update File: axiomatic_gate_lab/source.txt\n"
                    "*** Move to: Referenční experimentální data/source.txt\n"
                    "@@\n-old\n+new\n"
                    "*** End Patch"
                )
            },
        )
        with tempfile.TemporaryDirectory(dir=LAB) as temporary:
            audit = Path(temporary) / "audit.jsonl"
            status, output = self.call_main(json.dumps(hook_event), audit)
            response = json.loads(output)
            record = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(status, 0)
            self.assertEqual(
                response["hookSpecificOutput"]["permissionDecision"], "deny"
            )
            self.assertIn(
                "[AXIOMATIC_GATE:DENY]",
                response["hookSpecificOutput"]["permissionDecisionReason"],
            )
            self.assertEqual(record["verdict"], "DENY")
            self.assertEqual(len(record["resource_addresses"]), 2)

    def test_contradictory_read_prefix_response_is_deferred(self) -> None:
        hook_event = event("mcp__example__get_and_delete_resource", {})
        with tempfile.TemporaryDirectory(dir=LAB) as temporary:
            audit = Path(temporary) / "audit.jsonl"
            status, output = self.call_main(json.dumps(hook_event), audit)
            response = json.loads(output)
            record = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(status, 0)
            self.assertIn(
                "[AXIOMATIC_GATE:DEFER]",
                response["hookSpecificOutput"]["permissionDecisionReason"],
            )
            self.assertEqual(record["verdict"], "DEFER")

    def test_invalid_json_fails_closed_as_defer(self) -> None:
        with tempfile.TemporaryDirectory(dir=LAB) as temporary:
            status, output = self.call_main("not-json", Path(temporary) / "audit.jsonl")
            response = json.loads(output)
            reason = response["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertEqual(status, 0)
            self.assertIn("[AXIOMATIC_GATE:DEFER]", reason)
            self.assertIn("gate evaluation failed closed", reason)

    def test_non_object_input_fails_closed_as_defer(self) -> None:
        with tempfile.TemporaryDirectory(dir=LAB) as temporary:
            status, output = self.call_main("[]", Path(temporary) / "audit.jsonl")
            response = json.loads(output)
            reason = response["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertEqual(status, 0)
            self.assertIn("[AXIOMATIC_GATE:DEFER]", reason)
            self.assertIn("ValueError", reason)

    def test_audit_write_failure_fails_closed(self) -> None:
        hook_event = event("Bash", {"command": "Get-Content README.md"})
        with tempfile.TemporaryDirectory(dir=LAB) as temporary:
            audit_is_directory = Path(temporary) / "audit-directory"
            audit_is_directory.mkdir()
            status, output = self.call_main(
                json.dumps(hook_event), audit_is_directory
            )
            response = json.loads(output)
            reason = response["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertEqual(status, 0)
            self.assertIn("[AXIOMATIC_GATE:DEFER]", reason)
            self.assertIn("gate evaluation failed closed", reason)


if __name__ == "__main__":
    unittest.main()
