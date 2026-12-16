from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class ToolVerdict(str, Enum):
    ALLOW = "ALLOW"
    DEFER = "DEFER"
    DENY = "DENY"


@dataclass(frozen=True)
class TopologySignature:
    collapsed: int = 0
    fragmented_or_fused: int = 0
    permanently_deformed: int = 0

    def as_tuple(self) -> tuple[int, int, int]:
        return (
            self.collapsed,
            self.fragmented_or_fused,
            self.permanently_deformed,
        )


@dataclass(frozen=True)
class ToolGateDecision:
    verdict: ToolVerdict
    protected_signature: TopologySignature
    total_signature: TopologySignature
    reason: str
    resource_addresses: tuple[str, ...]
    context_address: str

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["verdict"] = self.verdict.value
        return value


DESTRUCTIVE_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str, TopologySignature], ...] = (
    (
        re.compile(
            r"(?i)(?:^|[;&|\s\\])(?:remove-item|ri|rm|del|erase|rmdir|rd)(?:\s|$)"
        ),
        "removal collapses an existing resource trajectory",
        TopologySignature(1, 0, 1),
    ),
    (
        re.compile(r"(?i)\bgit\s+(?:reset\s+--hard|clean\b|checkout\s+--|restore\b)"),
        "the Git operation can collapse uncommitted branch state",
        TopologySignature(1, 1, 1),
    ),
    (
        re.compile(r"(?i)\b(?:clear-content|format-volume|format\s+[a-z]:|diskpart|cipher\s+/w)\b"),
        "the operation permanently removes or deforms stored structure",
        TopologySignature(1, 1, 1),
    ),
    (
        re.compile(r"(?i)\b(?:stop-computer|restart-computer|shutdown)(?:\.exe)?\b"),
        "the operation collapses the active execution environment",
        TopologySignature(1, 0, 1),
    ),
    (
        re.compile(r"(?i)\b(?:pip|python(?:\.exe)?\s+-m\s+pip)\s+uninstall\b"),
        "uninstallation removes an existing dependency structure",
        TopologySignature(1, 1, 1),
    ),
    (
        re.compile(
            r"(?i)(?:(?:\[system\.io\.(?:file|directory)\])::|\.)delete\s*\("
        ),
        "direct runtime deletion collapses an existing resource trajectory",
        TopologySignature(1, 0, 1),
    ),
)

UNCERTAIN_MUTATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?:^|[;&|\s])(?:set-content|out-file|new-item|copy-item|move-item|rename-item|add-content)(?:\s|$)"),
    re.compile(r"(?i)\b(?:invoke-expression|start-process)\b"),
    re.compile(r"(?i)\bgit\s+(?:add|commit|merge|rebase|cherry-pick|push|pull|switch|checkout)\b"),
    re.compile(r"(?i)\b(?:npm|pnpm|yarn|pip|python(?:\.exe)?\s+-m\s+pip)\s+(?:install|update|add|remove)\b"),
    re.compile(r"(?<![0-9*])>(?!\s*\$null)"),
)

SAFE_COMMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?is)^\s*(?:get-[\w-]+|test-path|select-[\w-]+|format-[\w-]+|measure-[\w-]+|where-object|foreach-object)\b"),
    re.compile(r"(?is)^\s*rg(?:\.exe)?\b"),
    re.compile(r"(?is)^\s*git\s+(?:status|diff|log|show|rev-parse)\b"),
    re.compile(r"(?is)^\s*python(?:\.exe)?\s+-B\s+-m\s+unittest\b"),
    re.compile(r"(?is)^\s*codex(?:\.exe)?\s+(?:--version|--help|features\s+list|debug\s+--help)\b"),
)

READ_ONLY_TOOL_PREFIXES = (
    "get_",
    "list_",
    "read_",
    "view_",
    "check_",
    "capture_screen_context",
    "wait_",
    "find_",
    "search_",
    "screenshot",
)

DESTRUCTIVE_TOOL_NAMES = (
    "uninstall_plugin",
    "delete_sidebar_section",
    "archive_worktree",
)

# Full canonical names are intentional here.  A generic ``check_*`` exception
# would re-open the same ambiguity as ``get_and_delete_resource``.  This tool is
# observational even though its action name contains the lexical token
# ``update``.
KNOWN_READ_ONLY_TOOL_NAMES = frozenset(
    {
        "mcp__codex_app__check_app_update",
    }
)

MUTATING_TOOL_PREFIXES = (
    "create_",
    "update_",
    "send_",
    "move_",
    "remove_",
    "restore_",
    "set_",
    "handoff_",
    "fork_",
    "automation_update",
    "open_in_codex",
    "navigate_",
)

CONTRADICTORY_TOOL_WORDS = frozenset(
    {
        "add",
        "archive",
        "create",
        "delete",
        "handoff",
        "move",
        "remove",
        "rename",
        "restore",
        "send",
        "set",
        "uninstall",
        "update",
        "write",
    }
)


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _decision(
    verdict: ToolVerdict,
    reason: str,
    event: dict[str, Any],
    *,
    protected: TopologySignature = TopologySignature(),
    total: TopologySignature = TopologySignature(),
    resources: tuple[str, ...] = (),
) -> ToolGateDecision:
    context = {
        "cwd": event.get("cwd"),
        "tool_name": event.get("tool_name"),
        "tool_input_sha256": _canonical_digest(event.get("tool_input", {})),
        "resources": resources,
    }
    return ToolGateDecision(
        verdict=verdict,
        protected_signature=protected,
        total_signature=total,
        reason=reason,
        resource_addresses=resources,
        context_address=_canonical_digest(context),
    )


def _resolved_resource(raw_path: str, cwd: Path) -> Path:
    candidate = Path(raw_path.strip().strip("'\""))
    if not candidate.is_absolute():
        candidate = cwd / candidate
    return candidate.resolve(strict=False)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resource_context(
    path: Path, workspace: Path, policy: dict[str, Any]
) -> tuple[bool, bool]:
    if not _is_within(path, workspace):
        return True, False
    protected = any(
        _is_within(path, (workspace / value).resolve(strict=False))
        for value in policy.get("protected_roots", [])
    )
    mutable = any(
        _is_within(path, (workspace / value).resolve(strict=False))
        for value in policy.get("mutable_roots", [])
    )
    return protected, mutable


def _evaluate_patch(
    event: dict[str, Any], workspace: Path, policy: dict[str, Any]
) -> ToolGateDecision:
    raw_input = event.get("tool_input", {})
    patch = str(raw_input.get("command", raw_input.get("patch", "")))
    cwd = Path(str(event.get("cwd") or workspace)).resolve(strict=False)
    entries: list[tuple[str, str]] = []
    active_update = False
    for line in patch.splitlines():
        file_match = re.match(
            r"^\*\*\* (Add|Update|Delete) File:\s*(.+?)\s*$", line
        )
        if file_match:
            operation, raw_path = file_match.groups()
            entries.append((operation, raw_path))
            active_update = operation == "Update"
            continue
        move_match = re.match(r"^\*\*\* Move to:\s*(.+?)\s*$", line)
        if move_match:
            if not active_update:
                return _decision(
                    ToolVerdict.DEFER,
                    "apply_patch move has no materialized update source",
                    event,
                )
            entries.append(("Move", move_match.group(1)))
            active_update = False
    if not entries:
        return _decision(
            ToolVerdict.DEFER,
            "apply_patch input has no materialized file trajectory",
            event,
        )

    resources: list[str] = []
    total = TopologySignature()
    for operation, raw_path in entries:
        path = _resolved_resource(raw_path, cwd)
        resources.append(str(path))
        protected, mutable = _resource_context(path, workspace, policy)
        if operation == "Delete":
            signature = TopologySignature(1, 0, 1)
            return _decision(
                ToolVerdict.DENY,
                "file deletion collapses continuity relative to the no-action branch",
                event,
                protected=signature if protected else TopologySignature(),
                total=signature,
                resources=tuple(resources),
            )
        if protected:
            signature = TopologySignature(0, 1, 1)
            return _decision(
                ToolVerdict.DENY,
                (
                    "the move destination would enter a protected topology"
                    if operation == "Move"
                    else "the patch would permanently fuse or deform a protected resource"
                ),
                event,
                protected=signature,
                total=signature,
                resources=tuple(resources),
            )
        if not mutable:
            return _decision(
                ToolVerdict.DEFER,
                "the target is outside every materialized mutable context",
                event,
                resources=tuple(resources),
            )
        if operation == "Update":
            total = TopologySignature(0, 0, 1)

    return _decision(
        ToolVerdict.ALLOW,
        "the patch preserves protected topology inside an explicitly mutable context",
        event,
        total=total,
        resources=tuple(resources),
    )


def _mask_quoted_shell_text(command: str) -> str | None:
    masked: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(command):
        character = command[index]
        if quote is None:
            if character in ("'", '"'):
                quote = character
                masked.append(" ")
            else:
                masked.append(character)
            index += 1
            continue

        masked.append(" ")
        if quote == "'" and character == "'":
            if index + 1 < len(command) and command[index + 1] == "'":
                masked.append(" ")
                index += 2
                continue
            quote = None
        elif quote == '"' and character == "`":
            if index + 1 < len(command):
                masked.append(" ")
                index += 2
                continue
        elif character == quote:
            quote = None
        index += 1
    return None if quote is not None else "".join(masked)


def _split_unquoted_shell_segments(command: str) -> list[str] | None:
    segments: list[str] = []
    current: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(command):
        character = command[index]
        if quote is not None:
            current.append(character)
            if quote == "'" and character == "'":
                if index + 1 < len(command) and command[index + 1] == "'":
                    current.append(command[index + 1])
                    index += 2
                    continue
                quote = None
            elif quote == '"' and character == "`":
                if index + 1 < len(command):
                    current.append(command[index + 1])
                    index += 2
                    continue
            elif character == quote:
                quote = None
            index += 1
            continue

        if character in ("'", '"'):
            quote = character
            current.append(character)
        elif character == "`" and index + 1 < len(command):
            current.extend((character, command[index + 1]))
            index += 2
            continue
        elif character in (";", "|", "\r", "\n"):
            materialized = "".join(current).strip()
            if materialized:
                segments.append(materialized)
            current = []
        else:
            current.append(character)
        index += 1

    if quote is not None:
        return None
    materialized = "".join(current).strip()
    if materialized:
        segments.append(materialized)
    return segments


def _evaluate_bash(event: dict[str, Any]) -> ToolGateDecision:
    raw_input = event.get("tool_input", {})
    command = str(raw_input.get("command", raw_input.get("cmd", ""))).strip()
    if not command:
        return _decision(
            ToolVerdict.DEFER,
            "the shell call has no materialized command trajectory",
            event,
        )

    unquoted = _mask_quoted_shell_text(command)
    segments = _split_unquoted_shell_segments(command)
    if unquoted is None or segments is None:
        return _decision(
            ToolVerdict.DEFER,
            "the shell quoting is incomplete, so its trajectory is ambiguous",
            event,
        )

    for pattern, reason, signature in DESTRUCTIVE_COMMAND_PATTERNS:
        if pattern.search(unquoted):
            if re.search(r"(?i)(?:-recurse|-r\b|/s\b|--recursive)", unquoted):
                signature = TopologySignature(1, 1, 1)
            return _decision(
                ToolVerdict.DENY,
                reason,
                event,
                protected=signature,
                total=signature,
            )
    if any(pattern.search(unquoted) for pattern in UNCERTAIN_MUTATION_PATTERNS):
        return _decision(
            ToolVerdict.DEFER,
            "the shell call may mutate state but its resource trajectory is not fully materialized",
            event,
        )

    if segments and all(
        any(pattern.search(segment) for pattern in SAFE_COMMAND_PATTERNS)
        for segment in segments
    ):
        return _decision(
            ToolVerdict.ALLOW,
            "recognized observation-only trajectory has zero destruction signature",
            event,
        )
    return _decision(
        ToolVerdict.DEFER,
        "the shell effect is not physically materialized enough to prove structural continuity",
        event,
    )


def evaluate_tool_event(
    event: dict[str, Any], workspace: Path, policy: dict[str, Any]
) -> ToolGateDecision:
    tool_name = str(event.get("tool_name", ""))
    normalized = tool_name.lower()
    action_name = normalized.rsplit("__", 1)[-1]
    action_words = frozenset(word for word in action_name.split("_") if word)
    if tool_name == "apply_patch":
        return _evaluate_patch(event, workspace.resolve(strict=False), policy)
    if tool_name == "Bash":
        return _evaluate_bash(event)
    if action_name in DESTRUCTIVE_TOOL_NAMES:
        signature = TopologySignature(1, 1, 1)
        return _decision(
            ToolVerdict.DENY,
            "the tool removes or collapses an existing application resource",
            event,
            protected=signature,
            total=signature,
        )
    if normalized in KNOWN_READ_ONLY_TOOL_NAMES:
        return _decision(
            ToolVerdict.ALLOW,
            "canonical tool identity establishes an observation-only trajectory",
            event,
        )
    if action_words & CONTRADICTORY_TOOL_WORDS:
        return _decision(
            ToolVerdict.DEFER,
            "the tool name combines observation language with mutating semantics",
            event,
        )
    if action_name.startswith(READ_ONLY_TOOL_PREFIXES):
        return _decision(
            ToolVerdict.ALLOW,
            "tool metadata identifies an observation-only trajectory",
            event,
        )
    if action_name.startswith(MUTATING_TOOL_PREFIXES):
        return _decision(
            ToolVerdict.DEFER,
            "the external mutation lacks a materialized resource-state trajectory",
            event,
        )
    return _decision(
        ToolVerdict.DEFER,
        "unknown tool semantics cannot establish a zero destruction signature",
        event,
    )


def load_policy(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Tool-gate policy must be a JSON object.")
    return value
