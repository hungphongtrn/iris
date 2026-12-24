"""Manifest diffing and deterministic `<runtime-update>` rendering.

The announced manifest is the capability snapshot the model already knows about.
Before every LLM call the loop diffs the registry's current manifest against it and,
when something changed, appends one `runtime.update` record. Rendering is pure and
deterministic: identical manifests always produce identical text, which keeps the
append-only delta stable across replays and language ports.
"""

from collections.abc import Mapping

from iris.core.canonical import canonical_json
from iris.core.types import Manifest, ManifestDiff, SkillSpec, ToolSpec


def _escape(value: str) -> str:
    """Escape a string for use inside an XML attribute.

    Control characters are escaped too: XML attribute-value normalization would
    otherwise turn a newline in an untrusted name into formatting the model reads
    as structure.
    """
    escaped = (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )
    return "".join(char if char >= " " and char != "" else f"&#{ord(char)};" for char in escaped)


def _tool_map(manifest: Manifest) -> dict[str, ToolSpec]:
    """Index a manifest's tools by name."""
    return {tool.name: tool for tool in manifest.tools}


def _skill_map(manifest: Manifest) -> dict[str, SkillSpec]:
    """Index a manifest's skills by name."""
    return {skill.name: skill for skill in manifest.skills}


def _names(items: list[str]) -> str:
    """Render a sorted, comma-separated, attribute-escaped name list.

    Names are escaped even though ToolSpec/SkillSpec validate them to a safe
    identifier: manifests read back from older journals may predate that check and
    must never be able to break out of the `<runtime-update>` framing.
    """
    return ",".join(_escape(name) for name in sorted(items))


def diff_manifest(announced: Manifest | None, current: Manifest) -> ManifestDiff:
    """Compute the added/removed/changed tool and skill names between two manifests.

    Specs are compared by name and canonical JSON equality, so a changed
    description, policy or schema counts as `changed`. `None` means nothing has
    been announced yet (every current entry is `added`).

    Args:
        announced: Manifest the model already knows about, or None.
        current: Manifest the registry reports now.

    Returns:
        ManifestDiff with sorted name lists.

    SPEC §5.3 Step A.
    """
    old = announced if announced is not None else Manifest()
    old_tools, new_tools = _tool_map(old), _tool_map(current)
    old_skills, new_skills = _skill_map(old), _skill_map(current)

    def _diff(
        old_items: Mapping[str, object], new_items: Mapping[str, object]
    ) -> tuple[list[str], list[str], list[str]]:
        added = sorted(new_items.keys() - old_items.keys())
        removed = sorted(old_items.keys() - new_items.keys())
        changed = sorted(
            name
            for name in new_items.keys() & old_items.keys()
            if canonical_json(new_items[name]) != canonical_json(old_items[name])
        )
        return added, removed, changed

    added_tools, removed_tools, changed_tools = _diff(old_tools, new_tools)
    added_skills, removed_skills, changed_skills = _diff(old_skills, new_skills)
    return ManifestDiff(
        added_tools=added_tools,
        removed_tools=removed_tools,
        changed_tools=changed_tools,
        added_skills=added_skills,
        removed_skills=removed_skills,
        changed_skills=changed_skills,
    )


def render_runtime_update(diff: ManifestDiff, current: Manifest) -> str:
    """Render a deterministic `<runtime-update>` delta block for a manifest diff.

    Added and changed entries get a one-line description; removed names are only
    listed. The block is appended as a `role="user"` delta message and never mutates
    the frozen system prompt.

    Args:
        diff: Diff produced by :func:`diff_manifest`.
        current: Current manifest (source of descriptions for added/changed items).

    Returns:
        The rendered block, or an empty string when the diff is empty.

    SPEC §5.3 Step A, §2.8.
    """
    if diff.is_empty():
        return ""
    tools = _tool_map(current)
    skills = _skill_map(current)
    lines = ["<runtime-update>"]
    lines.append(
        f'  <tools added="{_names(diff.added_tools)}"'
        f' removed="{_names(diff.removed_tools)}"'
        f' changed="{_names(diff.changed_tools)}"/>'
    )
    lines.append(
        f'  <skills added="{_names(diff.added_skills)}"'
        f' removed="{_names(diff.removed_skills)}"'
        f' changed="{_names(diff.changed_skills)}"/>'
    )
    for name in sorted(set(diff.added_tools) | set(diff.changed_tools)):
        tool = tools[name]
        lines.append(
            f'  <tool name="{_escape(tool.name)}" description="{_escape(tool.description)}"/>'
        )
    for name in sorted(set(diff.added_skills) | set(diff.changed_skills)):
        skill = skills[name]
        lines.append(
            f'  <skill name="{_escape(skill.name)}" description="{_escape(skill.description)}"/>'
        )
    lines.append("</runtime-update>")
    return "\n".join(lines)
