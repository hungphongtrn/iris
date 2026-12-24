"""Manifest diffing and <runtime-update> rendering."""

from iris.core.manifest import diff_manifest, render_runtime_update
from iris.core.types import Manifest, SkillSpec, ToolPolicy, ToolSpec


def _manifest(*tools: ToolSpec, skills: tuple[SkillSpec, ...] = ()) -> Manifest:
    return Manifest(tools=list(tools), skills=list(skills))


def test_none_announced_means_everything_is_added() -> None:
    current = _manifest(
        ToolSpec(name="b"),
        ToolSpec(name="a"),
        skills=(SkillSpec(name="s1"),),
    )
    diff = diff_manifest(None, current)
    assert diff.added_tools == ["a", "b"]
    assert diff.added_skills == ["s1"]
    assert diff.removed_tools == []
    assert not diff.is_empty()


def test_added_removed_changed_by_canonical_equality() -> None:
    old = _manifest(
        ToolSpec(name="same", description="x"),
        ToolSpec(name="changed", description="old"),
        ToolSpec(name="removed"),
        skills=(SkillSpec(name="skill", content="v1"),),
    )
    new = _manifest(
        ToolSpec(name="same", description="x"),
        ToolSpec(name="changed", description="new"),
        ToolSpec(name="added"),
        skills=(SkillSpec(name="skill", content="v2"),),
    )
    diff = diff_manifest(old, new)
    assert diff.added_tools == ["added"]
    assert diff.removed_tools == ["removed"]
    assert diff.changed_tools == ["changed"]
    assert diff.changed_skills == ["skill"]
    assert diff.added_skills == []
    assert diff.removed_skills == []


def test_policy_change_counts_as_changed() -> None:
    old = _manifest(ToolSpec(name="t", policy=ToolPolicy(replay="safe")))
    new = _manifest(ToolSpec(name="t", policy=ToolPolicy(replay="unsafe")))
    assert diff_manifest(old, new).changed_tools == ["t"]


def test_identical_manifests_produce_empty_diff() -> None:
    manifest = _manifest(ToolSpec(name="t"), skills=(SkillSpec(name="s"),))
    diff = diff_manifest(manifest, manifest)
    assert diff.is_empty()
    assert render_runtime_update(diff, manifest) == ""


def test_render_is_deterministic_and_lists_descriptions() -> None:
    current = _manifest(
        ToolSpec(name="b.tool", description='B <desc> "quoted"'),
        ToolSpec(name="a.tool", description="A"),
        skills=(SkillSpec(name="guide", description="how to"),),
    )
    diff = diff_manifest(None, current)
    first = render_runtime_update(diff, current)
    assert first == render_runtime_update(diff, current)
    assert first.startswith("<runtime-update>")
    assert first.endswith("</runtime-update>")
    assert 'added="a.tool,b.tool"' in first
    assert 'added="guide"' in first
    assert 'name="a.tool"' in first
    assert "B &lt;desc&gt; &quot;quoted&quot;" in first
    # sorted by name regardless of manifest order
    assert first.index('name="a.tool"') < first.index('name="b.tool"')


def test_render_removed_names_only() -> None:
    old = _manifest(ToolSpec(name="gone"), skills=(SkillSpec(name="old_skill"),))
    diff = diff_manifest(old, Manifest())
    rendered = render_runtime_update(diff, Manifest())
    assert 'removed="gone"' in rendered
    assert 'removed="old_skill"' in rendered
    assert "<tool " not in rendered
