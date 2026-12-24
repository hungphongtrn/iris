"""In-memory ToolRegistry for tests and the conformance runner."""

from iris.core.protocols import ToolHandler
from iris.core.types import Manifest, SkillSpec, ToolSpec


class InMemoryToolRegistry:
    """Mutable registry of tools (spec + handler) and skills."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._tools: dict[str, tuple[ToolSpec, ToolHandler]] = {}
        self._skills: dict[str, SkillSpec] = {}

    def add_tool(self, spec: ToolSpec, handler: ToolHandler) -> None:
        """Register or replace a tool and its handler."""
        self._tools[spec.name] = (spec, handler)

    def remove_tool(self, name: str) -> None:
        """Remove a tool (used to test removed-manifest diffs)."""
        self._tools.pop(name, None)

    def add_skill(self, skill: SkillSpec) -> None:
        """Register or replace a skill."""
        self._skills[skill.name] = skill

    def manifest(self) -> Manifest:
        """Return the current manifest snapshot (tools sorted by name)."""
        return Manifest(
            tools=[self._tools[name][0] for name in sorted(self._tools)],
            skills=[self._skills[name] for name in sorted(self._skills)],
        )

    def get_tool(self, name: str) -> ToolSpec | None:
        """Return a tool spec or None."""
        entry = self._tools.get(name)
        return entry[0] if entry else None

    def get_handler(self, name: str) -> ToolHandler | None:
        """Return a tool handler or None."""
        entry = self._tools.get(name)
        return entry[1] if entry else None

    def search_tools(self, query: str) -> list[ToolSpec]:
        """Substring match on name or description."""
        needle = query.lower()
        return [
            spec
            for spec, _ in self._tools.values()
            if needle in spec.name.lower() or needle in spec.description.lower()
        ]

    def list_skills(self) -> list[SkillSpec]:
        """Return every skill."""
        return [self._skills[name] for name in sorted(self._skills)]

    def get_skill(self, name: str) -> SkillSpec | None:
        """Return a skill or None."""
        return self._skills.get(name)
