"""Skill loader — reads SKILL.md files from the skills directory at startup and
makes them available to the agent via `load_skill`."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Skill:
    name: str
    description: str
    body: str


class SkillLoader:
    """Scans `skills_dir` for SKILL.md files and exposes them by name.

    Each SKILL.md may start with a YAML front-matter block:

        ---
        name: skill_name
        description: one-liner
        ---
        (body)

    If no front-matter, the parent directory name is used as the skill name.
    """

    def __init__(self, skills_dir: Path) -> None:
        self._skills: dict[str, Skill] = {}
        if not skills_dir.exists():
            logger.warning("Skills directory does not exist: %s", skills_dir)
            return
        for path in sorted(skills_dir.rglob("SKILL.md")):
            try:
                self._load_file(path)
            except Exception:
                logger.exception("Failed to load skill from %s", path)

    def _load_file(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        match = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
        meta: dict[str, str] = {}
        body = text
        if match:
            for line in match.group(1).strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = match.group(2).strip()
        name = meta.get("name", path.parent.name)
        description = meta.get("description", "")
        self._skills[name] = Skill(name=name, description=description, body=body)
        logger.info("Loaded skill: %s", name)

    def list_descriptions(self) -> str:
        if not self._skills:
            return "(no skills available)"
        lines = [f"  - {s.name}: {s.description}" for s in self._skills.values()]
        return "\n".join(lines)

    def load(self, name: str) -> str:
        skill = self._skills.get(name)
        if skill is None:
            available = ", ".join(self._skills.keys()) or "(none)"
            return f"Error: unknown skill '{name}'. Available skills: {available}"
        return f"<skill name=\"{skill.name}\">\n{skill.body}\n</skill>"

    def get_description(self, name: str) -> str | None:
        skill = self._skills.get(name)
        return skill.description if skill else None

    @property
    def names(self) -> list[str]:
        return list(self._skills.keys())
