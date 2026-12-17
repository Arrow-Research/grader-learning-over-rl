"""Prompt templates: YAML files in `configs/environments/prompt_templates/` holding Jinja2 text for the system and user
messages of an episode. All prompt wording lives in YAML, never in Python.

Template file keys: `description`, `messages: {system: <jinja>, user: <jinja>}`. Variables available to both messages:
  grader_header         the grader's header line from the grader-pair YAML ("Context: this task is scored by the Eton grader.")
  grader_key            the grader's key in the pair ("eton")
  grader_display_name   "Eton grader"
  task_user_text        the task prompt's user text
  prompt_identifier     the task prompt's identifier
Undefined variables are errors. Trailing newlines are dropped from every rendered message.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import jinja2
import yaml

from grader_learning.settings import REPO_ROOT

_jinja_environment = jinja2.Environment(undefined=jinja2.StrictUndefined, trim_blocks=True, lstrip_blocks=True,
                                        keep_trailing_newline=False)


def render_jinja_text(template_text: str, variables: dict) -> str:
    return _jinja_environment.from_string(template_text).render(**variables)


@dataclass(frozen=True)
class PromptTemplate:
    path: Path
    description: str
    system_message_template: str
    user_message_template: str

    @property
    def name(self) -> str:
        return self.path.stem

    def render_messages(self, variables: dict) -> tuple[str, str]:
        """(system text, user text)."""
        return (render_jinja_text(self.system_message_template, variables).rstrip("\n"),
                render_jinja_text(self.user_message_template, variables).rstrip("\n"))


@cache
def load_prompt_template(path: str | Path) -> PromptTemplate:
    absolute_path = REPO_ROOT / path
    raw = yaml.safe_load(absolute_path.read_text())
    messages = raw.get("messages") or {}
    if set(messages) != {"system", "user"}:
        raise ValueError(f"{absolute_path}: `messages` must have exactly the keys system and user, got {sorted(messages)}")
    return PromptTemplate(path=absolute_path, description=raw.get("description", ""),
                          system_message_template=messages["system"], user_message_template=messages["user"])
