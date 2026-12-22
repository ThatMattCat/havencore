"""Bounded YAML input and diagnostics that never echo supplied keys or values."""

import re
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, ValidationError

MAX_BYTES = 256 * 1024
Model = TypeVar("Model", bound=BaseModel)


class SettingsError(ValueError):
    """Safe diagnostic for the operator."""


class _Loader(yaml.SafeLoader):
    """Only simple data trees. No explicit tags, aliases, merges or duplicate keys."""

    depth = 0
    nodes = 0

    def compose_node(self, parent, index):
        event = self.peek_event()
        if getattr(event, "anchor", None) or getattr(event, "tag", None):
            raise SettingsError("YAML anchors, aliases and tags are unsupported")
        self.depth += 1
        self.nodes += 1
        if self.depth > 24 or self.nodes > 16384:
            raise SettingsError("settings exceed YAML complexity limits")
        node = super().compose_node(parent, index)
        self.depth -= 1
        if isinstance(node, yaml.ScalarNode):
            kind = node.tag.removeprefix("tag:yaml.org,2002:")
            if len(node.value) > 128:
                raise SettingsError("YAML scalar exceeds 128 characters")
            if (
                kind == "bool"
                and node.value not in ("true", "false")
                or kind == "int"
                and not re.fullmatch(r"-?(0|[1-9][0-9]*)", node.value)
                or kind == "float"
                and ":" in node.value
                or kind not in ("str", "null", "int", "float", "bool")
            ):
                raise SettingsError("unsupported YAML scalar")
        return node

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            if key_node.tag != "tag:yaml.org,2002:str":
                raise SettingsError("expected plain string field names")
            key = self.construct_object(key_node)
            if key in result:
                raise SettingsError("duplicate field")
            result[key] = self.construct_object(value_node)
        return result


def validate_document(model: type[Model], data: object) -> Model:
    """Report only schema locations, omitting the offending key on extra fields."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_context=False)[0]
        loc = error["loc"]
        reason = error["type"]
        if reason == "extra_forbidden":
            loc = loc[:-1]
        # Only the typed schema contributes names. Never include mapping keys.
        path = ".".join(map(str, loc)) or "document"
        raise SettingsError(f"{path} ({reason})") from None


def load(model: type[Model], path: Path) -> Model:
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise SettingsError("file exceeds 256 KiB")
    try:
        data = yaml.load(raw.decode("utf-8"), Loader=_Loader)
    except SettingsError:
        raise
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        raise SettingsError("invalid UTF-8 YAML document") from None
    return validate_document(model, data)
