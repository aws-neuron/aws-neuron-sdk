"""Signature and attribute-value rendering for the NKI API reference.

The vended stubs keep ``@dataclass`` for its options, but the reference does
not document the constructor it generates. And autodoc renders an attribute
whose value is an enum member as the member's raw value (``'auto'``), which is
right on the enum's own page but drops the enum everywhere else.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
from typing import Any

from sphinx.domains.python import PyAttribute


def hide_dataclass_signature(
    app: Any,
    what: str,
    name: str,
    obj: Any,
    options: Any,
    signature: str | None,
    return_annotation: str | None,
) -> tuple[str, None] | None:
    """``autodoc-process-signature`` handler that blanks a dataclass's
    signature. Returns ``None`` for anything else, so later handlers run."""
    if what == "class" and dataclasses.is_dataclass(obj):
        return "", None

    return None


def enum_member_reference(parent: Any, value: Any) -> str | None:
    """Return ``Enum.MEMBER`` for an enum member that ``parent`` holds as an
    attribute value, or ``None`` when ``value`` is not an enum member or
    ``parent`` is the member's own enum."""
    if not isinstance(value, enum.Enum) or isinstance(parent, enum.EnumMeta):
        return None

    return f"{type(value).__name__}.{value.name}"


class NkiPyAttribute(PyAttribute):
    """``py:attribute`` that shows an enum member value as ``Enum.MEMBER``."""

    def run(self) -> list[Any]:
        self._show_enum_member_value()

        return super().run()

    def _show_enum_member_value(self) -> None:
        """Replace an enum member's raw ``:value:`` with ``Enum.MEMBER``."""
        if "value" not in self.options:
            return

        reference = self._enum_member_reference()
        if reference is not None:
            self.options["value"] = reference

    def _enum_member_reference(self) -> str | None:
        """Resolve the documented attribute and return ``Enum.MEMBER`` for an
        enum member value, else ``None``.

        The override applies to every ``py:attribute`` in the Neuron SDK docs
        build, so only attributes of importable ``nki`` modules are resolved.
        """
        module_name = self.options.get("module") or self.env.ref_context.get(
            "py:module"
        )
        if not module_name or module_name.partition(".")[0] != "nki":
            return None

        name_parts = self.arguments[0].split(".")
        class_name = self.env.ref_context.get("py:class")
        candidate_paths = []
        if class_name:
            candidate_paths.append(class_name.split(".") + name_parts)

        candidate_paths.append(name_parts)

        try:
            module = importlib.import_module(module_name)
        except ImportError:
            return None

        for path in candidate_paths:
            parent = module
            try:
                for part in path[:-1]:
                    parent = getattr(parent, part)
                value = getattr(parent, path[-1])
            except AttributeError:
                continue

            return enum_member_reference(parent, value)

        return None


def setup(app: Any) -> None:
    """Register the handlers. Called from ``nki_directives.setup``, which both
    this repository's and the Neuron SDK's docs builds load."""
    app.connect("autodoc-process-signature", hide_dataclass_signature)
    app.add_directive_to_domain("py", "attribute", NkiPyAttribute, override=True)
