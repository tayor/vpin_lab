"""Pydantic compatibility helpers.

The upstream project targets Pydantic v2 APIs such as ``field_validator`` and
``model_validator``. The execution environment for these exercises can ship
with Pydantic v1.

This module provides a small shim so the rest of the codebase can be imported
and tested under either major version.

Only the subset of Pydantic functionality used by this project is wrapped
here. The goal is to preserve validator intent (e.g. "before" vs "after")
without taking a hard dependency on a specific Pydantic major version.
"""

from __future__ import annotations

from typing import Any, Callable

try:
    # Pydantic v2
    from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator  # noqa: F401
    from pydantic import root_validator  # noqa: F401 – kept for conditional use in models

    PYDANTIC_V2 = True
except ImportError:  # pragma: no cover
    # Pydantic v1 fallback
    from pydantic import root_validator as _root_validator
    from pydantic import validator as _validator

    PYDANTIC_V2 = False

    # v2's ConfigDict is just a typed dict-like configuration container.
    ConfigDict = dict  # type: ignore[assignment]

    # Expose root_validator so models can branch when needed.
    root_validator = _root_validator  # type: ignore[assignment]

    def field_validator(
        *fields: str, mode: str = "after", **kwargs: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """v2 ``field_validator`` shim using v1 ``validator``.

        Args:
            *fields: Field names.
            mode: "before" maps to ``pre=True``; everything else maps to ``pre=False``.
        """

        pre = mode == "before"
        kwargs.pop("mode", None)
        return _validator(*fields, pre=pre, allow_reuse=True, **kwargs)

    def model_validator(
        *, mode: str = "after", **kwargs: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """v2 ``model_validator`` shim using v1 ``root_validator``."""

        pre = mode == "before"
        kwargs.pop("mode", None)
        return _root_validator(pre=pre, allow_reuse=True, **kwargs)