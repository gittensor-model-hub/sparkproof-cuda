"""Shared helper for reading teacher token-usage metadata.

Kept in its own leaf module so both ``multi_candidate`` and ``training_cot`` can
import it without an import cycle.
"""

from __future__ import annotations

from typing import Any


def output_token_count(usage: dict[str, Any] | None) -> int:
    """Completion/output token count from a gateway ``usage`` dict (0 if absent).

    Gateways report the generated-token count under ``completion_tokens`` or
    ``output_tokens`` depending on the provider; this coalesces both.
    """
    usage = usage or {}
    return int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
