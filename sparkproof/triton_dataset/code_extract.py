"""Canonical fenced-code extraction.

Shared by the validator (which hashes the extracted code into the attested
``code_sha256``), the generation/repair path, and decontamination/novelty, so
the attested code and the inspected code can never diverge from three copies of
the same regex drifting apart.
"""

from __future__ import annotations

import re

_FENCE_PATTERNS = (r"```python\n(.*?)```", r"```\n(.*?)```")


def extract_fenced_python(response: str) -> str:
    """Concatenated ```python (or bare ```) fenced blocks, or the response verbatim."""
    for pattern in _FENCE_PATTERNS:
        matches = re.findall(pattern, response, re.DOTALL)
        if matches:
            return "\n\n".join(matches)
    return response
