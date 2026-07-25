"""Golden test: one canonical fenced-code extractor, all entrypoints agree.

Guards the invariant that the attested ``code_sha256`` (validator) and the
decontamination / novelty view of a response are extracted identically — if any
copy of the extractor drifted, attested code and inspected code could differ.
"""

from __future__ import annotations

import pytest

from sparkproof.triton.validator import TritonKernelValidator
from sparkproof.triton_dataset.code_extract import extract_fenced_python
from sparkproof.triton_dataset.decontaminate import extract_python_from_response
from sparkproof.triton_dataset.multi_candidate import extract_code

CASES = [
    "```python\nimport triton\nx = 1\n```",
    "prose before\n```python\nkernel()\n```\nprose after",
    "```\nbare fence\n```",
    "```python\nblock one\n```\nmiddle\n```python\nblock two\n```",
    "no fence at all, return verbatim",
    "",
    "```python\nonly opening fence without close",
]


@pytest.mark.parametrize("response", CASES)
def test_all_extractors_agree(response):
    expected = extract_fenced_python(response)
    assert extract_code(response) == expected
    assert extract_python_from_response(response) == expected
    # validator.extract_code does not use self; call unbound to avoid GPU init.
    assert TritonKernelValidator.extract_code(None, response) == expected


def test_extract_fenced_python_behavior():
    assert extract_fenced_python("```python\na\n```") == "a\n"
    assert extract_fenced_python("```\nb\n```") == "b\n"
    assert extract_fenced_python("```python\na\n```\n```python\nb\n```") == "a\n\n\nb\n"
    assert extract_fenced_python("plain text") == "plain text"
