"""Golden regression for the tamper-evident leaf hashes.

The sparkproof-1 and sparkproof-2 leaf hashes share a teacher-provenance payload
(`_teacher_leaf_payload`). These pinned hex digests catch any accidental change to
the committed field set or its serialization — a change here silently alters the
Merkle root of every published bundle.
"""

from __future__ import annotations

from sparkproof.hashing import (
    _teacher_leaf_payload,
    sample_leaf_hash,
    verified_sample_leaf_hash,
)

RECORD = {
    "prompt": "p",
    "response": "r",
    "provider": "anthropic",
    "model": "claude-fable-5",
    "system": None,
    "reasoning": "why",
    "gateway": "openrouter",
    "api_base": "https://openrouter.ai/api/v1",
    "request_url": "https://openrouter.ai/api/v1/chat/completions",
    "gateway_model": "anthropic/claude-fable-5",
    "request_sha256": "a" * 64,
    "response_sha256": "b" * 64,
    "sparkproof_validation": {
        "passed": True,
        "triton_version": "3.7.1",
        "code_sha256": "c" * 64,
        "stages": ["syntax", "compile_execute"],
        "benchmark": {"normalized_speedup": 1.5},
    },
}

# Digests captured from the pre-refactor implementation on main.
GOLDEN_SAMPLE = "bfe6d17b8fab3ecdac56aec11cdb184c2ceec48f4201fef78cf6a7da4ac6ae01"
GOLDEN_VERIFIED = "e890a1bef735d8a417e48735e8b512409bde563b61168cb457c5d82a29640862"


def test_sample_leaf_hash_is_stable():
    assert sample_leaf_hash(RECORD) == GOLDEN_SAMPLE


def test_verified_sample_leaf_hash_is_stable():
    assert verified_sample_leaf_hash(RECORD) == GOLDEN_VERIFIED


def test_verified_extends_the_shared_teacher_payload():
    """The two versions must commit the identical teacher-provenance field set."""
    payload = _teacher_leaf_payload(RECORD)
    assert "sparkproof_validation" not in payload
    assert set(payload) == {
        "prompt",
        "response",
        "provider",
        "model",
        "system",
        "reasoning",
        "gateway",
        "api_base",
        "request_url",
        "gateway_model",
        "openrouter_model",
        "request_sha256",
        "response_sha256",
    }
