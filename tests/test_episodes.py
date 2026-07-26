"""Tests for multi-turn SparkProof episodes (fail→critique→fix→optimize)."""

from __future__ import annotations

from sparkproof.generate.gateway_client import GatewayTransientError
from sparkproof.publish.hf_dataset import trajectory_to_messages_record
from sparkproof.teacher_request import generation_config, verify_request_sha256
from sparkproof.triton_dataset.episodes import (
    EPISODE_VERSION,
    episode_to_messages,
    validator_feedback_content,
)
from sparkproof.triton_dataset.multi_candidate import generate_with_repair
from tests.conftest_helpers import gateway_record_from_prompt


PASS_CODE = "```python\nprint('SPARKPROOF_TRITON_PASS')\n```"
FAIL_CODE = "```python\nraise RuntimeError('boom')\n```"
OPT_CODE = "```python\nprint('SPARKPROOF_TRITON_PASS')\n# optimized\n```"


class _SeqValidator:
    def __init__(self, outcomes: list[dict]):
        self.outcomes = list(outcomes)
        self.calls = 0

    def validate_response(self, response, **kwargs):
        idx = min(self.calls, len(self.outcomes) - 1)
        self.calls += 1
        return self.outcomes[idx]


def test_validator_feedback_includes_failure():
    text = validator_feedback_content(
        {"fail_reason": "runtime_error", "stages": {"compile_execute": {"output_tail": "boom"}}}
    )
    assert "FAILED" in text
    assert "runtime_error" in text
    assert "boom" in text


def test_generate_with_repair_records_multi_turn_episode(monkeypatch):
    prompts: list[str] = []

    def fake_generate(*, prompt, provider, max_tokens, temperature, system=None, **kwargs):
        prompts.append(prompt)
        n = len(prompts)
        if n == 1:
            response = FAIL_CODE
        elif n == 2:
            response = PASS_CODE
        else:
            response = OPT_CODE
        return gateway_record_from_prompt(
            gateway="openrouter",
            provider=provider,
            prompt=prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            model="claude-fable-5",
            response=response,
            reasoning="step by step reasoning about tiling and masks for this kernel.",
            metadata={"usage": {"completion_tokens": 10}},
        )

    monkeypatch.setattr(
        "sparkproof.triton_dataset.multi_candidate.generate_via_gateway",
        fake_generate,
    )

    validator = _SeqValidator(
        [
            {"passed": False, "fail_reason": "runtime_error", "stages": {"compile_execute": {"output_tail": "boom"}}},
            {
                "passed": True,
                "stages": {},
                "benchmark": {"correctness_pass_rate": 1.0, "normalized_speedup": 1.0, "composite_score": 0.6},
            },
            {
                "passed": True,
                "stages": {},
                "benchmark": {"correctness_pass_rate": 1.0, "normalized_speedup": 2.7, "composite_score": 0.8},
            },
        ]
    )

    result = generate_with_repair(
        gateway="openrouter",
        api_key="key",
        provider="anthropic",
        prompt="write a fused add kernel",
        system="sys",
        max_tokens=1024,
        temperature=0.7,
        max_repairs=2,
        validator=validator,
        run_benchmark=True,
        record_episode=True,
        enable_optimize=True,
    )
    assert result is not None
    assert result.validation.get("passed") is True
    episode = result.record["metadata"]["episode"]
    assert episode["version"] == EPISODE_VERSION
    assert episode["accepted"] is True
    assert episode["repairs_used"] == 1
    assert episode["optimize_used"] is True
    assert episode["optimize_improved"] is True
    assert result.record["metadata"]["tier"] == "optimized"
    assert result.record["prompt"] == "write a fused add kernel"

    kinds = [t["kind"] for t in episode["turns"]]
    assert kinds[0] == "task"
    assert "attempt" in kinds
    assert "validator_feedback" in kinds
    assert "repair" in kinds
    assert "optimize_feedback" in kinds
    assert "optimize" in kinds

    messages = episode_to_messages(episode)
    assert messages[0]["role"] == "system"
    roles = [m["role"] for m in messages[1:]]
    assert roles[0] == "user"
    assert "assistant" in roles
    assert any("<think>" in m["content"] for m in messages if m["role"] == "assistant")

    sft = trajectory_to_messages_record(result.record)
    assert sft is not None
    assert sft["metadata"]["multi_turn"] is True
    assert len(sft["messages"]) >= 5  # system + task + attempt + feedback + repair (+ opt…)
    verify_request_sha256(
        result.record,
        generation_config(max_tokens=1024, temperature=0.7),
    )
    assert result.record["metadata"].get("optimize_request_sha256")


def test_optimize_gateway_failure_keeps_verified_kernel(monkeypatch):
    """A transient optimize-pass failure must not discard the already-verified kernel."""
    calls: list[str] = []

    def fake_generate(*, prompt, provider, max_tokens, temperature, system=None, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return gateway_record_from_prompt(
                gateway="openrouter",
                provider=provider,
                prompt=prompt,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
                model="claude-fable-5",
                response=PASS_CODE,
                reasoning="tiling and masking rationale for the fused kernel.",
                metadata={"usage": {"completion_tokens": 12}},
            )
        # The optimize pass is the second teacher call — make it fail transiently.
        raise GatewayTransientError("yunwu read timeout after retries")

    monkeypatch.setattr(
        "sparkproof.triton_dataset.multi_candidate.generate_via_gateway",
        fake_generate,
    )

    validator = _SeqValidator(
        [
            {
                "passed": True,
                "stages": {},
                "benchmark": {"correctness_pass_rate": 1.0, "normalized_speedup": 1.0, "composite_score": 0.6},
            },
        ]
    )

    result = generate_with_repair(
        gateway="openrouter",
        api_key="key",
        provider="anthropic",
        prompt="write a fused add kernel",
        system="sys",
        max_tokens=1024,
        temperature=0.7,
        max_repairs=0,
        validator=validator,
        run_benchmark=True,
        record_episode=True,
        enable_optimize=True,
    )

    assert result is not None
    assert result.validation.get("passed") is True
    # The verified base kernel survives — not thrown away by the flaky optimize call.
    assert "SPARKPROOF_TRITON_PASS" in result.record["response"]
    meta = result.record["metadata"]
    assert "GatewayTransientError" in meta["optimize_error"]

    episode = meta["episode"]
    assert episode["optimize_used"] is False
    # No dangling optimize_feedback turn: the episode ends on the accepted answer.
    kinds = [t["kind"] for t in episode["turns"]]
    assert kinds == ["task", "attempt"]
    assert episode["turns"][-1]["role"] == "assistant"

    # Leaf hash still fingerprints the mining task and passes release-gate verification.
    verify_request_sha256(
        result.record,
        generation_config(max_tokens=1024, temperature=0.7),
    )
    # Exactly two teacher calls: the winning attempt + the failed optimize attempt.
    assert len(calls) == 2


def test_episode_disabled_keeps_single_turn_export(monkeypatch):
    def fake_generate(*, prompt, provider, max_tokens, temperature, system=None, **kwargs):
        return gateway_record_from_prompt(
            gateway="openrouter",
            provider=provider,
            prompt=prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            model="claude-fable-5",
            response=PASS_CODE,
            reasoning="short rationale text for the kernel.",
        )

    monkeypatch.setattr(
        "sparkproof.triton_dataset.multi_candidate.generate_via_gateway",
        fake_generate,
    )

    class Ok:
        def validate_response(self, response, **kwargs):
            return {"passed": True, "stages": {}}

    result = generate_with_repair(
        gateway="openrouter",
        api_key="key",
        provider="anthropic",
        prompt="task",
        system=None,
        max_tokens=512,
        temperature=0.7,
        max_repairs=0,
        validator=Ok(),
        run_benchmark=False,
        record_episode=False,
        enable_optimize=False,
    )
    assert result is not None
    assert "episode" not in (result.record.get("metadata") or {})
    sft = trajectory_to_messages_record(result.record)
    assert sft is not None
    assert len(sft["messages"]) == 3


def test_optimize_ran_but_base_won_is_not_labeled_optimize(monkeypatch):
    """CORR-6: when the optimize pass runs but the base kernel wins, the preserved
    prior hash is a repair hash, not mislabeled as optimize_request_sha256."""
    calls: list[str] = []

    def fake_generate(*, prompt, provider, max_tokens, temperature, system=None, **kwargs):
        calls.append(prompt)
        n = len(calls)
        response = FAIL_CODE if n == 1 else (PASS_CODE if n == 2 else OPT_CODE)
        return gateway_record_from_prompt(
            gateway="openrouter",
            provider=provider,
            prompt=prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            model="claude-fable-5",
            response=response,
            reasoning="tiling and masking rationale for this kernel.",
            metadata={"usage": {"completion_tokens": 10}},
        )

    monkeypatch.setattr("sparkproof.triton_dataset.multi_candidate.generate_via_gateway", fake_generate)

    validator = _SeqValidator(
        [
            {"passed": False, "fail_reason": "runtime_error", "stages": {"compile_execute": {"output_tail": "boom"}}},
            # repaired base: strong speedup.
            {
                "passed": True,
                "stages": {},
                "benchmark": {"correctness_pass_rate": 1.0, "normalized_speedup": 2.0, "composite_score": 0.8},
            },
            # optimize candidate: passes but strictly worse → base stays the winner.
            {
                "passed": True,
                "stages": {},
                "benchmark": {"correctness_pass_rate": 1.0, "normalized_speedup": 1.0, "composite_score": 0.5},
            },
        ]
    )

    result = generate_with_repair(
        gateway="openrouter",
        api_key="key",
        provider="anthropic",
        prompt="write a fused add kernel",
        system="sys",
        max_tokens=1024,
        temperature=0.7,
        max_repairs=2,
        validator=validator,
        run_benchmark=True,
        record_episode=True,
        enable_optimize=True,
    )

    assert result is not None
    meta = result.record["metadata"]
    # The optimize pass ran...
    assert meta["episode"]["optimize_used"] is True
    assert meta["episode"]["optimize_improved"] is False
    # ...but the base (repaired) kernel won, so the prior hash is a repair hash.
    assert "repair_request_sha256" in meta
    assert "optimize_request_sha256" not in meta


def test_prompts_discourage_arch_guards_and_validator_hacks():
    """Generation + repair prompts must steer teachers to portable code and root-cause fixes."""
    from sparkproof.triton_dataset.build_prompts import default_system
    from sparkproof.triton_dataset.multi_candidate import _repair_prompt

    sysm = default_system().lower()
    assert "portable" in sysm
    assert "assert" in sysm and ("compute-capability" in sysm or "architecture" in sysm or "sm" in sysm)

    feedback = validator_feedback_content(
        {"fail_reason": "compile_execute_failed", "stages": {"compile_execute": {"output_tail": "found SM120"}}}
    ).lower()
    assert "root cause" in feedback
    assert "do not pass by" in feedback and "assertion" in feedback

    repair = _repair_prompt(
        "```python\nassert torch.cuda.get_device_capability()==(9,0)\n```",
        {"fail_reason": "compile_execute_failed", "stages": {}},
    ).lower()
    assert "root cause" in repair and "do not pass by" in repair
