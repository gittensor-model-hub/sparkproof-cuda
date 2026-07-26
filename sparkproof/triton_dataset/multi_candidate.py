"""Best-of-N teacher generation + self-repair + multi-turn episodes on Blackwell."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from sparkproof.generate.gateway_client import generate_via_gateway
from sparkproof.policy import SUPPORTED_PROVIDERS
from sparkproof.teacher_request import rebind_leaf_prompt
from sparkproof.triton_dataset.code_extract import extract_fenced_python
from sparkproof.triton.validator import TritonKernelValidator
from sparkproof.triton_dataset.episodes import (
    assistant_content_from_record,
    build_episode,
    make_turn,
    optimize_feedback_content,
    stamp_episode,
    validator_feedback_content,
)
from sparkproof.triton_dataset.usage import output_token_count


@dataclass(frozen=True)
class CandidateResult:
    provider: str
    record: dict[str, Any]
    validation: dict[str, Any]
    repairs_used: int
    score: float


def _client_value(client: Any, name: str, default: Any = None) -> Any:
    if isinstance(client, dict):
        return client.get(name, default)
    return getattr(client, name, default)


def _benchmark_score(validation: dict[str, Any]) -> float:
    bench = validation.get("benchmark") or {}
    if bench:
        return float(bench.get("composite_score", 0.0))
    return 1.0 if validation.get("passed") else 0.0


def acceptance_score(validation: dict[str, Any], *, output_tokens: int = 0) -> float:
    bench = validation.get("benchmark") or {}
    correctness = float(bench.get("correctness_pass_rate", bench.get("composite_score", 0.0)))
    if validation.get("passed") and not bench:
        correctness = 1.0
    compile_pass = 1.0 if validation.get("passed") or validation.get("fail_reason") != "syntax_error" else 0.0
    # Only a harness-controlled metric may populate normalized_speedup.
    # Candidate-controlled/self-reported timing diagnostics are intentionally
    # ignored here.
    speed = float(bench.get("normalized_speedup", 0.0)) if bench else 0.0
    return 100.0 * correctness + 10.0 * compile_pass + 5.0 * speed - 0.01 * output_tokens


def assign_tier(
    validation: dict[str, Any],
    *,
    repairs_used: int = 0,
    optimize_improved: bool = False,
) -> str:
    if not validation.get("passed"):
        return "reject"
    if optimize_improved:
        return "optimized"
    if repairs_used > 0:
        return "repair"
    bench = validation.get("benchmark") or {}
    if bench and bench.get("composite_score", 0.0) >= 0.5:
        return "gold"
    return "silver"


def _repair_prompt(broken_response: str, validation: dict[str, Any]) -> str:
    stages = validation.get("stages", {})
    tail = ""
    for stage in ("compile_execute", "syntax", "triton_api"):
        detail = stages.get(stage, {})
        if detail.get("output_tail"):
            tail = detail["output_tail"]
            break
    fail = validation.get("fail_reason", "unknown")
    return (
        "Your prior Triton 3.7.1 answer failed hardware validation.\n"
        f"Failure: {fail}\n"
        f"Trace tail:\n{tail[-1500:]}\n\n"
        "Fix the actual root cause. Do NOT pass by deleting device/architecture/SM assertions, "
        "weakening the torch.allclose test, or loosening tolerances.\n"
        "Return corrected **complete runnable Python** (kernel + launcher + torch.allclose test).\n\n"
        f"```python\n{extract_code(broken_response)}\n```"
    )


def extract_code(response: str) -> str:
    return extract_fenced_python(response)


def _speedup(validation: dict[str, Any]) -> float:
    bench = validation.get("benchmark") or {}
    try:
        return float(bench.get("normalized_speedup") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _assistant_episode_turn(record: dict[str, Any], validation: dict[str, Any], *, kind: str) -> dict[str, Any]:
    return make_turn(
        role="assistant",
        kind=kind,
        content=assistant_content_from_record(record),
        request_sha256=record.get("request_sha256"),
        response_sha256=record.get("response_sha256"),
        model=record.get("model"),
        passed=bool(validation.get("passed")),
        fail_reason=validation.get("fail_reason"),
        speedup=_speedup(validation) or None,
    )


@dataclass(frozen=True)
class _OptimizeOutcome:
    record: dict[str, Any]
    validation: dict[str, Any]
    used: bool  # the optimize pass ran (regardless of whether it won)
    selected: bool  # the optimized candidate became the returned record
    improved: bool
    error: str | None


def _run_optimize_pass(
    *,
    base_record: dict[str, Any],
    base_validation: dict[str, Any],
    prompt: str,
    system: str | None,
    provider: str,
    gateway: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    strict_validate: bool,
    capture_ir: bool,
    prompt_meta: dict[str, Any] | None,
    validator: TritonKernelValidator,
    turns: list[dict[str, Any]],
    record_episode: bool,
) -> _OptimizeOutcome:
    """Best-effort measured optimization after a verified kernel.

    Returns the chosen (base or optimized) record/validation. A transient
    gateway/benchmark failure keeps the verified base kernel and rolls back the
    dangling ``optimize_feedback`` turn so the episode still ends on the accepted
    answer. Mutates ``turns`` (appends the optimize feedback + response turns).
    """
    code = extract_code(base_record["response"])
    opt_user = optimize_feedback_content(original_task=prompt, code=code, validation=base_validation)
    opt_turn_index: int | None = None
    if record_episode:
        turns.append(make_turn(role="user", kind="optimize_feedback", content=opt_user))
        opt_turn_index = len(turns) - 1
    try:
        opt_record = generate_via_gateway(
            gateway=gateway,
            api_key=api_key,
            provider=provider,
            prompt=opt_user,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if prompt_meta:
            opt_record.setdefault("metadata", {})
            opt_record["metadata"]["prompt_meta"] = prompt_meta
        opt_validation = validator.validate_response(
            opt_record["response"],
            run_benchmark=True,
            strict=strict_validate,
            capture_ir=capture_ir,
            prompt_meta=prompt_meta,
        )
    except Exception as exc:  # noqa: BLE001 - keep the verified kernel
        error = f"{type(exc).__name__}: {exc}"
        print(f"optimize pass failed, keeping verified kernel: {error}", file=sys.stderr)
        if opt_turn_index is not None:
            del turns[opt_turn_index:]
        return _OptimizeOutcome(
            base_record, base_validation, used=False, selected=False, improved=False, error=error
        )

    if record_episode:
        turns.append(_assistant_episode_turn(opt_record, opt_validation, kind="optimize"))
    if opt_validation.get("passed"):
        baseline = acceptance_score(base_validation)
        opt_tokens = output_token_count((opt_record.get("metadata") or {}).get("usage"))
        opt_score = acceptance_score(opt_validation, output_tokens=opt_tokens)
        if opt_score >= baseline or _speedup(opt_validation) > _speedup(base_validation):
            improved = opt_score > baseline or _speedup(opt_validation) > _speedup(base_validation)
            return _OptimizeOutcome(
                dict(opt_record), opt_validation, used=True, selected=True, improved=improved, error=None
            )
    # The optimize pass ran but the base kernel remains the winner.
    return _OptimizeOutcome(
        base_record, base_validation, used=True, selected=False, improved=False, error=None
    )


def generate_with_repair(
    *,
    gateway: str,
    api_key: str,
    provider: str,
    prompt: str,
    system: str | None,
    max_tokens: int,
    temperature: float,
    max_repairs: int,
    validator: TritonKernelValidator,
    run_benchmark: bool,
    strict_validate: bool = False,
    capture_ir: bool = False,
    prompt_meta: dict[str, Any] | None = None,
    record_episode: bool = True,
    enable_optimize: bool = True,
) -> CandidateResult | None:
    """Generate with self-repair; optionally record a multi-turn training episode.

    Episode shape (when ``record_episode``):
    task → attempt → [validator fail → repair]* → [optimize feedback → optimize]?
    """
    repair_user = prompt
    repairs = 0
    last_record: dict[str, Any] | None = None
    last_validation: dict[str, Any] | None = None
    turns: list[dict[str, Any]] = []
    if record_episode:
        turns.append(make_turn(role="user", kind="task", content=prompt))

    for attempt in range(max_repairs + 1):
        record = generate_via_gateway(
            gateway=gateway,
            api_key=api_key,
            provider=provider,
            prompt=repair_user,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if prompt_meta:
            record.setdefault("metadata", {})
            record["metadata"]["prompt_meta"] = prompt_meta

        validation = validator.validate_response(
            record["response"],
            run_benchmark=run_benchmark,
            strict=strict_validate,
            capture_ir=capture_ir,
            prompt_meta=prompt_meta,
        )
        last_record, last_validation = record, validation
        kind = "attempt" if attempt == 0 else "repair"
        if record_episode:
            turns.append(_assistant_episode_turn(record, validation, kind=kind))

        if validation["passed"]:
            final_record = record
            final_validation = validation
            repairs_used = repairs
            optimize_used = False
            optimize_selected = False
            optimize_improved = False
            optimize_error: str | None = None

            # Optional best-effort measured optimization pass after a correct kernel.
            if enable_optimize and run_benchmark:
                outcome = _run_optimize_pass(
                    base_record=record,
                    base_validation=validation,
                    prompt=prompt,
                    system=system,
                    provider=provider,
                    gateway=gateway,
                    api_key=api_key,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    strict_validate=strict_validate,
                    capture_ir=capture_ir,
                    prompt_meta=prompt_meta,
                    validator=validator,
                    turns=turns,
                    record_episode=record_episode,
                )
                final_record = outcome.record
                final_validation = outcome.validation
                optimize_used = outcome.used
                optimize_selected = outcome.selected
                optimize_improved = outcome.improved
                optimize_error = outcome.error

            stamped = dict(final_record)
            stamped["sparkproof_validation"] = final_validation
            tier = assign_tier(
                final_validation,
                repairs_used=repairs_used,
                optimize_improved=optimize_improved,
            )
            stamped.setdefault("metadata", {})
            stamped["metadata"]["tier"] = tier
            if optimize_error:
                stamped["metadata"]["optimize_error"] = optimize_error
            if prompt_meta:
                stamped["metadata"]["prompt_meta"] = prompt_meta
            if record_episode:
                episode = build_episode(
                    task_prompt=prompt,
                    system=system,
                    provider=provider,
                    turns=turns,
                    accepted=True,
                    repairs_used=repairs_used,
                    optimize_used=optimize_used,
                    optimize_improved=optimize_improved,
                    final_speedup=_speedup(final_validation) or None,
                )
                stamped = stamp_episode(stamped, episode)
            # Label the preserved prior hash by which candidate actually won: the
            # optimize key only when the optimized candidate was selected, else the
            # repair key when repairs produced the winner. If the optimize pass ran
            # but the base kernel won, its prior hash is a repair/base hash, not an
            # optimize hash.
            preserve_as = None
            if optimize_selected:
                preserve_as = "optimize_request_sha256"
            elif repairs_used > 0:
                preserve_as = "repair_request_sha256"
            stamped = rebind_leaf_prompt(
                stamped,
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                preserve_prior_request_sha256_as=preserve_as,
            )
            usage = (
                (stamped.get("metadata") or {}).get("usage")
                or (final_record.get("metadata") or {}).get("usage")
                or {}
            )
            output_tokens = output_token_count(usage)
            score = acceptance_score(final_validation, output_tokens=output_tokens)
            return CandidateResult(
                provider=provider,
                record=stamped,
                validation=final_validation,
                repairs_used=repairs_used,
                score=score,
            )

        if attempt < max_repairs:
            repairs += 1
            feedback = validator_feedback_content(validation)
            if record_episode:
                turns.append(make_turn(role="user", kind="validator_feedback", content=feedback))
            # Gateway prompt keeps the compact repair form; episode user turn is richer.
            repair_user = _repair_prompt(record["response"], validation)

    if last_record is None or last_validation is None:
        return None
    failed = dict(last_record)
    if prompt_meta:
        failed.setdefault("metadata", {})
        failed["metadata"]["prompt_meta"] = prompt_meta
    if record_episode:
        episode = build_episode(
            task_prompt=prompt,
            system=system,
            provider=provider,
            turns=turns,
            accepted=False,
            repairs_used=repairs,
            optimize_used=False,
            optimize_improved=False,
        )
        failed = stamp_episode(failed, episode)
    failed = rebind_leaf_prompt(
        failed,
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        preserve_prior_request_sha256_as="repair_request_sha256" if repairs > 0 else None,
    )
    return CandidateResult(
        provider=provider,
        record=failed,
        validation=last_validation,
        repairs_used=repairs,
        score=0.0,
    )


def generate_best_of_n(
    *,
    gateway: str,
    api_key: str,
    prompt_record: dict[str, Any],
    providers: list[str],
    max_tokens: int = 2048,
    temperature: float = 0.7,
    max_repairs: int = 2,
    gpu_index: int = 0,
    run_benchmark: bool = False,
    strict_validate: bool = False,
    capture_ir: bool = False,
    validator: TritonKernelValidator | None = None,
    recover_training_cot: bool = True,
    record_episode: bool = True,
    enable_optimize: bool = True,
) -> tuple[CandidateResult | None, list[CandidateResult]]:
    unknown = set(providers) - SUPPORTED_PROVIDERS
    if unknown:
        raise ValueError(f"unsupported providers {sorted(unknown)}")

    validator = validator or TritonKernelValidator(gpu_index=gpu_index)
    prompt = prompt_record["prompt"]
    system = prompt_record.get("system")
    # Keep the original (pre-repair) prompt in metadata so checkpoint-based
    # recovery (dpo_export.enrich_adjudication_with_responses) can backfill
    # it later; per-attempt repair prompts never overwrite this copy.
    meta = {k: prompt_record[k] for k in prompt_record if k != "system"}

    candidates: list[CandidateResult] = []
    for provider in providers:
        result = generate_with_repair(
            gateway=gateway,
            api_key=api_key,
            provider=provider,
            prompt=prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            max_repairs=max_repairs,
            validator=validator,
            run_benchmark=run_benchmark,
            strict_validate=strict_validate,
            capture_ir=capture_ir,
            prompt_meta=meta,
            record_episode=record_episode,
            enable_optimize=enable_optimize and run_benchmark,
        )
        if result is not None:
            candidates.append(result)

    winners = [c for c in candidates if c.validation.get("passed")]
    winners.sort(key=lambda c: c.score, reverse=True)
    winner = winners[0] if winners else None

    # When GPT Sol wins with encrypted/empty CoT, recover a train-able Fable
    # rationale (re-solve + validate, else explain + keep Sol gold answer).
    if winner is not None and recover_training_cot:
        from sparkproof.triton_dataset.training_cot import recover_openai_winner_cot

        # Best-effort: the winner already passed hardware validation. If CoT
        # recovery's extra teacher calls fail transiently, keep the verified
        # winner (with its encrypted/empty reasoning) rather than losing it.
        try:
            winner = recover_openai_winner_cot(
                winner,
                gateway=gateway,
                api_key=api_key,
                original_prompt=prompt,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
                validator=validator,
                run_benchmark=run_benchmark,
                strict_validate=strict_validate,
                capture_ir=capture_ir,
            )
        except Exception as exc:  # noqa: BLE001 - keep the verified winner
            print(
                f"CoT recovery failed, keeping verified winner: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
    return winner, candidates


def generate_best_candidate(
    prompt_record: dict[str, Any],
    *,
    client: Any,
    validator: TritonKernelValidator | None = None,
    run_benchmark: bool = False,
    strict_validate: bool = False,
    capture_ir: bool = False,
) -> dict[str, Any]:
    """Orchestrator-friendly wrapper around best-of-N generation."""
    gateway = _client_value(client, "gateway")
    api_key = _client_value(client, "api_key")
    providers = _client_value(client, "providers", ["anthropic", "openai"])
    gpu_index = _client_value(client, "gpu_index", 0)
    max_tokens = _client_value(client, "max_tokens", 4096)
    max_repairs = _client_value(client, "max_repairs", 2)
    temperature = _client_value(client, "temperature", 0.7)

    strict_validate = strict_validate or bool(_client_value(client, "strict_validate", False))
    capture_ir = capture_ir or bool(_client_value(client, "capture_ir", False))

    recover_training_cot = bool(_client_value(client, "recover_training_cot", True))
    record_episode = bool(_client_value(client, "record_episode", True))
    enable_optimize = bool(_client_value(client, "enable_optimize", True))
    winner, all_candidates = generate_best_of_n(
        gateway=gateway,
        api_key=api_key,
        prompt_record=prompt_record,
        providers=list(providers),
        max_tokens=max_tokens,
        temperature=temperature,
        max_repairs=max_repairs,
        gpu_index=gpu_index,
        run_benchmark=run_benchmark,
        strict_validate=strict_validate,
        capture_ir=capture_ir,
        validator=validator,
        recover_training_cot=recover_training_cot,
        record_episode=record_episode,
        enable_optimize=enable_optimize,
    )
    candidate_rows = [
        {
            "provider": candidate.provider,
            "passed": candidate.validation.get("passed", False),
            "score": candidate.score,
            "repairs_used": candidate.repairs_used,
            "validation": candidate.validation,
            "response": candidate.record.get("response", ""),
            "multi_turn": bool((candidate.record.get("metadata") or {}).get("multi_turn")),
        }
        for candidate in all_candidates
    ]
    if winner is not None:
        return {
            "passed": True,
            "response": winner.record["response"],
            "validation": winner.validation,
            "tier": winner.record.get("metadata", {}).get("tier", "gold"),
            "trajectory": winner.record,
            "provider": winner.provider,
            "candidates": candidate_rows,
        }
    failed = all_candidates[0] if all_candidates else None
    return {
        "passed": False,
        "response": failed.record["response"] if failed else "",
        "validation": failed.validation if failed else {"passed": False, "fail_reason": "no_candidates"},
        "tier": "reject",
        "provider": failed.provider if failed else None,
        "candidates": candidate_rows,
    }
