"""Diff-style SFT export: render repair turns as unified diffs to cut token waste."""

from __future__ import annotations

from sparkproof.publish.hf_dataset import trajectory_to_messages_record
from sparkproof.triton_dataset.episodes import (
    episode_to_messages,
    make_turn,
    render_repair_as_diff,
)

_BODY = "\n".join(f"line_{i} = {i}" for i in range(30))
CODE_A = f"import triton\n{_BODY}\nresult = 0\n"
CODE_B = f"import triton\n{_BODY}\nresult = 1\n"  # one line changed
ATTEMPT = f"<think>\ninitial plan\n</think>\n\n```python\n{CODE_A}```"
REPAIR = f"<think>\nfix the result value\n</think>\n\n```python\n{CODE_B}```"


def _episode() -> dict:
    return {
        "system": "You are a Triton expert.",
        "turns": [
            make_turn(role="user", kind="task", content="write a kernel"),
            make_turn(role="assistant", kind="attempt", content=ATTEMPT, passed=False),
            make_turn(role="user", kind="validator_feedback", content="FAILED (compile_execute_failed)"),
            make_turn(role="assistant", kind="repair", content=REPAIR, passed=True),
        ],
    }


def test_render_repair_as_diff_keeps_reasoning_and_shrinks():
    rendered = render_repair_as_diff(REPAIR, CODE_A, CODE_B)
    assert "```diff" in rendered and "@@" in rendered
    assert "result = 1" in rendered  # the change is present
    assert "<think>" in rendered and "fix the result value" in rendered
    assert len(rendered) < len(REPAIR)  # token savings


def test_render_repair_no_change_falls_back_to_full():
    assert render_repair_as_diff(REPAIR, CODE_B, CODE_B) == REPAIR


def test_episode_to_messages_diff_style():
    msgs = episode_to_messages(_episode(), repair_style="diff")
    repair_msg = msgs[-1]
    assert repair_msg["role"] == "assistant"
    assert "```diff" in repair_msg["content"]
    assert len(repair_msg["content"]) < len(REPAIR)
    # The first attempt stays full runnable code (only repairs are diffed).
    attempt_msg = next(m for m in msgs if m["role"] == "assistant")
    assert attempt_msg["content"] == ATTEMPT


def test_episode_to_messages_full_style_is_default():
    msgs = episode_to_messages(_episode())
    assert msgs[-1]["content"] == REPAIR  # unchanged full code by default


def test_trajectory_record_diff_style_marks_metadata():
    traj = {
        "response": CODE_B,
        "sparkproof_validation": {"passed": True},
        "system": "You are a Triton expert.",
        "metadata": {
            "multi_turn": True,
            "episode": _episode(),
            "prompt_meta": {"prompt": "write a kernel", "task_id": "t1"},
        },
    }
    rec = trajectory_to_messages_record(traj, repair_style="diff")
    assert rec is not None
    assert rec["metadata"]["repair_style"] == "diff"
    assert any(m["role"] == "assistant" and "```diff" in m["content"] for m in rec["messages"])

    full = trajectory_to_messages_record(traj)  # default full
    assert full["metadata"].get("repair_style") is None
    assert not any("```diff" in m["content"] for m in full["messages"])
