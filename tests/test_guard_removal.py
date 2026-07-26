"""Flag repairs that pass by deleting a hardware/architecture guard (dataset quality)."""

from __future__ import annotations

from sparkproof.triton_dataset.anti_cheat import detect_removed_hardware_guard
from sparkproof.triton_dataset.episodes import (
    episode_removed_guard,
    make_turn,
    trajectory_removed_guard,
)

GUARDED = (
    "import torch\n"
    'assert torch.cuda.get_device_capability()[0] == 9, "This test targets Hopper SM90"\n'
    "def launch(x):\n    return x\n"
)
GUARD_REMOVED = "import torch\ndef launch(x):\n    return x\n"


def test_detects_removed_guard():
    assert detect_removed_hardware_guard(GUARDED, GUARD_REMOVED) is not None


def test_no_flag_when_guard_kept():
    assert detect_removed_hardware_guard(GUARDED, GUARDED) is None


def test_no_flag_when_no_guard_present():
    assert detect_removed_hardware_guard("def f():\n    return 1\n", "def f():\n    return 2\n") is None


def _episode(prev_code: str, prev_passed: bool, new_code: str) -> dict:
    return {
        "turns": [
            make_turn(role="user", kind="task", content="write a kernel"),
            make_turn(role="assistant", kind="attempt", content=f"```python\n{prev_code}```", passed=prev_passed),
            make_turn(role="user", kind="validator_feedback", content="FAILED (compile_execute_failed)"),
            make_turn(role="assistant", kind="repair", content=f"```python\n{new_code}```", passed=True),
        ]
    }


def test_episode_flags_guard_removal_after_failure():
    ep = _episode(GUARDED, prev_passed=False, new_code=GUARD_REMOVED)
    assert episode_removed_guard(ep) is not None
    assert trajectory_removed_guard({"metadata": {"episode": ep}}) is not None


def test_episode_not_flagged_when_prior_attempt_passed():
    # Guard removed but the prior attempt already passed → not a fix-by-deletion.
    ep = _episode(GUARDED, prev_passed=True, new_code=GUARD_REMOVED)
    assert episode_removed_guard(ep) is None


def test_episode_not_flagged_when_guard_kept():
    ep = _episode(GUARDED, prev_passed=False, new_code=GUARDED)
    assert episode_removed_guard(ep) is None


def test_no_episode_no_flag():
    assert trajectory_removed_guard({"metadata": {}}) is None
