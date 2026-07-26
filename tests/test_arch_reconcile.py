"""Retarget prompts to the actual validating GPU architecture."""

from __future__ import annotations

from sparkproof.triton_dataset.build_prompts import default_system, reconcile_prompt_architecture


def _hopper_record() -> dict:
    return {
        "task_id": "t1",
        "gpu_architecture": "hopper-h100",
        "system": default_system("hopper-h100"),
        "prompt": "Write a Triton 3.7.1 kernel on Hopper SM90 for layernorm.",
    }


def test_reconcile_retargets_hopper_prompt_to_blackwell():
    rec = _hopper_record()
    assert "Hopper SM90" in rec["system"] and "Hopper SM90" in rec["prompt"]

    changed = reconcile_prompt_architecture(rec, "blackwell")

    assert changed is True
    assert rec["gpu_architecture"] == "blackwell"
    assert "Hopper SM90" not in rec["system"]
    assert "Blackwell SM12x" in rec["system"]
    assert "Blackwell SM12x" in rec["prompt"]


def test_reconcile_noop_when_arch_matches():
    rec = _hopper_record()
    before = dict(rec)
    assert reconcile_prompt_architecture(rec, "hopper-h100") is False
    assert rec == before


def test_reconcile_noop_without_declared_arch():
    rec = {"task_id": "t", "prompt": "x", "system": "y"}
    assert reconcile_prompt_architecture(rec, "blackwell") is False


def test_reconcile_same_label_updates_arch_field_only():
    # hopper-h100 and hopper-h200 share the "Hopper SM90" label.
    rec = _hopper_record()
    system_before = rec["system"]
    assert reconcile_prompt_architecture(rec, "hopper-h200") is True
    assert rec["gpu_architecture"] == "hopper-h200"
    assert rec["system"] == system_before  # label text unchanged
