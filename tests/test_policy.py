import pytest

from sparkproof.policy import (
    GATEWAY,
    OPENROUTER_API_BASE,
    OPENROUTER_CHAT_URL,
    openrouter_model_for,
    validate_openrouter_trajectory,
    validate_provider_model,
)


def test_allows_fable_5_and_kimi_k3():
    validate_provider_model("anthropic", "claude-fable-5")
    validate_provider_model("moonshot", "kimi-k3")


def test_kimi_k3_replaces_gpt_sol_as_second_teacher():
    """The pinned teacher pair is Fable 5 + Kimi K3; the old OpenAI Sol teacher is gone."""
    from sparkproof.policy import ALLOWED_MODELS, MOONSHOT_TEACHER_MODEL, SUPPORTED_PROVIDERS

    assert SUPPORTED_PROVIDERS == frozenset({"anthropic", "moonshot"})
    assert MOONSHOT_TEACHER_MODEL == "kimi-k3"
    assert ALLOWED_MODELS["moonshot"] == frozenset({"kimi-k3"})
    assert "openai" not in ALLOWED_MODELS
    assert openrouter_model_for("moonshot") == "moonshotai/kimi-k3"
    with pytest.raises(ValueError):
        validate_provider_model("openai", "gpt-5.6-sol")


def test_rejects_other_models():
    with pytest.raises(ValueError, match="unsupported model"):
        validate_provider_model("moonshot", "gpt-5")
    with pytest.raises(ValueError, match="unsupported provider"):
        validate_provider_model("deepseek", "deepseek-reasoner")


def test_openrouter_slugs():
    assert openrouter_model_for("anthropic") == "anthropic/claude-fable-5"
    assert openrouter_model_for("moonshot") == "moonshotai/kimi-k3"


def test_validate_openrouter_trajectory_accepts_committed_fields():
    record = {
        "provider": "anthropic",
        "model": "claude-fable-5",
        "gateway": GATEWAY,
        "api_base": OPENROUTER_API_BASE,
        "request_url": OPENROUTER_CHAT_URL,
        "gateway_model": "anthropic/claude-fable-5",
        "openrouter_model": "anthropic/claude-fable-5",
        "metadata": {
            "openrouter_generation_id": "gen-abc",
            "openrouter_requested_model": "anthropic/claude-fable-5",
            "openrouter_response_model": "anthropic/claude-fable-5",
            "openrouter_reasoning_effort": "xhigh",
        },
    }
    validate_openrouter_trajectory(record)


def test_validate_openrouter_trajectory_accepts_dated_response_model():
    record = {
        "provider": "moonshot",
        "model": "kimi-k3",
        "gateway": GATEWAY,
        "api_base": OPENROUTER_API_BASE,
        "request_url": OPENROUTER_CHAT_URL,
        "gateway_model": "moonshotai/kimi-k3-20260709",
        "openrouter_model": "moonshotai/kimi-k3-20260709",
        "metadata": {
            "openrouter_generation_id": "gen-abc",
            "openrouter_requested_model": "moonshotai/kimi-k3",
            "openrouter_response_model": "moonshotai/kimi-k3-20260709",
            "openrouter_reasoning_effort": "xhigh",
        },
    }
    validate_openrouter_trajectory(record)


def test_validate_openrouter_trajectory_accepts_dated_fable_response_model():
    record = {
        "provider": "anthropic",
        "model": "claude-fable-5",
        "gateway": GATEWAY,
        "api_base": OPENROUTER_API_BASE,
        "request_url": OPENROUTER_CHAT_URL,
        "gateway_model": "anthropic/claude-fable-5-20260709",
        "openrouter_model": "anthropic/claude-fable-5-20260709",
        "metadata": {
            "openrouter_generation_id": "gen-abc",
            "openrouter_requested_model": "anthropic/claude-fable-5",
            "openrouter_response_model": "anthropic/claude-fable-5-20260709",
            "openrouter_reasoning_effort": "xhigh",
        },
    }
    validate_openrouter_trajectory(record)


def test_validate_openrouter_rejects_wrong_url():
    record = {
        "provider": "moonshot",
        "model": "kimi-k3",
        "gateway": GATEWAY,
        "api_base": OPENROUTER_API_BASE,
        "request_url": "https://api.moonshot.com/v1/chat/completions",
        "openrouter_model": "moonshotai/kimi-k3",
        "metadata": {},
    }
    with pytest.raises(ValueError, match="request_url"):
        validate_openrouter_trajectory(record)
