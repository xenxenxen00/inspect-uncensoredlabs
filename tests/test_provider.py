"""Unit tests for the UncensoredLabs Inspect AI Model API extension."""

from __future__ import annotations

import os
from typing import Literal

import pytest
from inspect_ai._util.error import PrerequisiteError
from inspect_ai.model import GenerateConfig, get_model

from inspect_uncensoredlabs import DEFAULT_BASE_URL, UncensoredLabsAPI

Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def test_default_base_url_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "ul_test_key")
    monkeypatch.delenv("UNCENSOREDLABS_BASE_URL", raising=False)

    api = UncensoredLabsAPI(model_name="deepseek-v4.1-flash-1017-abliterated")

    assert api.service == "UncensoredLabs"
    assert api.base_url == DEFAULT_BASE_URL
    assert api.api_key == "ul_test_key"
    assert api.service_model_name() == "deepseek-v4.1-flash-1017-abliterated"
    assert api.supports_max_reasoning_effort() is True


def test_base_url_env_and_arg_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "ul_test_key")
    monkeypatch.setenv("UNCENSOREDLABS_BASE_URL", "https://proxy.example.com/v1")

    env_api = UncensoredLabsAPI(model_name="glm-5.3-abliterated")
    assert env_api.base_url == "https://proxy.example.com/v1"

    arg_api = UncensoredLabsAPI(
        model_name="glm-5.3-abliterated",
        base_url="https://override.example.com/v1",
    )
    assert arg_api.base_url == "https://override.example.com/v1"


def test_missing_api_key_raises_prerequisite_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UNCENSOREDLABS_API_KEY", raising=False)

    with pytest.raises(PrerequisiteError, match="UNCENSOREDLABS_API_KEY"):
        UncensoredLabsAPI(model_name="deepseek-v4.1-flash-1017-abliterated")


def test_entry_point_registration_via_get_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "ul_test_key")
    monkeypatch.delenv("UNCENSOREDLABS_BASE_URL", raising=False)

    model = get_model("uncensoredlabs/deepseek-v4.1-flash-1017-abliterated")

    assert isinstance(model.api, UncensoredLabsAPI)
    assert model.api.base_url == DEFAULT_BASE_URL
    assert model.api.service_model_name() == "deepseek-v4.1-flash-1017-abliterated"


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("none", "none"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
    ],
)
def test_deepseek_reasoning_effort_mapping(
    monkeypatch: pytest.MonkeyPatch,
    requested: Effort,
    expected: str,
) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "ul_test_key")

    api = UncensoredLabsAPI(model_name="deepseek-v4.1-flash-1017-abliterated")
    params = api.completion_params(
        GenerateConfig(reasoning_effort=requested),
        tools=False,
    )

    assert params["reasoning_effort"] == expected


@pytest.mark.parametrize(
    ("model_name", "requested", "expected"),
    [
        ("glm-5.3-abliterated", "none", "low"),
        ("glm-5.3-abliterated", "minimal", "low"),
        ("glm-5.3-abliterated", "low", "low"),
        ("glm-5.3-abliterated", "medium", "high"),
        ("glm-5.3-abliterated", "high", "high"),
        ("glm-5.3-abliterated", "xhigh", "max"),
        ("glm-5.3-abliterated", "max", "max"),
        ("kimi-k3.1-pro-abliterated", "none", "low"),
        ("minimax-m3.1-flash", "medium", "high"),
        ("qwen4-35b-a3b-abliterated", "xhigh", "max"),
    ],
)
def test_always_reasoning_models_effort_mapping(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    requested: Effort,
    expected: str,
) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "ul_test_key")

    api = UncensoredLabsAPI(model_name=model_name)
    params = api.completion_params(
        GenerateConfig(reasoning_effort=requested),
        tools=False,
    )

    assert params["reasoning_effort"] == expected


def test_unset_reasoning_effort_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "ul_test_key")

    api = UncensoredLabsAPI(model_name="deepseek-v4.1-flash-fast")
    params = api.completion_params(GenerateConfig(), tools=False)

    assert "reasoning_effort" not in params


def test_emulate_tools_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "ul_test_key")

    api = UncensoredLabsAPI(
        model_name="deepseek-v4.1-flash-1017-abliterated",
        emulate_tools=True,
    )

    assert api.emulate_tools is True


@pytest.mark.api
async def test_live_generate() -> None:
    if not os.environ.get("UNCENSOREDLABS_API_KEY"):
        pytest.skip("UNCENSOREDLABS_API_KEY is not set")

    model = get_model("uncensoredlabs/deepseek-v4.1-flash-fast")
    output = await model.generate(
        "Reply with the single word OK.",
        config=GenerateConfig(max_tokens=16),
    )
    assert output.completion.strip()
