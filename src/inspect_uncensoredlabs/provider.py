"""UncensoredLabs ModelAPI provider for Inspect AI."""

from __future__ import annotations

from typing import Any

from inspect_ai.model import GenerateConfig
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI
from typing_extensions import override

DEFAULT_BASE_URL = "https://uncensoredlabs.dev/v1"

# UncensoredLabs models expose `reasoning_efforts` on GET /v1/models:
# - DeepSeek V4.1 Flash variants accept: ["none", "low", "high", "max"]
# - All other catalog models (GLM-5.3, Kimi K3.1, MiniMax M3.1, Qwen4) accept:
#   ["low", "high", "max"]
# Map Inspect's intermediate effort levels cleanly onto supported values so
# requests are never rejected with 400 on `minimal`, `medium`, or `xhigh`.
_DEEPSEEK_REASONING_EFFORT: dict[str, str] = {
    "minimal": "low",
    "medium": "high",
    "xhigh": "max",
}

_ALWAYS_REASONING_EFFORT: dict[str, str] = {
    "none": "low",
    "minimal": "low",
    "medium": "high",
    "xhigh": "max",
}


class UncensoredLabsAPI(OpenAICompatibleAPI):
    """Inspect AI `ModelAPI` for UncensoredLabs' OpenAI-compatible gateway.

    Reads credentials from ``UNCENSOREDLABS_API_KEY`` and defaults the base URL
    to ``https://uncensoredlabs.dev/v1`` (overridable via ``base_url`` or
    ``UNCENSOREDLABS_BASE_URL``).
    """

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig | None = None,
        emulate_tools: bool = False,
        **model_args: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            config=config if config is not None else GenerateConfig(),
            service="UncensoredLabs",
            service_base_url=DEFAULT_BASE_URL,
            api_key_var="UNCENSOREDLABS_API_KEY",
            emulate_tools=emulate_tools,
            **model_args,
        )

    def _supports_none_reasoning_effort(self) -> bool:
        """Whether the selected model accepts ``reasoning_effort='none'``."""
        return self.service_model_name().lower().startswith("deepseek-v4.1-flash")

    def supports_max_reasoning_effort(self) -> bool:
        """All UncensoredLabs catalog models accept ``reasoning_effort='max'``."""
        return True

    @override
    def completion_params(self, config: GenerateConfig, tools: bool) -> dict[str, Any]:
        params = super().completion_params(config, tools)

        if "reasoning_effort" in params:
            effort = params["reasoning_effort"]
            mapping = (
                _DEEPSEEK_REASONING_EFFORT
                if self._supports_none_reasoning_effort()
                else _ALWAYS_REASONING_EFFORT
            )
            params["reasoning_effort"] = mapping.get(effort, effort)

        return params
