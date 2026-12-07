# inspect-uncensoredlabs

[Inspect AI](https://inspect.aisi.org.uk/) Model API extension for [UncensoredLabs](https://uncensoredlabs.dev) — run evaluations, red-teaming tasks, and grader models against abliterated and standard open-weight models via `uncensoredlabs/<model>`.

## Features

- Registers the `uncensoredlabs` provider automatically via Inspect AI's `inspect_ai` setuptools entry point (no manual import required).
- Subclasses Inspect's `OpenAICompatibleAPI` with `service="UncensoredLabs"` and default base URL `https://uncensoredlabs.dev/v1`.
- Reads `UNCENSOREDLABS_API_KEY` (and optional `UNCENSOREDLABS_BASE_URL` override).
- Normalizes Inspect's `reasoning_effort` levels onto the values supported by each UncensoredLabs model (`none`/`low`/`high`/`max` for DeepSeek V4.1 Flash; `low`/`high`/`max` for GLM-5.3, Kimi K3.1, MiniMax M3.1, and Qwen4) and preserves `reasoning_effort="max"` natively.
- Supports streaming, function tool calling, structured output, image inputs (on vision-capable models), and zero prompt/response retention on UncensoredLabs servers.

## Installation

```bash
pip install git+https://github.com/UncensoredLabs/inspect-uncensoredlabs.git
```

## Quickstart

Set your UncensoredLabs API key and pass `--model uncensoredlabs/<model-id>` to `inspect eval`:

```bash
export UNCENSOREDLABS_API_KEY="ul_..."
inspect eval my_eval.py --model uncensoredlabs/deepseek-v4.1-flash-1017-abliterated
```

Or from Python:

```python
from inspect_ai import eval
from inspect_ai.model import GenerateConfig, get_model

model = get_model(
    "uncensoredlabs/deepseek-v4.1-flash-1017-abliterated",
    config=GenerateConfig(reasoning_effort="high", max_tokens=2048),
)
```

### Environment Variables

| Variable | Description |
| --- | --- |
| `UNCENSOREDLABS_API_KEY` | Application API key from [uncensoredlabs.dev](https://uncensoredlabs.dev) (required). |
| `UNCENSOREDLABS_BASE_URL` | Optional base URL override (defaults to `https://uncensoredlabs.dev/v1`). |

## Live Catalog Models

Inspect the live catalog (including current pricing, context limits, and availability) at `GET https://uncensoredlabs.dev/v1/models`:

| Model ID | Type | Context | Max Output | Capabilities | `reasoning_effort` |
| --- | --- | --- | --- | --- | --- |
| `deepseek-v4.1-flash-1017-abliterated` | Abliterated | 1,048,576 | 131,072 | text, streaming, tools, images | `none`, `low`, `high`, `max` |
| `deepseek-v4.1-flash-abliterated-fast` | Abliterated | 1,048,576 | 65,536 | text, streaming, tools, images | `none`, `low`, `high`, `max` |
| `glm-5.3-abliterated` | Abliterated | 1,048,576 | 131,072 | text, streaming, tools | `low`, `high`, `max` |
| `glm-5.3-flash-abliterated` | Abliterated | 1,048,576 | 131,072 | text, streaming, tools, images | `low`, `high`, `max` |
| `kimi-k3.1-pro-abliterated` | Abliterated | 1,048,576 | 131,072 | text, streaming, tools, images | `low`, `high`, `max` |
| `qwen4-35b-a3b-abliterated` | Abliterated | 1,048,576 | 131,072 | text, streaming, tools, images | `low`, `high`, `max` |
| `deepseek-v4.1-flash-fast` | Standard | 1,048,576 | 262,144 | text, streaming, tools, images | `none`, `low`, `high`, `max` |
| `minimax-m3.1-flash` | Standard | 1,048,576 | 512,000 | text, streaming, tools, images | `low`, `high`, `max` |
| `kimi-k3.1-pro` | Standard | 1,048,576 | 131,072 | text, streaming, tools, images | `low`, `high`, `max` |

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -m "not api"
ruff check .
```

To also run the live API smoke test (requires a funded `UNCENSOREDLABS_API_KEY`):

```bash
pytest -m api
```

## License

MIT. Maintained by the [UncensoredLabs](https://uncensoredlabs.dev) team.
