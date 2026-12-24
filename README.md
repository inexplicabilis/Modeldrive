# Modeldrive

**Modeldrive** is a Python CLI and background local API gateway that unifies your cloud and local AI models behind a single `localhost:<port>` endpoint using `provider:model` routing.

It simultaneously exposes:
- **OpenAI-compatible API** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`)
- **Anthropic-compatible API** (`/v1/messages`, `/v1/messages/count_tokens`)
- **Custom Modeldrive Native API** (`/api/chat`, `/api/models`, `/api/providers`, `/api/groups`, `/api/status`, `/api/reload`, `/health`)

Cross-protocol translation works in **both non-streaming and SSE streaming modes** (including tool calls): you can point an Anthropic client at Modeldrive and route to OpenAI, Gemini, Grok, Cerebras, NVIDIA NIM, Ollama, LM Studio, or your own custom HTTP API — or point any OpenAI client at Claude, Gemini, or Ollama.

---

## Built-in Providers

| Provider | Aliases | Protocol | Default Env Var | Example `provider:model` |
|---|---|---|---|---|
| `openai` | `chatgpt`, `gpt` | `openai` | `OPENAI_API_KEY` | `openai:gpt-4o`, `chatgpt:gpt-4o-mini` |
| `anthropic` | `claude` | `anthropic` | `ANTHROPIC_API_KEY` | `anthropic:claude-sonnet-4-5`, `claude:claude-opus-4-1` |
| `gemini` | `google` | `gemini` | `GEMINI_API_KEY` | `gemini:gemini-2.5-flash`, `google:gemini-2.5-pro` |
| `grok` | `xai` | `openai` | `XAI_API_KEY` | `grok:grok-3`, `xai:grok-3-mini` |
| `cerebras` | — | `openai` | `CEREBRAS_API_KEY` | `cerebras:llama-3.3-70b` |
| `nvidia` | `nim` | `openai` | `NVIDIA_API_KEY` | `nvidia:meta/llama-3.3-70b-instruct` |
| `ollama` | — | `ollama` | *(none)* | `ollama:llama3.2:latest` |
| `lmstudio` | `lm-studio`, `lms` | `openai` | *(none)* | `lmstudio:my-loaded-model` |
| `openrouter` | `or` | `openai` | `OPENROUTER_API_KEY` | `openrouter:openai/gpt-4o-mini` |
| `groq` | — | `openai` | `GROQ_API_KEY` | `groq:llama-3.3-70b-versatile` |
| `deepseek` | — | `openai` | `DEEPSEEK_API_KEY` | `deepseek:deepseek-chat` |
| `mistral` | — | `openai` | `MISTRAL_API_KEY` | `mistral:mistral-large-latest` |
| *(custom)* | any | `openai` / `anthropic` / `gemini` / `custom` | configurable | `myserver:my-model` |

---

## Installation

```bash
pip install modeldrive
```

Verify installation:
```bash
modeldrive --version
```

---

## Quickstart

1. **Initialize configuration** (or just export your provider env vars like `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`):
   ```bash
   modeldrive init
   # or set individual provider keys:
   modeldrive provider set-key openai
   modeldrive provider set-key claude
   modeldrive provider set-key gemini
   ```

2. **Start the background server** (defaults to `http://127.0.0.1:8787`):
   ```bash
   modeldrive start
   # or customize host, port, and API mode:
   modeldrive start --host 127.0.0.1 --port 8787 --api-mode all
   ```

3. **Check status & logs**:
   ```bash
   modeldrive status
   modeldrive logs -n 50
   modeldrive logs -f
   ```

4. **Chat directly from the CLI**:
   ```bash
   modeldrive chat openai:gpt-4o-mini "Explain how HTTP SSE works in 2 sentences"
   modeldrive chat claude:claude-sonnet-4-5 --api anthropic "Write a haiku"
   modeldrive chat ollama:llama3.2:latest   # interactive REPL
   ```

5. **Stop or restart the background server**:
   ```bash
   modeldrive restart
   modeldrive stop
   ```

---

## Using the Local APIs

### 1. OpenAI-Compatible API (`http://127.0.0.1:8787/v1`)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="sk-modeldrive")
resp = client.chat.completions.create(
    model="gemini:gemini-2.5-flash",  # or openai:gpt-4o, claude:claude-sonnet-4-5, ollama:llama3.2
    messages=[{"role": "user", "content": "Hello from Modeldrive!"}],
)
print(resp.choices[0].message.content)
```

### 2. Anthropic-Compatible API (`http://127.0.0.1:8787/v1/messages`)
```bash
curl http://127.0.0.1:8787/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk-modeldrive" \
  -d '{
    "model": "grok:grok-3-mini",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hi there!"}]
  }'
```

### 3. Custom Modeldrive API (`http://127.0.0.1:8787/api/chat`)
```bash
curl http://127.0.0.1:8787/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cerebras:llama-3.3-70b",
    "prompt": "Give me 3 ideas for a weekend project."
  }'
```

### Environment Helper
Print ready-to-paste env variables for your shell:
```bash
modeldrive env
```

---

## Custom Providers & Aliases

Add any OpenAI-compatible, Anthropic-compatible, or custom JSON API:
```bash
# Local vLLM server
modeldrive provider add vllm --base-url http://127.0.0.1:8000/v1 --protocol openai --no-key

# Custom JSON endpoint with custom header & response path
modeldrive provider add myapi \
  --base-url https://internal-llm.example.com/generate \
  --protocol custom \
  --custom-format simple \
  --custom-response-path result.text \
  --api-key secret-token \
  --custom-auth-header X-API-Token \
  --custom-auth-prefix ""
```

Create short aliases for frequently used models:
```bash
modeldrive alias set fast cerebras:llama-3.3-70b
modeldrive alias set local ollama:llama3.2:latest
```
Now you can pass `"model": "fast"` to any local API endpoint!

---

## Model Groups with Priorities (Automatic Failover)

Create a **model group** (minimum 2 models) with priorities so higher-priority models are tried first and lower-priority models automatically take over if a higher-priority model errors or is unavailable:

```bash
# Automatic descending priorities (first model = highest priority)
modeldrive group create smart anthropic:claude-opus-4-1 openai:gpt-4o ollama:llama3.2

# Or set explicit priority numbers (higher number = higher priority)
modeldrive group create coding \
  anthropic:claude-sonnet-4-5 \
  openai:gpt-4o-mini \
  -P 100 -P 50 \
  --description "Primary coding model with fast fallback"

# Manage existing groups
modeldrive group list
modeldrive group show coding
modeldrive group add-model coding ollama:qwen2.5-coder -P 10
modeldrive group set-priority coding openai:gpt-4o-mini 75
modeldrive group remove-model coding ollama:qwen2.5-coder
modeldrive group remove coding
```

Call a model group just like any normal model on `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages`, `/api/chat`, or `modeldrive chat`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="sk-modeldrive")
resp = client.chat.completions.create(
    model="smart",  # tries highest-priority model first, falls back on error
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

Responses include `X-Modeldrive-Group`, `X-Modeldrive-Provider`, `X-Modeldrive-Upstream-Model`, and `X-Modeldrive-Fallback-Count` headers showing which model handled the request.

---

## Configuration Storage

By default, Modeldrive stores its configuration, PID state, and logs in `~/.modeldrive/` (overrideable via `MODELDRIVE_HOME`).
