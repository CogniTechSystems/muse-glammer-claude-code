# Muse-Glimmer-30B: local inference with llama.cpp

![Claude Code running fully local on Muse-Glimmer-30B](assets/img/branding/banner-readme-1200x320.png)

## Introduction

This repository documents running Meta's Muse-Glimmer-30B locally on a MacBook Pro (M4 Max, 36GB, the hardware Meta benchmarked), testing their performance claims, and connecting the model to Claude Code through LiteLLM so a full coding agent runs with no cloud connection. 

In this project you will do the following:

- Build llama.cpp from source with day-one Glimmer support
- Download the 15.9GB 4-bit quant and Meta's dflash draft model
- Serve the model locally and benchmark it, with and without speculative decoding
- Run Claude Code against your own machine, fully offline

You can read the full article on [Linkedin](https://www.linkedin.com/pulse/i-ran-claude-code-metas-new-30b-model-my-macbook-m4-milton-barker-o326e/) and you can find the raw benchmark output is in `results/`.

## DISCLAIMER

A point-in-time snapshot of day-one software, measured on one machine with a small case set. Not affiliated with or endorsed by Meta or Anthropic. Verify performance on your own hardware.

## 1. Install

```bash
brew uninstall llama.cpp
brew install --HEAD llama.cpp
brew install hf
```

Glimmer support merged into llama.cpp master on 2026-08-10 (PR #26841), so the bottled release fails with `unknown model architecture: 'muse-glimmer'` and the build must come from source. Verify with `llama-server --version`: b10355 or higher.

## 2. Download the model

```bash
hf download unsloth/Muse-Glimmer-30B-GGUF Muse-Glimmer-30B-UD-Q4_K_XL.gguf --local-dir models/glimmer
hf download unsloth/Muse-Glimmer-30B-GGUF dflash-kquant.gguf --local-dir models/glimmer
```

The model (15.9GB, 4 bits per weight) and the draft model for speculative decoding (1.5GB). Filenames are positional; `hf` silently ignores `--include` with multiple patterns. Verify with `ls -lh models/glimmer/`.

## 3. Start the server

Standard:

```bash
llama-server -m models/glimmer/Muse-Glimmer-30B-UD-Q4_K_XL.gguf \
  --parallel 1 --cache-reuse 256 \
  --host 127.0.0.1 --port 8000 \
  -c 32768 -ngl 99 --jinja
```

With speculative decoding:

```bash
llama-server -m models/glimmer/Muse-Glimmer-30B-UD-Q4_K_XL.gguf \
  -md models/glimmer/dflash-kquant.gguf \
  --spec-type draft-dflash --spec-draft-n-max 16 -ngld 99 \
  --parallel 1 --cache-reuse 256 \
  --host 127.0.0.1 --port 8000 \
  -c 32768 -ngl 99 --jinja
```

Or `zsh start.sh` / `zsh start.sh plain`.

| Flag | Meaning |
|---|---|
| `-ngl 99` | all layers on GPU |
| `-c 32768` | 32k context |
| `--jinja` | model's chat template, required for tool calling |
| `--parallel 1` | one slot with the full context; the default 4 slots share one pool and large prompts fail |
| `--cache-reuse 256` | reuse cached prompt prefixes; essential for agents |
| `--spec-type draft-dflash` | enables speculation; defaults to `none`, without it the drafter loads but never runs |
| `--spec-draft-n-max 16` | tokens drafted per round (replaces `--draft-max`) |
| `-ngld 99` | draft model on GPU |

Loads in ~30s, runs in the foreground, stop with `Ctrl+C`. The startup warning `[spec] failed to measure draft model memory` is harmless.

llama-server has two separate tool systems, and they are easy to confuse:

- **API tool calling** is what Claude Code and other agent clients use. The client sends its own tool definitions with each request and executes the calls itself. This is enabled by `--jinja`, which every command above includes. If you launch llama-server by hand and drop that flag, requests that include `tools` fail and clients report that the model does not support tools.
- **Built-in tools** are an experimental server-side feature used by the browser chat UI, enabled with `--tools`. Without it the UI shows tools as off even though API tool calling works fine. `start.sh` enables the read-only set (`read_file`, `file_glob_search`, `grep_search`, `get_datetime`, `get_info`). The remaining tools (`exec_shell_command`, `write_file`, `edit_file`) let the model run commands and modify files on your machine, so only add them with a sandbox via `--tools-runtime docker:<image>`, and never on a server other machines can reach.

### Serving on your local network

The commands above bind to `127.0.0.1`, which only accepts connections from this Mac. To use the model from other machines on your network, change the host flag to `--host 0.0.0.0` (in the command or in `start.sh`), then find the Mac's LAN address:

```bash
ipconfig getifaddr en0
```

Clients on other devices then use `http://<mac-ip>:8000/v1` as the base URL. macOS asks to allow incoming connections the first time; accept it. llama-server has no authentication by default, so only bind to the network on one you trust, or add `--api-key <secret>` to the launch command and have clients send it as a bearer token.

To run Claude Code from another machine, LiteLLM must also listen on the network: start it with `--host 0.0.0.0` and point the other machine's `ANTHROPIC_BASE_URL` at `http://<mac-ip>:4000`.

## 4. Verify

```bash
curl http://127.0.0.1:8000/health
```

`{"status":"ok"}` when ready. Then:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"say hi"}],"max_tokens":500}'
```

Glimmer is a reasoning model: it thinks in `reasoning_content` before answering in `content`, so use `max_tokens` of 500+ or the answer is empty. Speculation is active only if `draft_n` appears in the response `timings`.

## 5. Benchmark

```bash
python3 bench/run_bench.py --target local --label <name>
```

Runs the cases in `bench/cases.json`, prints pass/fail and tok/s, writes JSON to `results/`. Stdlib Python only; works with any OpenAI compatible server.

### Measured performance

![Throughput by phase: prefill ~110 tok/s, generation 22 tok/s fresh, 7 tok/s at ~29k tokens deep](assets/img/charts/throughput-by-phase-1200x330.png)

![Speculative decoding measured at 1.0x overall: server tok/s per benchmark case for baseline, speculative, and speculative-tuned configurations](assets/img/charts/speculative-decoding-1200x400.png)

| Scenario | Measured |
|---|---|
| Generation, fresh context | ~22 tok/s |
| Generation, ~29k tokens deep | ~7 tok/s |
| Prompt prefill | ~110 tok/s |
| Speculative decoding (dflash) | 0.9x to 1.0x measured, bursts to ~20 tok/s in code blocks |
| Claude Code first response (cold) | ~4 minutes |
| Claude Code later turns (cached) | ~1 minute |

Generation slows as context deepens, and prefill is paid on every cold prompt. Agent harnesses carry large system prompts and operate deep in the context window, so they experience the worst of both.

## 6. Console

![The meaning of life](assets/img/meaning-of-life.jpg)

llama-server also serves a chat UI for inference in the browser. You can access it at the address below. Go ahead and ask it something meaningful, like "What is the meaning of life?"

```
http://127.0.0.1:8000
```

## 7. Claude Code

Claude Code speaks the Anthropic Messages API, llama-server speaks OpenAI; LiteLLM bridges them. One-time setup (LiteLLM does not run on Python 3.14, and new FastAPI breaks it, so both pins matter):

```bash
python3.13 -m venv .venv
.venv/bin/pip install "litellm[proxy]" "fastapi<0.116"
```

With llama-server running:

```bash
.venv/bin/litellm --config litellm-config.yaml --port 4000 --host 127.0.0.1
```

Then in a new terminal:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:4000
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=glimmer
export ANTHROPIC_DEFAULT_HAIKU_MODEL=glimmer
export API_TIMEOUT_MS=600000
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768
claude
```

`ANTHROPIC_DEFAULT_HAIKU_MODEL` keeps background calls local. `API_TIMEOUT_MS` stops the client timing out during the long first prefill. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` must match the server's `-c`; Claude Code otherwise assumes 200k context and steers long sessions into the 32k limit. The variables apply only to that terminal.

Expect the performance table above: ~4 minutes cold, ~1 minute per turn after. Keep tasks small; every tool call is a round trip at local speed.

![Claude Code turn time: first response with cold prefill about 4 minutes, later turns with prefix cache about 1 minute](assets/img/charts/claude-code-turns-1200x300.png)

## 8. Agent harness

`agent/server.py` is a stdlib Python harness that external systems connect to over HTTP. It sits waiting for requests. Each request runs a tool calling agent loop against the local model, with `list_files` and `read_file` sandboxed to this repository, and returns the answer plus a trace of every tool call the agent made.

With llama-server running:

```bash
python3 agent/server.py
```

It listens on `0.0.0.0:8090`, so it is reachable from your network. Find this Mac's address with `ipconfig getifaddr en0`, then from any machine on the network:

```bash
curl -s http://<mac-ip>:8090/health
curl -s http://<mac-ip>:8090/task \
  -d '{"prompt": "How many benchmark cases are in bench/cases.json?"}'
```

From Windows, use PowerShell's own syntax (`curl` there is an alias with different flags):

```powershell
Invoke-RestMethod http://<mac-ip>:8090/health

$body = @{ prompt = "How many benchmark cases are in bench/cases.json?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://<mac-ip>:8090/task" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 300
```

llama-server itself can stay bound to `127.0.0.1`; the harness talks to it locally and only the harness port faces the network. Requests are served one at a time to match `--parallel 1`. There is no authentication, so only run it on a network you trust. See `agent/README.md` for details.

## Troubleshooting

All errors below were hit while building this project.

| Symptom | Cause | Fix |
|---|---|---|
| `command not found: pip` or `hf` | Hugging Face CLI not installed | `brew install hf` |
| `unknown model architecture: 'muse-glimmer'` | llama.cpp too old | step 1 (`--HEAD` build) |
| `failed to open GGUF ... No such file` | model not downloaded | step 2 |
| `"--draft-max": the argument has been removed` | renamed flag | use `--spec-draft-n-max` |
| speculative speed identical to baseline | drafter loaded but not enabled | add `--spec-type draft-dflash` |
| `curl: (7) Failed to connect` | server not running or still loading | start server; poll `/health` |
| client says the model does not support tools | server launched without `--jinja` | keep `--jinja` in the launch command; `start.sh` includes it |
| server unreachable from other machines | bound to `127.0.0.1` | `--host 0.0.0.0`, connect via the Mac's LAN IP |
| empty `content` in response | reasoning model, small token budget | raise `max_tokens` |
| `Context size has been exceeded` | default 4 slots share one context pool | add `--parallel 1` |
| `ModuleNotFoundError: No module named 'proxy_server'` | LiteLLM on Python 3.14, or FastAPI too new | venv on 3.13, `pip install "fastapi<0.116"` |
| Claude Code: "will retry, check your network" | client timeout during cold prefill | `export API_TIMEOUT_MS=600000` |
| `ContextWindowExceededError` late in a session | client assumes 200k context, server has 32k | `export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768` |

## Repository structure

```
bench/cases.json      test cases
bench/targets.json    benchmark endpoints
bench/run_bench.py    benchmark runner
agent/server.py       HTTP agent harness for external systems
litellm-config.yaml   LiteLLM proxy config
start.sh              server launcher
results/              benchmark output (JSON)
assets/               banners, social cards, and result charts
```

## Contributing

Issues and pull requests welcome, particularly benchmark reproductions on other Apple Silicon configurations and additions to the troubleshooting table.

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Author

[![Adam Milton-Barker](assets/img/adam-milton-barker.jpg)](https://www.cognitech.systems/team/adam-milton-barker)