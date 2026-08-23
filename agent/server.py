#!/usr/bin/env python3
"""Python agent harness. External systems connect to it over HTTP.

It sits waiting for requests. Each POST /task takes a prompt, runs a
tool-calling agent loop (list_files / read_file, sandboxed to this repo)
against the local llama-server, and returns the answer plus a trace of every
tool call the agent made. Stdlib only, like the rest of the repo.

llama-server must be running with --jinja first (see the main README).

Usage:
    python3 agent/server.py                     # listen on 0.0.0.0:8090
    python3 agent/server.py --host 127.0.0.1    # this machine only
    python3 agent/server.py --port 9000

From the external system:
    curl -s http://<mac-ip>:8090/task \
      -d '{"prompt": "How many benchmark cases are in bench/cases.json?"}'

Health check:
    curl -s http://<mac-ip>:8090/health
"""

import argparse
import json
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_TURNS = 10
MAX_READ_BYTES = 32_768
MAX_PROMPT_CHARS = 4_000
EXCLUDE_DIRS = {".git", ".venv", "models", "__pycache__"}

# llama-server handles one request at a time (--parallel 1), so the harness
# serializes model work; extra requests queue here instead of failing there.
MODEL_LOCK = threading.Lock()

def repo_tree() -> str:
    """Two-level file listing so the model can skip exploration turns."""
    lines: list[str] = []
    for entry in sorted(ROOT.iterdir()):
        if entry.name in EXCLUDE_DIRS or entry.name.startswith("."):
            continue
        if entry.is_dir():
            lines.append(f"{entry.name}/")
            for sub in sorted(entry.iterdir()):
                if not sub.name.startswith("."):
                    lines.append(f"  {sub.name}")
        else:
            lines.append(entry.name)
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are an agent working inside a git repository. "
    "Use the provided tools to inspect files; do not guess file contents. "
    "When you know the answer, reply with it directly. "
    "The repository layout is:\n" + repo_tree()
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List the entries of a directory inside the repository. "
            "Returns one entry per line as '<name>  <dir|size-in-bytes>'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path relative to the repository root, e.g. 'results' or '.'",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the repository (truncated at 32KB).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the repository root, e.g. 'bench/cases.json'",
                    }
                },
                "required": ["path"],
            },
        },
    },
]


def safe_path(rel: str) -> Path:
    p = (ROOT / rel).resolve()
    if p != ROOT and ROOT not in p.parents:
        raise ValueError(f"path escapes repository: {rel}")
    return p


def tool_list_files(path: str) -> str:
    p = safe_path(path)
    if not p.is_dir():
        return f"error: not a directory: {path}"
    lines = []
    for entry in sorted(p.iterdir()):
        if entry.name in EXCLUDE_DIRS or entry.name.startswith("."):
            continue
        kind = "dir" if entry.is_dir() else str(entry.stat().st_size)
        lines.append(f"{entry.name}  {kind}")
    return "\n".join(lines) or "(empty)"


def tool_read_file(path: str) -> str:
    p = safe_path(path)
    if not p.is_file():
        return f"error: not a file: {path}"
    return p.read_bytes()[:MAX_READ_BYTES].decode("utf-8", errors="replace")


TOOL_IMPL = {"list_files": tool_list_files, "read_file": tool_read_file}


def chat(target: dict, messages: list, max_tokens: int) -> dict:
    payload = {
        "model": target["model"],
        "messages": messages,
        "tools": TOOLS,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    req = urllib.request.Request(
        target["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {target.get('api_key', 'none')}",
        },
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


def run_prompt(target: dict, prompt: str) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    trace = []
    completion_tokens = 0
    final = ""
    start = time.perf_counter()

    for turn in range(1, MAX_TURNS + 1):
        body = chat(target, messages, max_tokens=2048)
        msg = body["choices"][0]["message"]
        completion_tokens += body.get("usage", {}).get("completion_tokens", 0)

        calls = msg.get("tool_calls") or []
        if not calls:
            final = msg.get("content") or ""
            break

        messages.append(
            {"role": "assistant", "content": msg.get("content"), "tool_calls": calls}
        )
        for call in calls:
            fn = call["function"]["name"]
            args = {}
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
                out = TOOL_IMPL[fn](**args)
            except Exception as exc:  # noqa: BLE001 - feed error back to the model
                out = f"error: {exc}"
            trace.append({"turn": turn, "tool": fn, "args": args})
            messages.append(
                {"role": "tool", "tool_call_id": call.get("id", fn), "content": out}
            )

    return {
        "answer": final,
        "turns": turn,
        "tool_calls": trace,
        "completion_tokens": completion_tokens,
        "wall_s": round(time.perf_counter() - start, 3),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


class Handler(BaseHTTPRequestHandler):
    target: dict = {}

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, indent=2).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path == "/health":
            self._send(200, {"status": "ok", "model": self.target.get("model")})
        else:
            self._send(200, {"usage": 'POST /task with JSON {"prompt": "..."}'})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        if self.path != "/task":
            self._send(404, {"error": "unknown path, POST /task"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length) or b"{}")
            prompt = str(req.get("prompt", "")).strip()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send(400, {"error": f"bad request: {exc}"})
            return
        if not prompt:
            self._send(400, {"error": "missing 'prompt'"})
            return
        if len(prompt) > MAX_PROMPT_CHARS:
            self._send(400, {"error": f"prompt too long, max {MAX_PROMPT_CHARS} chars"})
            return

        print(f"[{datetime.now(timezone.utc).isoformat()}] {self.client_address[0]} task: {prompt[:100]!r}")
        try:
            with MODEL_LOCK:
                result = run_prompt(self.target, prompt)
        except Exception as exc:  # noqa: BLE001 - report to the caller
            self._send(502, {"error": f"model call failed: {exc}"})
            return
        print(f"  done in {result['wall_s']}s, {len(result['tool_calls'])} tool calls")
        self._send(200, result)

    def log_message(self, *args) -> None:  # quiet the default request log
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="local")
    parser.add_argument("--host", default="0.0.0.0", help="127.0.0.1 to restrict to this machine")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()

    targets = json.loads((ROOT / "bench" / "targets.json").read_text())
    Handler.target = targets[args.target]

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"agent harness waiting on http://{args.host}:{args.port} "
        f"(model '{Handler.target['model']}' via {Handler.target['base_url']})"
    )
    print('POST /task with {"prompt": "..."}, Ctrl+C to stop')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
