# Agent harness

A Python harness that external systems connect to over HTTP. It sits waiting for requests, and each request runs a tool calling agent loop against the local llama-server. The tools are `list_files` and `read_file`, both sandboxed to this repository. Stdlib Python only, like the rest of the repo.

llama-server must be running with `--jinja` first (see the main README).

## Start it

```bash
python3 agent/server.py               # listens on 0.0.0.0:8090, reachable on your network
python3 agent/server.py --host 127.0.0.1   # this machine only
python3 agent/server.py --port 9000
```

## Connect from your external system

Find the Mac's LAN address with `ipconfig getifaddr en0`, then:

```bash
curl -s http://<mac-ip>:8090/task \
  -d '{"prompt": "How many benchmark cases are in bench/cases.json?"}'
```

Health check:

```bash
curl -s http://<mac-ip>:8090/health
```

From Windows, PowerShell aliases `curl` to Invoke-WebRequest, so use its own syntax:

```powershell
Invoke-RestMethod http://<mac-ip>:8090/health

$body = @{ prompt = "How many benchmark cases are in bench/cases.json?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://<mac-ip>:8090/task" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 300
```

The response is JSON with the answer, every tool call the agent made, the turn count, token usage, and wall time. Expect local speeds: simple lookups take tens of seconds and multi file questions can take minutes. Requests are served one at a time, matching a llama-server running with `--parallel 1`; concurrent callers queue.

Note that llama-server itself can stay bound to `127.0.0.1`. The harness runs on the same Mac and talks to it locally, so only the harness port needs to be reachable from outside. There is no authentication, so only expose it on a network you trust.
