# AI_docking Workspace Rules

## 1. Swarm & Subagent Language
- When using `swarm` or `invoke_subagent` in this project, write all `brief` / `Prompt` instructions in **Traditional Chinese (繁體中文)** and explicitly require all subagents to discuss and report on the Swarm board in **Traditional Chinese (繁體中文)**.

## 2. Windows & Runtime Guardrails
- Keep FastAPI endpoints, MCP tools, and pipeline stages synchronous (`def` + `httpx.Client`) so Windows sandbox `socket.socketpair()` restrictions do not hang test runs.
- Use `from mcp.server import MCPServer` (MCP 2.0 API) and `rdkit.Chem.rdFingerprintGenerator.GetMorganGenerator`.
- Run tests with `python -m pytest -v`.
