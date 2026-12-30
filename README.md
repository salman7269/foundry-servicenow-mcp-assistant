# ServiceNow AI Assistant on Azure AI Foundry with MCP

A conversational IT service desk assistant. Employees ask questions in plain language and the assistant works in ServiceNow for them: it searches the knowledge base, raises incidents, orders catalog items and checks ticket status. Models run on Azure AI Foundry (now Microsoft Foundry), the backend is FastAPI, and every ServiceNow action goes through a Model Context Protocol (MCP) server.

> **About this repository.** I designed and delivered this architecture in a production engagement for an enterprise client. That code and its data belong to the client and are not here. This is an independent reference implementation that I wrote from scratch to show the design, with sample data and a mock ServiceNow so anyone can run it.

## What it does

- **Answers how-to questions** from published ServiceNow knowledge articles and cites the article number.
- **Raises incidents** with a short description, details, urgency, impact and category.
- **Raises service requests** by finding a Service Catalog item and ordering it.
- **Checks status** of incidents (INC) and requests (REQ).
- **Asks before it changes anything.** Read-only tools run straight away. Tools that create records pause for the user to approve or decline, with the exact arguments shown.
- **Works with different models.** The same agent runs on Foundry deployments (GPT, DeepSeek, Llama and other models on the OpenAI v1 endpoint), OpenAI or Claude, chosen by one setting.

## Architecture

```mermaid
flowchart LR
    U[Employee<br/>web chat] -->|/api/chat<br/>/api/approve| B[FastAPI backend<br/>agent loop + approvals]
    B -->|chat completions<br/>with tool calling| M[Azure AI Foundry<br/>GPT, DeepSeek, Claude...]
    B -->|MCP over Streamable HTTP<br/>bearer token| S[ServiceNow MCP server]
    S -->|Table API<br/>Service Catalog API| N[(ServiceNow)]
```

How one request flows:

1. The backend opens an MCP session and discovers the tools. Each tool carries a `readOnlyHint` annotation.
2. The model receives the conversation and the tool schemas, and decides which tool to call.
3. Read-only calls (knowledge search, status checks) run immediately and the results go back to the model.
4. Write calls (create incident, order item) are held. The UI shows them for approval; on approval the backend runs them, on decline the model is told the user said no.
5. The model writes the final answer using only what the tools returned.

New enterprise systems are added by connecting another MCP server, not by writing a custom connector into the backend.

## Project structure

```
backend/          FastAPI app, agent loop, model adapters, MCP client
  agent.py        tool-calling loop with approval for write actions
  llm.py          provider-neutral messages; Foundry/OpenAI and Claude adapters; offline mock model
  mcp_tools.py    tool discovery and calls over MCP
  main.py         /api/chat, /api/approve, /health and the web UI
mcp_server/       ServiceNow MCP server
  server.py       six tools with input validation and annotations
  servicenow.py   live REST client and in-memory mock
web/index.html    chat UI with an approval card
tests/            unit, agent and API tests (no network needed)
```

## Quick start (no keys needed)

Runs with the offline mock model and the mock ServiceNow.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

# terminal 1: MCP server
python -m mcp_server --transport http --port 8001

# terminal 2: backend and chat UI
uvicorn backend.main:app_factory --factory --port 8000
```

Open http://localhost:8000 and try "How do I connect to the VPN?", "My laptop screen is flickering and not working" or "I need a new laptop".

With Docker: `cp .env.example .env && docker compose up --build`.

## Connect Azure AI Foundry

1. In a Foundry project, deploy a model that supports tool calling (for example `gpt-4.1-mini`).
2. Set these in `.env`:

```bash
LLM_PROVIDER=foundry
LLM_MODEL=<your deployment name>
FOUNDRY_BASE_URL=https://<resource>.openai.azure.com/openai/v1/
FOUNDRY_API_KEY=<key>
```

To use Microsoft Entra ID instead of a key, install `pip install -e ".[entra]"`, set `FOUNDRY_USE_ENTRA_ID=true` and sign in with `az login` or run under a managed identity with the Cognitive Services OpenAI User role.

Other models: point `LLM_MODEL` at any Foundry deployment that supports chat completions with tools, or set `LLM_PROVIDER=openai` or `LLM_PROVIDER=anthropic` with the matching key. `ANTHROPIC_BASE_URL` lets you reach Claude through a compatible endpoint.

## Connect a real ServiceNow instance

A free Personal Developer Instance from the ServiceNow Developer Program works well for testing.

```bash
SERVICENOW_MODE=live
SERVICENOW_INSTANCE_URL=https://devXXXXX.service-now.com
SERVICENOW_USERNAME=<integration user>
SERVICENOW_PASSWORD=<password>      # or SERVICENOW_OAUTH_TOKEN=<token>
```

Use a dedicated integration user with only the roles it needs: read access to `kb_knowledge` and `sc_request`, create access to `incident`, and Service Catalog ordering.

## Use the MCP server from other clients

The MCP server stands alone, so any MCP client can use it, including Foundry Agent Service, which can connect to remote MCP servers as tools. Host it on a public HTTPS endpoint such as Azure Container Apps, set `MCP_API_KEY` and `MCP_ALLOWED_HOSTS`, and register the `/mcp` URL as a remote MCP tool. Keep approval turned on for the write tools.

For local MCP clients, run it over stdio: `python -m mcp_server --transport stdio`.

## API

| Method | Path | Body | Purpose |
|---|---|---|---|
| POST | `/api/chat` | `{"session_id": null, "message": "..."}` | Send a message. Returns the reply, tool events and any actions waiting for approval |
| POST | `/api/approve` | `{"session_id": "...", "approved": true}` | Approve or decline the waiting actions |
| GET | `/health` | | Liveness check |

## Security

- **Human approval for writes**, driven by MCP tool annotations rather than a hard-coded list. Tools without a read-only annotation are treated as writes.
- **No query injection.** Ticket numbers must match `INC`/`REQ` plus 7 digits, search text is stripped of encoded-query operators, and catalog sys_ids must be 32 hex characters.
- **Authenticated MCP endpoint** with a shared bearer token, plus DNS rebinding protection through an allowed-hosts list.
- **No secrets in code.** Configuration comes from environment variables, and `.env` is git-ignored.
- **Errors stay generic.** Model and network failures return a plain message to the user and are logged server-side.

## Tests

```bash
pytest
```

The tests run the real MCP protocol against an in-process server with the mock ServiceNow, so they need no network or keys. They cover tool discovery, the approval flow, declined actions, tool errors, the tool-call round limit, message conversion for each provider, the live REST client (against a mocked transport) and the HTTP API.

## Production notes

- Move sessions from memory to Redis or Cosmos DB, and add authentication in front of the backend (for example Entra ID).
- Add tracing to Application Insights and evaluate answer quality on a fixed set of service desk questions.
- Run the MCP server and backend as separate container apps so they scale and are secured independently.

## License

Copyright (c) 2026 Salman Shaikh. All rights reserved. The code is shared so it can be read and evaluated; any other use needs written permission. See [LICENSE](LICENSE).
