# HavenCore development

Read [AGENTS.md](../AGENTS.md) and the [active workflow](../docs/next-steps.md#workflow)
first. Update affected docs with each step. Consult the [shared board](../docs/havencore-project.md)
for decisions, deployment and device checks. Read the Android checkout's instructions before editing it.
Keep server ideas in [todo.md](../docs/todo.md). Use only real feeds or
recordings from the owner's cameras. Read-only camera checks are routine.
Keep credentials, media and device identifiers out of logs and handoffs.
Deployments, device changes and sending alerts need an owner request.

## Repository map

- [Compose](../compose.yaml) defines the service topology. Start from
  [.env.example](../.env.example) and [Getting started](../docs/getting-started.md).
  Use Linux, Docker Compose v2, NVIDIA drivers and the NVIDIA Container
  Toolkit for the reference deployment. Verify GPU visibility with
  `nvidia-smi` and validate Compose with `docker compose config --quiet`.
- [Agent](../services/agent/README.md) runs FastAPI and SvelteKit on
  6002. Under `services/agent/selene_agent/`, see `selene_agent.py` for
  startup, `utils/config.py` for settings, `api/` for routes and
  `orchestrator.py` for the turn loop. REST and WebSocket chat share
  the session pool. OpenAI-compatible chat is stateless.
- [MCP tools](../docs/services/mcp-tools/README.md) runs the same image
  on host IP port 6010. Register modules in `mcp_http_app.py` and configure
  `MCP_SERVERS` and per-mount secrets. Check [tool schemas](../services/agent/tests/fixtures/tool_schemas)
  when changing descriptions, names or arguments. The GitHub tools use
  their own clone. The Home Assistant module is `modules/mcp_homeassistant_tools/`.
- [Inference](../docs/services/vllm/README.md) uses Muse Glimmer and
  DFlash on GPUs 0–3. Cache both pinned revisions before offline startup.
  Set helper GPUs to 4 on the reference host. Chat and vision share
  port 8000. [ComfyUI](../docs/services/text-to-image/README.md)
  renders images independently of local prompt enhancement.
- [Speech](../docs/services/text-to-speech/README.md) requires one TTS
  profile and matching `TTS_PROVIDER`. Kokoro publishes 6015, Chatterbox
  publishes 6005 and both use container port 6005. STT publishes 6001.
- [nginx](../docs/services/nginx/README.md) needs a certificate before
  startup. The dashboard and [Permissions](../docs/companion-pairing.md#dashboard-permissions)
  have no login. Keep the gateway and published ports on a trusted network.

## Android contracts

Trace [paired requests](../docs/api-reference.md#paired-companion-api)
through `api/pairing.py` and `utils/device_registry.py`. Dashboard roles
use `api/permissions.py` and `utils/permission_roles.py`. Preserve separate
phone and display identities, local consent, exact grants and revocation.
Chat labels, push UUIDs and ADB grant no paired access. Keep MCP secrets
on the server. Update both wire references and the coverage inventory
when changing contracts or dashboard actions.

## Verification

Follow the [development guide](../docs/development.md#companion-development).
In a development stack with isolated data, run the relevant agent tests
inside the container. The memory review integration test uses live services
and needs a disposable stack.

```bash
docker compose exec -T agent pip install -q pytest pytest-asyncio
docker compose exec -T -w /app agent python -m pytest --ignore=tests/test_integration_memory_review.py
```

Build the dashboard with `npm ci` and `npm run build` in
`services/agent/frontend`. With both checkouts, verify coverage using
`python3 ../havencore-companion-app/scripts/check-mobile-coverage.py`.
For cameras, report what happened on the actual equipment.

## Build and runtime

Allow time for cold builds and downloads. Do not interrupt an ongoing
Compose build. The default model can take about five minutes to load.
The agent waits for model detection with a 900-second health grace period.
Use `docker compose ps` and relevant service logs to diagnose delays.
Avoid dumping resolved configuration or tokens.

Mounted Python edits require a fresh interpreter. Restart the appropriate
development process after changes. Rebuild and recreate for dependencies
or dashboard changes. Recreate affected containers for environment changes.
The gateway's `/health` is static. Check agent health on 6002, model
discovery at `/v1/models` and MCP connections at `/api/mcp/status`
separately. See [troubleshooting](../docs/troubleshooting.md).
