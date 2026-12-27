# HavenCore development

**Also read [CLAUDE.md](CLAUDE.md) before working here.** It has the rules, the
commands to load and test a change, where things are, and the known traps.
It is a local file, not in Git. If it is missing, use
[development](docs/development.md).

The [goals, status and queue](docs/next-steps.md) cover both repositories. Update the [board](docs/havencore-project.md)
when a shared decision or handoff changes. Use `docs/todo.md` for server-only ideas.

Camera work uses real data whenever possible. Use the owner's live feeds or actual
recordings from those cameras. Read-only checks are part of the work.
If a view or event is unavailable, report that gap.

The Android checkout normally lives at `../havencore-companion-app`.
Read its `AGENTS.md` before editing it. If the checkout is absent, keep
working from the local contracts and record any unverified assumptions.

## Shared work

- For `next`, run `python3 scripts/next-step.py` and complete one item.
  Report an empty queue. Only `fresh next` requests a new chat.
  Follow the [workflow](docs/next-steps.md#workflow) for handoffs and local commits.
- Update affected docs and record the result or blocker under the item.
- See [development](docs/development.md#companion-development) for test
  commands. Use the companion's `docs/companion-roadmap.md` for Android
  evidence, `docs/mobile-coverage.md` for dashboard gaps and
  `docs/kiosk-design.md` for the extended tablet trial.
- Check [pairing and grants](docs/companion-pairing.md),
  `services/agent/selene_agent/api/pairing.py` and the Android client
  before changing a contract. Keep the server API reference and Android
  `docs/wire-protocol.md` aligned. Keep phone and display identities
  separate. Never use chat labels or push UUIDs as authorization.
- Check `api/permissions.py` and `utils/permission_roles.py` under
  `services/agent/selene_agent/` for dashboard administration. The
  dashboard has no login. Keep its requests separate from paired APIs.
  For new pages or actions, update the companion coverage inventory and
  run `python3 ../havencore-companion-app/scripts/check-mobile-coverage.py`.
- Deployments, device changes and sending notifications need an owner request.
