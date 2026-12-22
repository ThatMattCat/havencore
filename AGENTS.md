# HavenCore development

Read the relevant development, service and testing guidance in `CLAUDE.md`.
The [active queue](docs/next-steps.md) covers both repositories. Consult
only relevant sections of [the board](docs/havencore-project.md) for
shared decisions, history, device checks and cross-repository backlog.
Update the board when a shared decision or handoff changes. Use
`docs/todo.md` for server-only backlog items.

The Android checkout normally lives at `../havencore-companion-app`.
Read its `AGENTS.md` before editing it. If the checkout is absent, keep
working from the local contracts and record any unverified assumptions.

## Local commits

For HavenCore work, the owner approves committing verified changes
directly to local `main` in both repositories. Keep using the same branch
across chats. If direct commits are unavailable, use the shared
`work/havencore` fallback in the [workflow](docs/next-steps.md#workflow).
Do not create per-task branches or push unless specifically requested.

## Working on the HC plan

- For `next` or a request for the next step, run `python3 scripts/next-step.py`.
  Read [Workflow](docs/next-steps.md#workflow) and the generated item.
  Skip completed items and deployment history. Report an empty queue.
  Implement and verify one item in this chat. For `fresh next`, follow
  the same workflow and pass the full regenerated request to a new chat
  once. Hardware trials and dashboard gaps require separate scheduling.
- Update affected docs in the same change. Record checks, limitations
  and documentation updates under the item in `docs/next-steps.md`.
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
- Use synthetic fixtures. Record implementation, simulated tests,
  deployment, installation and hardware results separately. A coding
  step alone does not authorize deployment, live device changes or real
  notifications. Keep secrets, transcripts and household data out of notes.
