# HavenCore development

Read `CLAUDE.md` for this repository's existing development, service and
testing guidance. Read `docs/havencore-project.md` for shared decisions
and open work with the Android companion. Update that board when a
cross-repository decision or handoff changes. Use `docs/todo.md` for
server-only backlog items.

The Android checkout normally lives at `../havencore-companion-app`.
Read its `AGENTS.md` before editing it. If the checkout is absent, keep
working from the local contracts and record any unverified assumptions.

## Working on the HC plan

- The [shared board](docs/havencore-project.md) owns the coding queue,
  deployment record, device checks and cross-repository backlog. HC-01
  through HC-38 are checked off. For `next` and `fresh next`, run
  `python3 scripts/next-step.py` to read the current item and section
  guidance. Read the board selectively. Skip completed steps and
  deployment history unless needed.
  If the queue is empty, report that. Hardware trials and dashboard gaps remain
  separate until explicitly scheduled.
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

When the user says `next` or asks for the next HavenCore step, follow
the board's **Next steps** instructions. Implement and verify one item
in this conversation, then update the board. The user can also say
`fresh next` to explicitly request a new chat for that step. Follow
the board's **Working across checkouts** instructions. Pass the full
freshly generated request to the new chat.
