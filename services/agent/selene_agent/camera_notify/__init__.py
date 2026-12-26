"""Camera event notifications, decided in the agent.

The camera worker never notifies and holds no grants. This package follows
its finished, judged events and decides, per channel, whether the owner is
told: `settings` (what the owner chose, in the agent's database), `decide`
(the decision itself, no I/O), `store` (decisions and the phones' inbox),
`follower` (the background task and the shadow replay) and `channels` (the
content-free phone hint and the spoken announcement or chime).

The master switch is off by default. While it is off the follower runs in
shadow: every decision is recorded and nothing reaches any device.
"""
