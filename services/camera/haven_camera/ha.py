"""Bounded HA metadata inlet. Only the camera worker consumes accepted edges."""

import asyncio
from collections import deque
from datetime import timedelta
from typing import Literal

from pydantic import AwareDatetime, Field

from .domain import Signal
from .settings import HAInput, Id, Model, Version
from .visit_feed import utcnow
from .visits import DEFAULT_POLICY, VisitStore, revision_label, valid_edge

MAX_AGE = timedelta(seconds=DEFAULT_POLICY.reorder_s)
EXPIRE = timedelta(seconds=10)
CAPACITY = 32


class Capability(HAInput):
    status: Literal[
        "available", "missing", "disabled", "mismatch", "unavailable", "disconnected"
    ]


class Edge(Model):
    source: Id
    observed_at: AwareDatetime
    source_event_id: str = Field(min_length=1, max_length=128)
    state: Literal["on", "off", "ring"]


class Report(Model):
    schema_version: Version
    sent_at: AwareDatetime
    inputs: list[Capability] = Field(min_length=1, max_length=32)
    event: Edge | None = None


class HAInbox:
    """One event-loop owner. Heartbeats never create observations or renew a visit."""

    def __init__(self, bindings: list[HAInput], allowed=None):
        self.inlet = {b.id: b.label for b in (allowed or bindings)}
        self.labels = {b.id: b.label for b in bindings}
        self.status = {}
        self.started = utcnow()
        self.last_report = None
        self.pending = deque()
        self.dropped = 0

    def accept(self, report: Report, epoch: int):
        now = utcnow()
        status = {i.id: i.status for i in report.inputs}
        if (
            len(status) != len(report.inputs)
            or {i.id: i.label for i in report.inputs} != self.inlet
            or report.sent_at > now
            or now - report.sent_at > MAX_AGE
            or (self.last_report and report.sent_at <= self.last_report)
        ):
            raise ValueError("stale or mismatched report")
        edge = report.event
        if edge and edge.source in self.inlet and edge.source not in self.labels:
            edge = None
        if edge:
            if (
                status.get(edge.source) != "available"
                or not valid_edge(self.labels[edge.source], edge.state)
                or edge.observed_at < self.started
                or edge.observed_at > report.sent_at
                or now - edge.observed_at > MAX_AGE
            ):
                raise ValueError("invalid edge")
            revision_label(edge.source_event_id)
            if len(self.pending) >= CAPACITY:
                self.dropped += 1
                return False
            self.pending.append((epoch, edge, now))
        self.last_report = report.sent_at
        self.status = {key: status[key] for key in self.labels}
        return True

    async def drain(self, store: VisitStore):
        # Yield back to video even under continuous sensor traffic.
        for _ in range(min(8, len(self.pending))):
            epoch, edge, received = self.pending.popleft()
            now = utcnow()
            if received > now or now - edge.observed_at > MAX_AGE:
                self.dropped += 1
                continue
            await asyncio.to_thread(
                store.signal,
                epoch,
                Signal(
                    "ha",
                    self.labels[edge.source],
                    source_event_id=edge.source_event_id,
                    ha_state=edge.state,
                ),
                edge.observed_at,
                received_at=received,
                source=edge.source,
                producer="ha/v1",
            )

    def health(self, now):
        current = (
            self.last_report and self.last_report <= now < self.last_report + EXPIRE
        )
        return {
            "last_report": self.last_report,
            "pending": len(self.pending),
            "dropped": self.dropped,
            "inputs": [
                {
                    "id": key,
                    "label": label,
                    "status": self.status[key] if current else "disconnected",
                }
                for key, label in self.labels.items()
            ],
        }
