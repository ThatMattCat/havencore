"""Reversible, direct links between sightings. Never combine visits or tracks."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timedelta

from .settings_store import SettingsStore

# Fail closed if the time base is poorly constrained. Include borderline
# candidates in the ambiguity check even if they cannot prove a journey.
MAX_ERROR_MS = 2000
INPUT_WINDOW_MS = 2000


def record_passages(cur, store, observation_id, label, facts):
    """Index only directed endpoints. No read or lock on another camera's writer."""
    crossings = {
        (f["line"], f["direction"]): f for f in facts if f["kind"] == "crossing"
    }
    rows = []
    for route in store.routes:
        departure = store.camera == route.departure.camera
        endpoint = route.departure if departure else route.arrival
        fact = crossings.get((endpoint.line, endpoint.direction))
        if not fact:
            continue
        at = fact["at_ms"]
        rows.append(
            (
                observation_id,
                route.id,
                store.session_id,
                store.revision,
                departure,
                label,
                at,
                fact["uncertainty_ms"],
                at + route.min_ms if departure else at - route.max_ms,
                at + route.max_ms if departure else at - route.min_ms,
            )
        )
    if rows:
        cur.executemany(
            """INSERT INTO camera_route_passages
               (observation_id,route_id,session_id,config_revision,departure,label,
                at_ms,uncertainty_ms,peer_min_ms,peer_max_ms)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            rows,
        )


def _unique(cur, ids):
    """Look both ways across all configured routes, even outside this visit.

    Two plausible counterparts suffice to veto a match. Never use a name,
    corroboration or an earlier dismissal as a tie-breaker.
    """
    rows = cur.execute(
        """SELECT a.*, b.observation_id AS peer_id
           FROM camera_route_passages a
           CROSS JOIN LATERAL (
               SELECT p.observation_id
               FROM camera_route_passages p
               WHERE p.session_id=a.session_id AND p.config_revision=a.config_revision
                 AND p.route_id=a.route_id AND p.departure<>a.departure AND p.label=a.label
                 AND p.at_ms BETWEEN a.peer_min_ms - %(margin)s AND a.peer_max_ms + %(margin)s
                 AND p.at_ms + least(p.uncertainty_ms,%(error)s)
                         >= a.peer_min_ms - least(a.uncertainty_ms,%(error)s)
                 AND p.at_ms - least(p.uncertainty_ms,%(error)s)
                         <= a.peer_max_ms + least(a.uncertainty_ms,%(error)s)
               LIMIT 2
           ) b
           WHERE a.observation_id=ANY(%(ids)s)
             AND NOT EXISTS (SELECT FROM camera_route_passages lost
                 WHERE lost.observation_id=a.observation_id AND lost.incomplete)""",
        {"ids": ids, "margin": 2 * MAX_ERROR_MS, "error": MAX_ERROR_MS},
    ).fetchall()
    choices = {}
    for row in rows:
        key = row["observation_id"]
        choices[key] = row if key not in choices else None
    return {key: row for key, row in choices.items() if row}


def _pairs(cur, revision, ids):
    local = _unique(cur, ids)
    if not local:
        return []
    peers = _unique(cur, [row["peer_id"] for row in local.values()])
    pairs = []
    for key, row in local.items():
        peer = peers.get(row["peer_id"])
        if row["config_revision"] != revision or not peer or peer["peer_id"] != key:
            continue
        a, b = row["uncertainty_ms"], peer["uncertainty_ms"]
        if a is None or b is None or max(a, b) > MAX_ERROR_MS:
            continue
        if row["peer_min_ms"] + a + b <= peer["at_ms"] <= row["peer_max_ms"] - a - b:
            pairs.append((row, peer) if row["departure"] else (peer, row))
    return pairs


@dataclass
class _Segment:
    people: set[tuple[str, str]] = field(default_factory=set)
    uncertain: bool = False
    crossings: list[dict] = field(default_factory=list)


def _evidence(cur, ids):
    # Load each segment once, including when a track crosses several lines.
    anchors = {
        r["id"]: r
        for r in cur.execute(
            """SELECT o.id, o.member_id, o.segment, o.observed_at, m.visit_id,
                  (o.timing->>'observed_ms')::bigint AS ms
           FROM camera_observations o JOIN camera_visit_members m ON m.id=o.member_id
           WHERE o.id=ANY(%s)""",
            (ids,),
        )
    }
    members = {a["member_id"] for a in anchors.values()}
    segments = defaultdict(_Segment)
    for row in cur.execute(
        """SELECT o.member_id, o.segment, o.spatial, f.result->>'outcome' AS outcome,
                  f.result->>'person_id' AS person, f.gallery_revision, f.review_revision
           FROM camera_observations o LEFT JOIN camera_reviewed_faces f ON f.observation_id=o.id
           WHERE o.member_id=ANY(%s) AND (f.id IS NOT NULL OR o.spatial<>'[]')""",
        (list(members),),
    ):
        item = segments[row["member_id"], row["segment"]]
        if row["segment"] is not None and row["outcome"] == "identified":
            item.people.add((row["person"], row["gallery_revision"]))
        # A manual label cannot serve as an independent gallery match.
        if row["outcome"] == "uncertain" or row["review_revision"]:
            item.uncertain = True
        item.crossings.extend(f for f in row["spatial"] if f["kind"] == "crossing")
    for anchor in anchors.values():
        anchor["evidence"] = segments[anchor["member_id"], anchor["segment"]]
    return anchors


def _corroboration(route, start, end, first, last, signals):
    origin, destination = first["evidence"], last["evidence"]
    if (
        origin.uncertain
        or destination.uncertain
        or len(origin.people | destination.people) > 1
    ):
        return None
    # A return over the same threshold during transit contradicts the route.
    for endpoint, item in ((route.departure, origin), (route.arrival, destination)):
        if any(
            f["line"] == endpoint.line
            and f["direction"] != endpoint.direction
            and start["at_ms"] <= f["at_ms"] <= end["at_ms"]
            for f in item.crossings
        ):
            return None
    if not route.arrival_input:
        if origin.people and destination.people:
            return {"kind": "independent_matches"}
        return None

    # HA timestamps use UTC. Project back from confirmation to the crossing.
    arrival = last["observed_at"] - timedelta(milliseconds=last["ms"] - end["at_ms"])
    matches = [
        s
        for s in signals[last["visit_id"]]
        if s["source"] == "ha/" + route.arrival_input
        and (s["label"], s["ha_state"])
        in ((end["label"], "on"), ("contact", "on"), ("doorbell", "ring"))
        and abs(s["observed_at"] - arrival)
        <= timedelta(milliseconds=INPUT_WINDOW_MS - end["uncertainty_ms"])
    ]
    if len(matches) == 1:
        return {"kind": "arrival_input", "observation_id": matches[0]["id"]}
    return None


def visit_links(cur, revision, ids):
    """Read both ends from one snapshot. Return references, never peer content."""
    pairs = _pairs(cur, revision, ids)
    if not pairs:
        return []
    settings = SettingsStore(cur.connection).read(revision)
    routes = {r.id: r for r in settings.routes}
    inputs = {
        (c.id, "ha/" + i.id): i.label for c in settings.cameras for i in c.ha_inputs
    }
    evidence = _evidence(cur, [r["observation_id"] for pair in pairs for r in pair])
    arrivals = [evidence[b["observation_id"]]["visit_id"] for _, b in pairs]
    signals = defaultdict(list)
    for row in cur.execute(
        """SELECT m.visit_id, o.camera, o.id, o.source, o.label, o.ha_state, o.observed_at
           FROM camera_visit_members m JOIN camera_observations o ON o.member_id=m.id
           WHERE m.visit_id=ANY(%s) AND o.kind='ha' AND o.validity='current'""",
        (arrivals,),
    ):
        if inputs.get((row["camera"], row["source"])) == row["label"]:
            signals[row["visit_id"]].append(row)
    edits = {
        (r["departure_id"], r["arrival_id"]): r["enabled"]
        for r in cur.execute(
            """SELECT DISTINCT ON (departure_id, arrival_id) departure_id,arrival_id,enabled
               FROM camera_link_edits WHERE departure_id=ANY(%s)
               ORDER BY departure_id,arrival_id,position DESC""",
            ([a["observation_id"] for a, _ in pairs],),
        )
    }
    links = []
    for start, end in pairs:
        route = routes[start["route_id"]]
        a, b = start["observation_id"], end["observation_id"]
        first, last = evidence[a], evidence[b]
        support = _corroboration(route, start, end, first, last, signals)
        if support:
            links.append(
                {
                    "route_id": route.id,
                    "departure": {
                        **route.departure.model_dump(),
                        "visit_id": first["visit_id"],
                        "observation_id": a,
                    },
                    "arrival": {
                        **route.arrival.model_dump(),
                        "visit_id": last["visit_id"],
                        "observation_id": b,
                    },
                    "travel_ms": end["at_ms"] - start["at_ms"],
                    "uncertainty_ms": start["uncertainty_ms"] + end["uncertainty_ms"],
                    "corroboration": support,
                    "enabled": edits.get((a, b), True),
                }
            )
    return sorted(
        links, key=lambda link: (link["route_id"], link["departure"]["observation_id"])
    )
