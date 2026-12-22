"""Synthetic camera-local encounter windows."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

from selene_agent.api.visit_recap import Feed, Sample, summarize

START = datetime(2030, 1, 1, tzinfo=UTC)


def sample(seconds, *, member=1, visit=1, kind="object", label="animal", **fields):
    return Sample(
        camera="entry",
        visit_id=UUID(int=visit),
        member_id=UUID(int=member),
        id=UUID(int=seconds * 100 + member),
        run_id=UUID(int=12),
        epoch=1,
        config_revision=2,
        observed_at=START + timedelta(seconds=seconds),
        kind=kind,
        label=label,
        preview=fields.pop("preview", False),
        **fields,
    )


def recap(*items, partial=False):
    return summarize(
        Feed(
            schema_version=1,
            camera="entry",
            sound=True,
            clips=True,
            partial=partial,
            since=START,
            until=START + timedelta(days=1),
            items=list(items),
        )
    )


def test_group_across_visits_preserve_sources_and_count_visible_visits_once():
    first = sample(30, animal_type="cat", score=0.85, preview=True)
    second = sample(31, animal_type="cat", score=0.98, preview=True)
    edge = sample(331, kind="ha", visit=2, member=2)
    later = sample(632, visit=3, member=3, kind="ha")
    result = recap(
        later,
        second,
        first,
        edge,
        sample(34, kind="sound", label="knock"),
        sample(36, label="vehicle"),
        sample(38, label="vehicle"),
        partial=True,
    )
    assert result.partial and result.since == first.observed_at
    assert result.visits == 3 and result.by_label == {"animal": 3, "knock": 1, "vehicle": 1}
    unknown, cat = result.encounters
    assert unknown.species is None and unknown.assessment == "sensor_only"
    assert (cat.species, cat.assessment, cat.sightings) == ("cat", "possible", 3)
    assert cat.started_at == first.observed_at and cat.last_at == edge.observed_at
    assert cat.preview.observation_id == second.id
    assert [s.visit_id for s in cat.sources] == [first.visit_id, edge.visit_id]


def test_abstain_on_mixed_weak_missing_or_unrelated_views():
    a = sample(0, animal_type="dog", score=0.98)
    b = sample(1, animal_type="dog", score=0.87)
    for other in (
        sample(1),
        sample(1, score=0.79, animal_type="dog"),
        sample(1, member=2, animal_type="dog", score=1),
    ):
        (group,) = recap(a, other).encounters
        assert group.species is None and group.assessment == "insufficient"
    (mixed,) = recap(a, b, sample(4, animal_type="bird", score=0.65)).encounters
    assert mixed.species is None and mixed.assessment == "conflicting"


def test_boundaries_and_gaps_do_not_imply_continuity():
    assert not recap().encounters
    rows = [sample(i) for i in range(0, 1801, 300)]
    assert len(recap(*rows).encounters) == 2
    for field, value in (("epoch", 2), ("config_revision", 3), ("run_id", UUID(int=44))):
        assert len(recap(sample(0), sample(1).model_copy(update={field: value})).encounters) == 2
    result = recap(sample(0), sample(1, label="coverage", kind="gap"), sample(2))
    assert result.gaps == 1 and len(result.encounters) == 2 and "coverage" not in result.by_label
