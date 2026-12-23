import logging

from selene_agent.selene_agent import _AccessLogFilter


def test_pairing_access_log_omits_private_paths():
    def logged(path):
        record = logging.LogRecord(
            "uvicorn.access", logging.INFO, __file__, 0,
            '%s - "%s %s HTTP/%s" %d', ("client", "GET", path, "1.1", 200), None,
        )
        return _AccessLogFilter().filter(record)

    assert not logged("/api/companion/pairing/audio/synthetic-clip.wav")
    assert not logged("/api/companion/pairing/speakers/play-id?volume=5")
    assert not logged("/api/companion/pairing/visits/ask")
    assert not logged("/api/companion/pairing/visits/visit/analysis?camera=entry")
    assert not logged("/api/companion/pairing/visits/visit/paths?camera=entry&version=sample")
    assert not logged("/api/camera-visits/visit/paths?camera=entry&version=sample")
    assert not logged("/api/camera-visits?camera=entry")
    assert not logged("/api/camera-rules?camera=entry")
    assert not logged("/api/camera-visits/visit/evidence/example")
    assert not logged("/api/cameras/camera.entry/snapshot")
    assert not logged("/api/cameras/camera.entry/preview")
    assert not logged("/health")
    assert logged("/api/status")
