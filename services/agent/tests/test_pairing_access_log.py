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
    assert not logged("/api/companion/pairing/camera-events?camera=porch&limit=30")
    assert not logged("/api/companion/pairing/camera-events/20261220-101500-porch/video.mp4")
    assert not logged("/api/companion/pairing/camera-events/20261220-101500-porch/faces/aa11bb22.jpg")
    assert not logged("/api/cameras/camera.entry/snapshot")
    assert not logged("/api/cameras/camera.entry/preview")
    assert not logged("/health")
    assert logged("/api/status")
