import pytest

from selene_agent.utils import reminders

ORIGIN = "http://ntfy.example:8585"


@pytest.mark.parametrize("endpoint, ok", [
    (ORIGIN + "/upAbC_123-x", True),
    (ORIGIN + "/upAbC_123-x?up=1", True),  # what the ntfy app registers for UnifiedPush
    (ORIGIN + "/topic?up=1&x=1", False),
    (ORIGIN + "/topic?up=2", False),
    (ORIGIN + "/topic?auth=abc", False),
    (ORIGIN + "/a/b?up=1", False),
    (ORIGIN + "/topic#up=1", False),
    ("http://other.example:8585/topic?up=1", False),
    (ORIGIN + ".evil.example/topic", False),
    (None, False),
])
def test_only_one_topic_on_the_configured_origin(monkeypatch, endpoint, ok):
    monkeypatch.setenv("REMINDER_NTFY_ORIGIN", ORIGIN + "/")
    assert reminders.allowed(endpoint) is ok


def test_nothing_is_allowed_without_an_origin(monkeypatch):
    monkeypatch.setenv("REMINDER_NTFY_ORIGIN", "")
    assert reminders.allowed(ORIGIN + "/topic?up=1") is False
