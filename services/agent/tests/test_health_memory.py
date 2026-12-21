"""Exercise the health probe without reading household memory."""
from unittest.mock import Mock

from selene_agent import selene_agent
from selene_agent.api import memory


async def test_health_reports_memory_counts_and_closes_client(monkeypatch):
    client = Mock()
    client.count.side_effect = [Mock(count=n) for n in (2, 3, 4, 1)]
    monkeypatch.setattr(memory, "_qdrant_client", lambda: client)
    monkeypatch.setattr(memory, "_collection", lambda: "synthetic")

    result = await selene_agent.health_check()

    assert result["memory_stats"] == {"l2": 2, "l3": 3, "l4": 4, "pending": 1}
    client.close.assert_called_once_with()
