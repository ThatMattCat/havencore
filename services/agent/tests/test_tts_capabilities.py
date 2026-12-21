"""Speech playground discovery without a running speech engine or database."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from selene_agent.api import tts


@pytest.mark.parametrize("provider", ["kokoro", "chatterbox"])
@pytest.mark.parametrize("online", [False, True])
async def test_playground_capabilities(monkeypatch, provider, online):
    monkeypatch.setattr(tts.config, "TTS_PROVIDER", provider)
    monkeypatch.setattr(tts.agent_state, "get_default_voice", AsyncMock(return_value="second"))
    session = MagicMock()
    get = MagicMock()
    session.return_value.__aenter__.return_value.get = get
    response = get.return_value.__aenter__.return_value
    response.status = 200 if online else 503
    response.json = AsyncMock(return_value={"native": ["first", "second"], "default": "first"})
    monkeypatch.setattr(tts.aiohttp, "ClientSession", session)

    result = await tts.voices()
    assert result["fallback"] is not online
    assert result["capabilities"] == {
        "provider": "Kokoro" if provider == "kokoro" else "Chatterbox-Turbo",
        "speed": provider == "kokoro",
        "streaming": provider == "chatterbox",
        "cloning": provider == "chatterbox",
        "preview_formats": ["wav", "flac", "opus"],
    }
    assert "mp3" in result["formats"]
    assert result["voices"][0]["id"] == result["default"]
    assert (result["default"] == "second") is online
