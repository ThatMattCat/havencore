"""Shared identifiers usable without initializing the registry or its logger."""

CAMERA_ENTITY = r"^camera\.[a-z0-9_]+$"
# The camera worker's own ids (services/camera). Not Home Assistant entities.
EVENT_CAMERA = r"^[a-z0-9_]{1,48}$"
EVENT_ID = r"^[0-9]{8}-[0-9]{6}-[a-z0-9_]{1,48}$"
