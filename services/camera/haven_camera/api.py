"""Private control plane. Capture is owned separately from API workers."""

from fastapi import FastAPI


def create_app() -> FastAPI:
    """Keep all HTTP surfaces closed until service authentication is wired."""
    return FastAPI(
        title="HavenCore Camera",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
