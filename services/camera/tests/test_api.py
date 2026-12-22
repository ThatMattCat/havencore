"""Exercise the optional FastAPI shell in process with no listener."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    find_spec("fastapi") and find_spec("httpx"), "requires api,test extras"
)
class PrivateAppTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_http_surface_or_worker_startup(self):
        import httpx

        from haven_camera.api import create_app

        app = create_app()
        self.assertFalse(app.routes)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            for path in ("/", "/docs", "/openapi.json", "/replay"):
                self.assertEqual((await client.get(path)).status_code, 404)
