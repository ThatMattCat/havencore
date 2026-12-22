"""Trusted dashboard maintenance calls with a synthetic face service."""

from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient

from selene_agent.api import face


class RescanProxyTest(IsolatedAsyncioTestCase):
    async def test_dashboard_only_and_no_downgrade_from_preview_to_write(self):
        app = FastAPI()
        app.include_router(face.router, prefix="/api")
        start = "/admin/rescan-unknowns"
        job = f"/admin/jobs/{uuid4()}"
        calls = [
            ("GET", start), ("POST", start), ("POST", start + "/preview"),
            ("GET", job), ("POST", job + "/cancel"), ("POST", job + "/resume"),
            ("POST", job + "/apply"),
        ]
        async with AsyncClient(transport=ASGITransport(app=app), base_url="https://agent") as http:
            with patch.object(face, "_forward_json", return_value=JSONResponse({}, status_code=409)) as call:
                for method, path in calls:
                    url = "/api/face" + path
                    for headers in ({"Authorization": "Bearer test"}, {"Origin": "https://other"},
                                    {"Sec-Fetch-Site": "cross-site"}):
                        response = await http.request(method, url, headers=headers)
                        self.assertEqual(response.status_code, 403)
                    call.assert_not_called()
                    response = await http.request(method, url, headers={"Origin": "https://agent"})
                    self.assertEqual(response.status_code, 409)
                    self.assertEqual(response.headers["cache-control"], "no-store")
                    call.assert_awaited_once_with(method, "/api" + path)
                    call.reset_mock()
                for suffix, body in (("?dry_run=true", None), ("", {"dry_run": True})):
                    await http.post("/api/face" + start + suffix, json=body)
                    call.assert_awaited_once_with("POST", "/api" + start + "/preview")
                    call.reset_mock()
                self.assertEqual((await http.post("/api/face" + start, json={"dryrun": True})).status_code, 422)
                call.assert_not_called()
