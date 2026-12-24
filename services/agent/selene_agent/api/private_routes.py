"""Shared guards for private dashboard and paired routes. No response is cached."""

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from selene_agent.utils.origins import is_same_host_origin

HEADERS = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}


def deny(status=404):
    raise HTTPException(status, "Camera activity unavailable", headers=HEADERS)


class PrivateRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def private(request):
            try:
                response = await handle(request)
            except RequestValidationError:
                deny(422)
            response.headers.update(HEADERS)
            return response

        return private


def require_dashboard(request: Request, marker: str):
    headers = request.headers
    if (
        headers.getlist("x-havencore-dashboard") != [marker]
        or "authorization" in headers
        or headers.getlist("sec-fetch-site") not in ([], ["same-origin"])
        or len(headers.getlist("origin")) > 1
        or (
            ("origin" in headers or request.method != "GET")
            and not is_same_host_origin(headers.get("origin"), headers.get("host"))
        )
    ):
        deny(403)
