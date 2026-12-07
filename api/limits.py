"""Transport limits before multipart or JSON parsing."""
from __future__ import annotations

from threading import BoundedSemaphore

from starlette.responses import JSONResponse


class BodyBudget:
    """Bound admitted request bytes and in-flight request bodies per process."""

    limits = {"/api/ingest": 4 * 1024 * 1024 + 8192, "/api/query": 64 * 1024}

    def __init__(self, app, concurrency: int = 8):
        self.app = app
        self.slots = BoundedSemaphore(concurrency)

    async def __call__(self, scope, receive, send):
        max_bytes = self.limits.get(scope.get("path"))
        if scope["type"] != "http" or scope["method"] != "POST" or max_bytes is None:
            return await self.app(scope, receive, send)
        lengths = [value for key, value in scope.get("headers", ()) if key.lower() == b"content-length"]
        if lengths and (len(lengths) != 1 or len(lengths[0]) > 12 or not lengths[0].isdigit()):
            return await JSONResponse({"detail": "Invalid Content-Length."}, 400)(scope, receive, send)
        if lengths and int(lengths[0]) > max_bytes:
            return await self._too_large(scope, receive, send)
        if not self.slots.acquire(blocking=False):
            return await JSONResponse(
                {"detail": "Service is busy. Try again shortly."}, 503, headers={"Retry-After": "5"}
            )(scope, receive, send)
        try:
            body = bytearray()
            while True:
                event = await receive()
                if event["type"] == "http.disconnect":
                    return
                part = event.get("body", b"")
                if len(body) + len(part) > max_bytes:
                    return await self._too_large(scope, receive, send)
                body.extend(part)
                if not event.get("more_body", False):
                    break
            if lengths and int(lengths[0]) != len(body):
                return await JSONResponse({"detail": "Invalid request length."}, 400)(scope, receive, send)
            first_read = True

            async def bounded_receive():
                nonlocal first_read
                if first_read:
                    first_read = False
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            return await self.app(scope, bounded_receive, send)
        finally:
            self.slots.release()

    @staticmethod
    async def _too_large(scope, receive, send):
        await JSONResponse({"detail": "Request body exceeds the permitted size."}, 413)(scope, receive, send)
