"""Keep startup JIT work out of the first request, without buffering any SSE."""
import os


class WarmupGate:
    def __init__(self, app):
        self.app = app
        self.flag = os.environ.get("DSV41_WARMUP_FLAG")

    async def __call__(self, scope, receive, send):
        if (scope["type"] == "http" and scope["path"] == "/health"
                and self.flag and os.path.exists(self.flag)):
            await send({"type": "http.response.start", "status": 503,
                        "headers": [(b"content-type", b"text/plain"), (b"content-length", b"10")]})
            await send({"type": "http.response.body", "body": b"warming up"})
            return
        await self.app(scope, receive, send)
