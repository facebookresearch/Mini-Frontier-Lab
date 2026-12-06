"""ASGI middleware (passed to vLLM with --middleware): GET /health answers 503 while the start-up warm-up runs.

serve.sh creates the flag file named by DSV41_WARMUP_FLAG before it starts the server and warmup.py removes it once
the warm-up requests are done (or failed, or timed out). Until then the engine is up but has not yet JIT-compiled the
Triton kernels that the first real batches would otherwise compile in the middle of serving them. Every other route
is untouched, so the warm-up requests themselves are served normally.
"""
import os

from fastapi.responses import Response

_FLAG = os.environ.get("DSV41_WARMUP_FLAG")


async def health_gate(request, call_next):
    if _FLAG and request.url.path == "/health" and os.path.exists(_FLAG):
        return Response(status_code=503, content="warming up")
    return await call_next(request)
