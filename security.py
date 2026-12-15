
# ============================================================
# NUTRICARE AI - API SECURITY MIDDLEWARE
# Research prototype only
# ============================================================

import asyncio
import time

from collections import deque

from starlette.responses import JSONResponse


# ============================================================
# SECURITY CONFIGURATION
# ============================================================

MAX_REQUEST_BYTES = 64 * 1024

RATE_LIMIT_REQUESTS = 30

RATE_LIMIT_WINDOW_SECONDS = 60


# ============================================================
# SECURITY MIDDLEWARE
# ============================================================

class ResearchSecurityMiddleware:

    def __init__(
        self,
        app,
        max_request_bytes=MAX_REQUEST_BYTES,
        rate_limit_requests=RATE_LIMIT_REQUESTS,
        rate_limit_window=RATE_LIMIT_WINDOW_SECONDS,
    ):

        self.app = app

        self.max_request_bytes = max_request_bytes

        self.rate_limit_requests = rate_limit_requests

        self.rate_limit_window = rate_limit_window

        self.request_times = deque()

        self.lock = asyncio.Lock()

    # --------------------------------------------------------
    # Security response headers
    # --------------------------------------------------------

    async def secure_send(self, message, send):

        if message["type"] == "http.response.start":

            headers = list(
                message.get("headers", [])
            )

            headers.extend([
                (
                    b"x-content-type-options",
                    b"nosniff",
                ),
                (
                    b"x-frame-options",
                    b"DENY",
                ),
                (
                    b"referrer-policy",
                    b"no-referrer",
                ),
                (
                    b"cache-control",
                    b"no-store",
                ),
            ])

            message = {
                **message,
                "headers": headers,
            }

        await send(message)

    # --------------------------------------------------------
    # Error response
    # --------------------------------------------------------

    async def reject(
        self,
        scope,
        receive,
        send,
        status,
        detail,
        headers=None,
    ):

        response = JSONResponse(
            status_code=status,
            content={"detail": detail},
            headers=headers,
        )

        async def wrapped_send(message):

            await self.secure_send(
                message,
                send,
            )

        await response(
            scope,
            receive,
            wrapped_send,
        )

    # --------------------------------------------------------
    # Global process-local rate limiter
    # --------------------------------------------------------

    async def rate_limit_allowed(self):

        async with self.lock:

            now = time.monotonic()

            cutoff = (
                now - self.rate_limit_window
            )

            while (
                self.request_times
                and self.request_times[0] <= cutoff
            ):

                self.request_times.popleft()

            if (
                len(self.request_times)
                >= self.rate_limit_requests
            ):

                return False

            self.request_times.append(now)

            return True

    # --------------------------------------------------------
    # ASGI request handler
    # --------------------------------------------------------

    async def __call__(
        self,
        scope,
        receive,
        send,
    ):

        if scope["type"] != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        async def wrapped_send(message):

            await self.secure_send(
                message,
                send,
            )

        path = scope.get("path", "")

        method = scope.get("method", "")

        is_prediction = (
            method == "POST"
            and path.startswith("/predict/")
        )

        # Public health endpoints remain available.

        if not is_prediction:

            await self.app(
                scope,
                receive,
                wrapped_send,
            )

            return

        # ----------------------------------------------------
        # 1. Rate limiting
        # ----------------------------------------------------

        if not await self.rate_limit_allowed():

            await self.reject(
                scope,
                receive,
                send,
                429,
                "Too many prediction requests",
                headers={
                    "Retry-After": str(
                        self.rate_limit_window
                    )
                },
            )

            return

        # ----------------------------------------------------
        # 2. Validate declared request size
        # ----------------------------------------------------

        headers = dict(
            scope.get("headers", [])
        )

        content_length = headers.get(
            b"content-length"
        )

        if content_length is not None:

            try:

                declared_size = int(
                    content_length
                )

                if declared_size < 0:

                    raise ValueError()

            except ValueError:

                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "Invalid Content-Length",
                )

                return

            if (
                declared_size
                > self.max_request_bytes
            ):

                await self.reject(
                    scope,
                    receive,
                    send,
                    413,
                    "Request body too large",
                )

                return

        # ----------------------------------------------------
        # 3. Enforce actual request size
        # ----------------------------------------------------

        body = bytearray()

        while True:

            message = await receive()

            if (
                message["type"]
                == "http.disconnect"
            ):

                return

            if (
                message["type"]
                != "http.request"
            ):

                continue

            chunk = message.get(
                "body",
                b"",
            )

            if (
                len(body) + len(chunk)
                > self.max_request_bytes
            ):

                await self.reject(
                    scope,
                    receive,
                    send,
                    413,
                    "Request body too large",
                )

                return

            body.extend(chunk)

            if not message.get(
                "more_body",
                False,
            ):

                break

        # ----------------------------------------------------
        # 4. Forward validated body to FastAPI
        # ----------------------------------------------------

        delivered = False

        async def replay_receive():

            nonlocal delivered

            if not delivered:

                delivered = True

                return {
                    "type": "http.request",
                    "body": bytes(body),
                    "more_body": False,
                }

            return await receive()

        await self.app(
            scope,
            replay_receive,
            wrapped_send,
        )
