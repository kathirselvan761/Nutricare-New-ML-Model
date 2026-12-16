"""NutriCare research API security middleware (process-local controls)."""
import asyncio
import secrets
import time
from collections import deque
from starlette.responses import JSONResponse

MAX_REQUEST_BYTES = 64 * 1024
RATE_LIMIT_REQUESTS = 30
RATE_LIMIT_WINDOW_SECONDS = 60
SECURITY_HEADERS = {b'x-content-type-options': b'nosniff', b'x-frame-options': b'DENY', b'referrer-policy': b'no-referrer', b'cache-control': b'no-store'}

class ResearchSecurityMiddleware:
    def __init__(self, app, max_request_bytes=MAX_REQUEST_BYTES,
                 rate_limit_requests=RATE_LIMIT_REQUESTS,
                 rate_limit_window=RATE_LIMIT_WINDOW_SECONDS,
                 research_enabled=False, api_key='', body_timeout=10,
                 max_concurrent=4):
        self.app = app
        self.max_request_bytes = max_request_bytes
        self.rate_limit_requests = rate_limit_requests
        self.rate_limit_window = rate_limit_window
        self.research_enabled = research_enabled
        self.api_key = api_key.encode('utf-8')
        self.body_timeout = body_timeout
        self.max_concurrent = max_concurrent
        self.active = 0
        self.request_times = deque()
        self.lock = asyncio.Lock()

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        async def secure_send(message):
            if message['type'] == 'http.response.start':
                headers = [(k,v) for k,v in message.get('headers', []) if k.lower() not in SECURITY_HEADERS]
                message = {**message, 'headers': headers + list(SECURITY_HEADERS.items())}
            await send(message)
        async def reject(status, detail, headers=None):
            await JSONResponse({'detail': detail}, status_code=status, headers=headers)(scope, receive, secure_send)
        if scope.get('method') != 'POST' or not scope.get('path','').startswith('/predict/'):
            return await self.app(scope, receive, secure_send)
        headers = scope.get('headers', [])
        lengths = [v for k,v in headers if k.lower() == b'content-length']
        if lengths:
            if len(lengths) != 1 or not lengths[0].isdigit():
                return await reject(400, 'Invalid Content-Length')
            try:
                size = int(lengths[0])
            except ValueError:
                return await reject(400, 'Invalid Content-Length')
            if size > self.max_request_bytes:
                return await reject(413, 'Request body too large')
        # Reject unauthorized requests before reading bodies or consuming prediction quota.
        if self.research_enabled:
            auth = [v for k,v in headers if k.lower() == b'authorization']
            parts = auth[0].split() if len(auth) == 1 else []
            if len(parts) != 2 or parts[0].lower() != b'bearer':
                return await reject(401, 'Research API key required', {'WWW-Authenticate':'Bearer'})
            if not self.api_key or not secrets.compare_digest(parts[1], self.api_key):
                return await reject(401, 'Invalid research API key', {'WWW-Authenticate':'Bearer'})
        # Retain disabled-mode quota for bounded request-body testing.
        async with self.lock:
            now = time.monotonic()
            while self.request_times and self.request_times[0] <= now-self.rate_limit_window:
                self.request_times.popleft()
            limited = len(self.request_times) >= self.rate_limit_requests or self.active >= self.max_concurrent
            if not limited:
                self.request_times.append(now)
                self.active += 1
        if limited:
            return await reject(429, 'Too many prediction requests', {'Retry-After':str(self.rate_limit_window)})
        try:
            body = bytearray()
            deadline = time.monotonic() + self.body_timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return await reject(408, 'Request body timeout')
                try:
                    message = await asyncio.wait_for(receive(), timeout=remaining)
                except asyncio.TimeoutError:
                    return await reject(408, 'Request body timeout')
                if message['type'] == 'http.disconnect':
                    return
                if message['type'] != 'http.request':
                    continue
                chunk = message.get('body', b'')
                if len(body)+len(chunk) > self.max_request_bytes:
                    return await reject(413, 'Request body too large')
                body.extend(chunk)
                if not message.get('more_body', False):
                    break
            if not self.research_enabled:
                return await reject(403, 'Research predictions are disabled')
            delivered = False
            async def replay_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {'type':'http.request','body':bytes(body),'more_body':False}
                return await receive()
            await self.app(scope, replay_receive, secure_send)
        finally:
            async with self.lock:
                self.active -= 1
