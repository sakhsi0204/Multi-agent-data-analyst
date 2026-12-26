"""The real Gemini library against a local stand-in for Google's server."""

import json
import logging
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer

import pytest

from analyst.llm.gemini import GeminiModel
from analyst.llm.model import (
    DailyQuotaUsedUp,
    ModelReply,
    ModelRequest,
    ModelUnavailable,
    TemporaryModelError,
)

pytestmark = pytest.mark.anyio

KEY = "secret-api-key"
REQUEST = ModelRequest("Write SQL.", "How many heroes?", {"type": "object"})
GOOD = {
    "id": "",
    "status": "completed",
    "steps": [
        {"type": "thought", "summary": []},
        {"type": "model_output", "content": [{"type": "text", "text": '{"sql": "SELECT 1"}'}]},
    ],
    "usage": {"total_input_tokens": 5, "total_thought_tokens": 2, "total_tokens": 10},
}


class Google(ThreadingTCPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.status, self.body, self.delay = 200, json.dumps(GOOD), 0.0
        self.received: list[tuple[str, str | None, dict]] = []

    def model(self, timeout_seconds: float = 10) -> GeminiModel:
        url = f"http://127.0.0.1:{self.server_address[1]}"
        return GeminiModel(KEY, "gemini-helium", "low", url, timeout_seconds)


class Handler(BaseHTTPRequestHandler):
    server: Google

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append((self.path, self.headers["x-goog-api-key"], body))
        time.sleep(self.server.delay)
        data = self.server.body.encode()
        try:
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass  # the client stopped waiting

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def google() -> Iterator[Google]:
    with Google() as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


async def test_sends_the_prompt_and_reads_the_reply(google) -> None:
    assert await google.model().generate(REQUEST) == ModelReply('{"sql": "SELECT 1"}', 10)

    [(path, key, body)] = google.received
    assert path.endswith("/interactions")
    assert key == KEY
    assert body == {
        "model": "gemini-helium",
        "system_instruction": "Write SQL.",
        "input": "How many heroes?",
        "generation_config": {"thinking_level": "low"},
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": {"type": "object"},
        },
        "store": False,
    }


async def test_a_plain_prompt_is_sent_without_instructions_or_format(google) -> None:
    await google.model().generate(ModelRequest(None, "How many heroes?", None))
    [(_, _, body)] = google.received
    assert body["input"] == "How many heroes?"
    assert "system_instruction" not in body
    assert "response_format" not in body


def error(code: str, message: str = "") -> str:
    return json.dumps({"error": {"code": code, "message": message}})


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (429, error("rate_limit_exceeded"), TemporaryModelError),
        (429, error("too_many_requests"), TemporaryModelError),
        (429, error("quota_exceeded"), DailyQuotaUsedUp),
        (429, error("429", "GenerateRequestsPerDayPerProject"), DailyQuotaUsedUp),
        (408, error("timeout"), TemporaryModelError),
        (500, "not JSON", TemporaryModelError),
        (503, error("service_unavailable"), TemporaryModelError),
        (504, error("deadline_exceeded"), TemporaryModelError),
        (400, error("invalid_request"), ModelUnavailable),
        (401, "[]", ModelUnavailable),
        (403, error("permission_denied"), ModelUnavailable),
        (404, error("not_found"), ModelUnavailable),
    ],
)
async def test_each_error_is_sorted_and_sent_once(google, status, body, expected) -> None:
    google.status, google.body = status, body
    with pytest.raises(expected) as caught:
        await google.model().generate(REQUEST)
    assert type(caught.value) is expected
    assert len(google.received) == 1  # the library's own hidden retries are off


async def test_slow_reply_times_out(google) -> None:
    google.delay = 2
    started = time.monotonic()
    with pytest.raises(TemporaryModelError):
        await google.model(timeout_seconds=0.3).generate(REQUEST)
    assert time.monotonic() - started < 1.5
    assert len(google.received) == 1


async def test_unreachable_server_is_temporary() -> None:
    model = GeminiModel(KEY, "gemini-helium", "low", "http://127.0.0.1:1")
    with pytest.raises(TemporaryModelError):
        await model.generate(REQUEST)


async def test_blocked_reply_is_empty_text(google) -> None:
    google.body = json.dumps({"id": "", "status": "failed", "steps": []})
    assert await google.model().generate(REQUEST) == ModelReply("", 0)


async def test_key_and_prompt_stay_out_of_errors_and_logs(google, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    google.status, google.body = 403, error("permission_denied", f"Bad key {KEY}")
    with pytest.raises(ModelUnavailable) as caught:
        await google.model().generate(REQUEST)
    ours = [r.getMessage() for r in caplog.records if r.name.startswith("analyst")]
    assert ours == ["Gemini refused the request: 403 permission_denied"]
    for text in (str(caught.value), caplog.text):
        assert KEY not in text
        assert REQUEST.prompt not in text
