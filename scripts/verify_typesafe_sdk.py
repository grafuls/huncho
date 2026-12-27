#!/usr/bin/env python3
"""Live compatibility check for the TypeSafe Python SDK against huncho serve.

The script starts throwaway mock-authorization servers on loopback ports and
checks that the SDK maps huncho's detail-envelope errors to its exception
classes. It skips cleanly when typesafe-sdk is not installed, so it can run
on machines without the optional dependency.
"""
import contextlib
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

try:
    from typesafe_sdk import (
        Choice,
        RetryPolicy,
        TypeSafeAuthenticationError,
        TypeSafeBadRequestError,
        TypeSafeClient,
        TypeSafeInternalServerError,
        TypeSafeRateLimitError,
        TypeSafeUnprocessableEntityError,
    )
    SDK_AVAILABLE = True
except ImportError:
    SDK_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]
AUTH_TOKEN = "typesafe-sdk-check-token"


def find_binary():
    configured = os.environ.get("HUNCHO_BIN")
    if configured:
        return Path(configured)
    for profile in ("debug", "release"):
        candidate = ROOT / "target" / profile / "huncho"
        if candidate.is_file():
            return candidate
    return None


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_command(binary, port, *extra):
    return [
        str(binary),
        "serve",
        "--mock",
        "--bind",
        f"127.0.0.1:{port}",
        "--auth-token",
        AUTH_TOKEN,
        *extra,
    ]


def wait_for_health(base_url, timeout=15.0):
    deadline = time.monotonic() + timeout
    request = urllib.request.Request(
        f"{base_url}/health",
        headers={"Authorization": f"Bearer {AUTH_TOKEN}"},
    )
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(request, timeout=1.0) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.05)
    raise RuntimeError("huncho serve did not become healthy")


@contextlib.contextmanager
def running_server(binary, *extra):
    port = free_port()
    with tempfile.TemporaryFile(mode="w+") as log:
        process = subprocess.Popen(
            server_command(binary, port, *extra),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        base_url = f"http://127.0.0.1:{port}"
        try:
            wait_for_health(base_url)
            yield base_url
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            log.seek(0)
            output = log.read()
        if process.returncode not in (0, -15) and "did not become healthy" in output:
            raise RuntimeError(output)


def pick_question():
    return {"q": Choice(instructions="pick an option", criteria={"a": None, "b": None})}


def capture(exception_type, operation, label):
    try:
        operation()
    except exception_type as error:
        return error
    raise AssertionError(f"{label}: expected {exception_type.__name__}")


def check_sdk(binary):
    results = {}

    with running_server(binary) as base_url:
        client = TypeSafeClient(
            api_key=AUTH_TOKEN, base_url=base_url, compression=False
        )
        question = pick_question()

        error = capture(
            TypeSafeBadRequestError,
            lambda: client.system_one(
                state="hello",
                questions=question,
                model="mock",
                extra_body={"images": ["unsupported"]},
            ),
            "400",
        )
        assert error.status == 400, error.status
        assert error.body["detail"]["code"] == "unsupported_media", error.body
        results["400"] = type(error).__name__

        bad_auth = TypeSafeClient(
            api_key="wrong-token", base_url=base_url, compression=False
        )
        error = capture(
            TypeSafeAuthenticationError,
            lambda: bad_auth.system_one(
                state="hello", questions=question, model="mock"
            ),
            "401",
        )
        assert error.status == 401, error.status
        assert error.body["detail"]["code"] == "unauthorized", error.body
        results["401"] = type(error).__name__

        error = capture(
            TypeSafeUnprocessableEntityError,
            lambda: client.system_one(
                state="hello", questions=question, model="unknown-model"
            ),
            "422",
        )
        assert error.status == 422, error.status
        detail = error.body["detail"]
        assert isinstance(detail, list) and detail, error.body
        assert detail[0]["loc"] == ["body", "model"], detail[0]
        assert detail[0]["type"] == "model_not_found", detail[0]
        assert detail[0]["ctx"]["code"] == "model_not_found", detail[0]
        results["422"] = type(error).__name__

        success = client.system_one(
            state="hello", questions=question, model="mock"
        )
        assert success.answers["q"].type == "choice"
        results["200"] = "ok"

    with running_server(binary, "--rate-limit-per-minute", "1") as base_url:
        client = TypeSafeClient(
            api_key=AUTH_TOKEN, base_url=base_url, compression=False
        )
        question = pick_question()
        client.system_one(state="hello", questions=question, model="mock")
        error = capture(
            TypeSafeRateLimitError,
            lambda: client.system_one(
                state="hello",
                questions=question,
                model="mock",
                retry=RetryPolicy(max_retries=0),
            ),
            "429",
        )
        assert error.status == 429, error.status
        assert error.body["detail"]["code"] == "rate_limited", error.body
        assert error.retry_after_ms and error.retry_after_ms > 0, error.retry_after_ms
        results["429"] = type(error).__name__

    with running_server(binary, "--max-queued-per-model", "0") as base_url:
        client = TypeSafeClient(
            api_key=AUTH_TOKEN, base_url=base_url, compression=False
        )
        options = {f"opt{index}": None for index in range(255)}
        questions = {
            f"q{index}": Choice(instructions="pick one", criteria=options)
            for index in range(500)
        }
        state = " ".join(["word"] * 4000)
        barrier = threading.Barrier(8)
        outcomes = []
        lock = threading.Lock()

        def worker():
            barrier.wait()
            try:
                response = client.system_one(
                    state=state,
                    questions=questions,
                    model="mock",
                    retry=RetryPolicy(max_retries=0),
                    timeout=60,
                )
                with lock:
                    outcomes.append(("ok", response.model))
            except Exception as error:  # noqa: BLE001 - classified below
                with lock:
                    outcomes.append((error, getattr(error, "status", None)))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        overload = next(
            (item for item in outcomes if isinstance(item[0], Exception)),
            None,
        )
        assert overload is not None, outcomes
        error = overload[0]
        assert isinstance(error, TypeSafeInternalServerError), type(error)
        assert error.status == 529, error.status
        assert error.body["detail"]["code"] == "queue_full", error.body
        results["529"] = type(error).__name__

    assert 529 in RetryPolicy().http_statuses, "529 must be retried as generic 5xx"
    results["529_retried"] = True
    return results


def main():
    if not SDK_AVAILABLE:
        print("skipped: typesafe-sdk is not installed")
        return 0
    binary = find_binary()
    if binary is None:
        print("skipped: build huncho (cargo build -p huncho-cli --bin huncho) first")
        return 0
    results = check_sdk(binary)
    for label, outcome in results.items():
        print(f"ok {label}: {outcome}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
