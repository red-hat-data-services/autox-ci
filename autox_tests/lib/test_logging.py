"""Persistent, per-test logging artifacts for the AutoX pytest suites."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from autox_tests.lib.redaction import redact_text


pytestmark = pytest.mark.config


@dataclass
class TestAttempt:
    """State for one invocation of a test, including pytest reruns."""

    nodeid: str
    number: int
    path: Path
    started_at: datetime
    stages: dict[str, str] = field(default_factory=dict)
    duration_seconds: float = 0.0
    status: str = "passed"
    processed_report_ids: set[int] = field(default_factory=set)


class _AttemptLogHandler(logging.Handler):
    """Write redacted log records to the active test's run log."""

    def __init__(self, path: Path):
        super().__init__(level=logging.DEBUG)
        self.path = path

    def emit(self, record: logging.LogRecord) -> None:
        try:
            _append_text(self.path, self.format(record) + "\n")
        except Exception:
            self.handleError(record)


class _UTCFormatter(logging.Formatter):
    """Format application log records with the same UTC clock as lifecycle events."""

    def formatTime(
        self, record: logging.LogRecord, datefmt: str | None = None
    ) -> str:
        return datetime.fromtimestamp(record.created, UTC).isoformat(
            timespec="milliseconds"
        )


class AutoXTestLogManager:
    """Create and retain test logs in a stable artifact directory."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.tests_root = self.root / "tests"
        self.tests_root.mkdir(exist_ok=True)
        self.summary_path = self.root / "summary.json"
        self.instrumentation_path = self.root / "instrumentation.jsonl"
        self.started_at = _utc_now()
        self.ended_at: datetime | None = None
        self.current_attempt: TestAttempt | None = None
        self.attempt_counts: dict[str, int] = {}
        self.attempts: list[TestAttempt] = []
        self._attempt_handlers: list[_AttemptLogHandler] = []
        self._previous_root_level: int | None = None

    def start_attempt(self, nodeid: str) -> TestAttempt:
        number = self.attempt_counts.get(nodeid, 0) + 1
        self.attempt_counts[nodeid] = number
        path = self.tests_root / _test_directory_name(nodeid) / f"attempt-{number:03d}"
        path.mkdir(parents=True, exist_ok=True)
        attempt = TestAttempt(
            nodeid=nodeid,
            number=number,
            path=path,
            started_at=_utc_now(),
        )
        self.current_attempt = attempt
        self.attempts.append(attempt)
        self._log_event(
            path / "run.log",
            f"RUN_START test={nodeid!r} attempt={number}",
        )
        handler = _AttemptLogHandler(path / "run.log")
        handler.setFormatter(
            _UTCFormatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        root_logger = logging.getLogger()
        self._previous_root_level = root_logger.level
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(handler)
        self._attempt_handlers.append(handler)
        return attempt

    def end_attempt(self) -> None:
        attempt = self.current_attempt
        if attempt is None:
            return
        attempt.status = _attempt_status(attempt)
        self._remove_attempt_handler()
        if self._previous_root_level is not None:
            logging.getLogger().setLevel(self._previous_root_level)
            self._previous_root_level = None
        self.current_attempt = None
        self._log_event(
            attempt.path / "run.log",
            f"RUN_END status={attempt.status} duration_seconds={attempt.duration_seconds:.3f}",
        )

    def _remove_attempt_handler(self) -> None:
        if not self._attempt_handlers:
            return
        handler = self._attempt_handlers.pop()
        root_logger = logging.getLogger()
        root_logger.removeHandler(handler)
        if self._previous_root_level is not None:
            root_logger.setLevel(self._previous_root_level)
            self._previous_root_level = None
        handler.close()

    def log_test_start(self, nodeid: str) -> None:
        self._log_current(f"TEST_START test={nodeid!r}")

    def record_stage_report(self, report: pytest.TestReport) -> None:
        attempt = self.current_attempt
        if attempt is None:
            return
        report_id = id(report)
        if report_id in attempt.processed_report_ids:
            return
        attempt.processed_report_ids.add(report_id)
        outcome = report.outcome
        if outcome == "failed":
            outcome = "failed" if report.when == "call" else "error"
        attempt.stages[report.when] = outcome
        attempt.duration_seconds += float(report.duration)
        self._log_current(
            f"STAGE_{report.when.upper()} outcome={outcome} "
            f"duration_seconds={report.duration:.3f}"
        )
        for section_name, content in getattr(report, "sections", []):
            if content:
                self._log_current(
                    f"CAPTURED OUTPUT ({section_name})\n{content.rstrip()}"
                )
        if outcome in {"failed", "error"}:
            details = _format_longrepr(report.longrepr)
            _append_text(
                attempt.path / "error.log",
                f"Test: {attempt.nodeid}\n"
                f"Attempt: {attempt.number}\n"
                f"Stage: {report.when}\n"
                f"Outcome: {outcome}\n"
                f"Duration seconds: {report.duration:.3f}\n"
                f"Error:\n{details}\n\n",
            )
        if report.when == "teardown":
            self.end_attempt()

    def record_service_version(
        self, service_name: str, version: Any, *, test_id: str | None = None
    ) -> None:
        self._record_instrumentation(
            {
                "event": "service_version",
                "service_name": _safe_scalar(service_name),
                "version": _safe_scalar(version),
            },
            test_id=test_id,
        )

    def record_endpoint(
        self,
        *,
        method: str,
        url: str,
        duration_ms: float,
        status_code: int | None = None,
        service_name: str | None = None,
        test_id: str | None = None,
    ) -> None:
        event: dict[str, Any] = {
            "event": "endpoint",
            "method": _safe_scalar(method).upper(),
            "url": normalize_url(url),
            "duration_ms": round(float(duration_ms), 3),
        }
        if status_code is not None:
            event["status_code"] = int(status_code)
        if service_name:
            event["service_name"] = _safe_scalar(service_name)
        self._record_instrumentation(event, test_id=test_id)

    def record_service_endpoint(self, service_name: str, url: str) -> None:
        self._record_instrumentation(
            {
                "event": "service_endpoint",
                "service_name": _safe_scalar(service_name),
                "url": normalize_url(url),
            },
            test_id=None,
        )

    def _record_instrumentation(
        self, event: dict[str, Any], *, test_id: str | None
    ) -> None:
        attempt = self.current_attempt
        resolved_test_id = test_id or (attempt.nodeid if attempt else None)
        if resolved_test_id:
            event["test_id"] = resolved_test_id
        event["timestamp"] = _utc_now().isoformat()
        line = redact_text(json.dumps(event, sort_keys=True, default=str)) + "\n"
        _append_text(self.instrumentation_path, line)
        if attempt is not None:
            _append_text(attempt.path / "instrumentation.jsonl", line)

    def _log_current(self, message: str) -> None:
        if self.current_attempt is not None:
            self._log_event(self.current_attempt.path / "run.log", message)

    @staticmethod
    def _log_event(path: Path, message: str) -> None:
        timestamp = _utc_now().isoformat(timespec="milliseconds")
        _append_text(path, f"{timestamp} {message}\n")

    def write_summary(self) -> None:
        self.ended_at = self.ended_at or _utc_now()
        final_attempts = {
            attempt.nodeid: attempt for attempt in self.attempts
        }
        tests = []
        counts = {"passed": 0, "failed": 0, "skipped": 0}
        for nodeid in sorted(final_attempts):
            attempt = final_attempts[nodeid]
            tests.append(
                {
                    "test_id": nodeid,
                    "status": attempt.status,
                    "attempts": self.attempt_counts[nodeid],
                    "duration_seconds": round(attempt.duration_seconds, 3),
                    "artifact": str(attempt.path.relative_to(self.root)),
                }
            )
            counts[attempt.status] += 1
        summary = {
            "schema_version": 1,
            "start_time": self.started_at.isoformat(),
            "end_time": self.ended_at.isoformat(),
            "duration_seconds": round(
                (self.ended_at - self.started_at).total_seconds(), 3
            ),
            "counts": counts,
            "retried_tests": sum(value > 1 for value in self.attempt_counts.values()),
            "tests": tests,
        }
        self.summary_path.write_text(
            redact_text(json.dumps(summary, indent=2, sort_keys=True)) + "\n",
            encoding="utf-8",
        )

    def close(self) -> None:
        if self.current_attempt is not None:
            self.end_attempt()
        while self._attempt_handlers:
            self._remove_attempt_handler()
        self.write_summary()


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _append_text(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(redact_text(text))


def _log_event(path: Path, message: str) -> None:
    timestamp = _utc_now().isoformat(timespec="milliseconds")
    _append_text(path, f"{timestamp} {message}\n")


def _test_directory_name(nodeid: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", nodeid).strip("_.-")
    digest = hashlib.sha1(nodeid.encode("utf-8")).hexdigest()[:10]
    return f"{safe[:180]}__{digest}"


def _attempt_status(attempt: TestAttempt) -> str:
    if "skipped" in attempt.stages.values():
        return "skipped"
    if "failed" in attempt.stages.values() or "error" in attempt.stages.values():
        return "failed"
    return "passed"


def _format_longrepr(longrepr: Any) -> str:
    if longrepr is None:
        return "No failure details were reported."
    if isinstance(longrepr, tuple):
        try:
            return "\n".join(str(part) for part in longrepr)
        except Exception:
            return repr(longrepr)
    if isinstance(longrepr, str):
        return longrepr
    return str(longrepr)


def _safe_scalar(value: Any) -> str:
    return redact_text(str(value))


def normalize_url(url: str) -> str:
    """Return a credential-free URL without query parameters."""
    parsed = urlsplit(str(url))
    hostname = parsed.hostname or ""
    authority = f"[{hostname}]" if ":" in hostname else hostname
    try:
        if parsed.port is not None:
            authority = f"{authority}:{parsed.port}"
    except ValueError:
        return f"{parsed.scheme.lower()}://***REDACTED***"
    return urlunsplit(
        (parsed.scheme.lower(), authority, parsed.path, "", "")
    )


def record_service_version(
    service_name: str, version: Any, *, test_id: str | None = None
) -> None:
    """Record a service version in the active instrumentation artifacts."""
    if _active_manager:
        _active_manager.record_service_version(
            service_name, version, test_id=test_id
        )


def record_endpoint(
    *,
    method: str,
    url: str,
    duration_ms: float,
    status_code: int | None = None,
    service_name: str | None = None,
    test_id: str | None = None,
) -> None:
    """Record an endpoint invocation without credentials or query parameters."""
    if _active_manager:
        _active_manager.record_endpoint(
            method=method,
            url=url,
            duration_ms=duration_ms,
            status_code=status_code,
            service_name=service_name,
            test_id=test_id,
        )


def record_service_endpoint(service_name: str, url: str) -> None:
    """Record a service base endpoint without credentials or query parameters."""
    if _active_manager:
        _active_manager.record_service_endpoint(service_name, url)


def _manager(config: pytest.Config) -> AutoXTestLogManager | None:
    return getattr(config, "_autox_test_log_manager", None)


_active_manager: AutoXTestLogManager | None = None


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("autox test logging")
    group.addoption(
        "--autox-log-dir",
        action="store",
        default=None,
        metavar="PATH",
        help="Write persistent AutoX test artifacts to PATH.",
    )


def pytest_configure(config: pytest.Config) -> None:
    global _active_manager
    value = config.getoption("--autox-log-dir")
    if value:
        if getattr(config.option, "log_level", None) is None:
            config.option.log_level = "DEBUG"
        destination = Path(value)
        session_name = (
            f"session-{_utc_now().strftime('%Y%m%dT%H%M%S.%fZ')}-"
            f"{uuid.uuid4().hex[:8]}"
        )
        config._autox_test_log_manager = AutoXTestLogManager(
            destination / session_name
        )
        _active_manager = config._autox_test_log_manager


def pytest_sessionstart(session: pytest.Session) -> None:
    manager = _manager(session.config)
    if manager:
        _append_text(
            manager.instrumentation_path,
            json.dumps(
                {
                    "event": "suite_start",
                    "timestamp": _utc_now().isoformat(),
                }
            )
            + "\n",
        )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    manager = _manager(session.config)
    if manager:
        _append_text(
            manager.instrumentation_path,
            json.dumps(
                {
                    "event": "suite_end",
                    "timestamp": _utc_now().isoformat(),
                    "exit_status": int(exitstatus),
                }
            )
            + "\n",
        )
        manager.write_summary()


def pytest_unconfigure(config: pytest.Config) -> None:
    global _active_manager
    manager = _manager(config)
    if manager:
        manager.close()
        config._autox_test_log_manager = None
    if _active_manager is manager:
        _active_manager = None


def pytest_runtest_logstart(
    nodeid: str, location: tuple[str, int | None, str]
) -> None:
    if _active_manager:
        _active_manager.start_attempt(nodeid)
        _active_manager.log_test_start(nodeid)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if _active_manager:
        _active_manager.record_stage_report(report)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    manager = _manager(item.config)
    if manager is not None and (
        manager.current_attempt is None
        or manager.current_attempt.nodeid != item.nodeid
    ):
        manager.start_attempt(item.nodeid)
        manager.log_test_start(item.nodeid)
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(
    item: pytest.Item, nextitem: pytest.Item | None
) -> Generator[None, None, None]:
    manager = _manager(item.config)
    if manager is None:
        yield
        return
    try:
        yield
    finally:
        if (
            manager.current_attempt is not None
            and manager.current_attempt.nodeid == item.nodeid
        ):
            manager.end_attempt()


