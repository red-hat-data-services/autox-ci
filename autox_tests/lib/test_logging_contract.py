"""Shared assertions for the AutoX logging artifact contract."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest


pytestmark = pytest.mark.config


def _single_session_root(log_dir):
    session_dirs = [path for path in log_dir.iterdir() if path.is_dir()]
    assert len(session_dirs) == 1
    return session_dirs[0]


def verify_logging_artifacts(pytester, tmp_path) -> None:
    log_dir = tmp_path / "autox-logs"
    pytester._monkeypatch.setenv("RHOAI_TOKEN", "super-secret-token-value")
    pytester.makepyfile(
        """
        import logging

        import pytest

        from autox_tests.lib.test_logging import record_endpoint

        @pytest.fixture
        def teardown_output():
            yield
            print("teardown diagnostic")

        def test_passed(teardown_output):
            logging.info("token=super-secret-token-value")
            record_endpoint(
                method="GET",
                url="https://example.test/api?token=super-secret-token-value",
                duration_ms=12.5,
                status_code=200,
                service_name="example",
            )
            record_endpoint(
                method="GET",
                url="https://user:secret-password@example.test/path?token=value",
                duration_ms=15.0,
                status_code=200,
                service_name="example",
            )
            record_endpoint(
                method="GET",
                url="https://user:secret-password@[2001:db8::1]:8443/path",
                duration_ms=20.0,
                status_code=200,
                service_name="example",
            )

        def test_failed():
            assert False, "expected failure"
        """
    )

    result = pytester.runpytest_subprocess(
        "-p", "autox_tests.lib.test_logging", "--autox-log-dir", str(log_dir)
    )

    assert result.ret == 1
    session_dir = _single_session_root(log_dir)
    summary = json.loads((session_dir / "summary.json").read_text())
    assert summary["counts"] == {"passed": 1, "failed": 1, "skipped": 0}
    assert len(summary["tests"]) == 2

    test_dirs = sorted((session_dir / "tests").iterdir())
    assert len(test_dirs) == 2
    for test_dir in test_dirs:
        run_log = test_dir / "attempt-001" / "run.log"
        run_text = run_log.read_text()
        assert "RUN_START" in run_text
        assert "STAGE_SETUP" in run_text
        assert "STAGE_CALL" in run_text
        assert "STAGE_TEARDOWN" in run_text
        assert "RUN_END" in run_text

    failed_dir = next(path for path in test_dirs if "test_failed" in path.name)
    error_log = failed_dir / "attempt-001" / "error.log"
    error_text = error_log.read_text()
    assert error_text.count("Attempt: 1") == 1
    assert error_text.count("expected failure") == 2

    instrumentation = (session_dir / "instrumentation.jsonl").read_text()
    assert '"url": "https://example.test/api"' in instrumentation
    assert '"url": "https://example.test/path"' in instrumentation
    assert '"url": "https://[2001:db8::1]:8443/path"' in instrumentation
    assert "secret-password" not in instrumentation
    assert "super-secret-token-value" not in instrumentation
    passed_dir = next(path for path in test_dirs if "test_passed" in path.name)
    passed_run_log = passed_dir / "attempt-001" / "run.log"
    passed_run_text = passed_run_log.read_text()
    assert "teardown diagnostic" in passed_run_text
    assert "super-secret-token-value" not in passed_run_text
    assert "token=***REDACTED***" in passed_run_text
    assert "+00:00 [INFO]" in passed_run_text


def verify_protocol_retries(pytester, tmp_path) -> None:
    log_dir = tmp_path / "autox-retry-logs"
    pytester.makepyfile(
        retry_plugin="""
        def pytest_runtest_protocol(item, nextitem):
            from _pytest.runner import runtestprotocol

            runtestprotocol(item, nextitem=nextitem)
            runtestprotocol(item, nextitem=nextitem)
            return True
        """
    )
    pytester.makepyfile(
        """
        def test_retry():
            assert True
        """
    )

    result = pytester.runpytest_subprocess(
        "-p", "autox_tests.lib.test_logging", "-p", "retry_plugin",
        "--autox-log-dir", str(log_dir),
    )

    assert result.ret == 0
    session_dir = _single_session_root(log_dir)
    summary = json.loads((session_dir / "summary.json").read_text())
    assert summary["counts"] == {"passed": 1, "failed": 0, "skipped": 0}
    assert summary["retried_tests"] == 1
    assert summary["tests"][0]["attempts"] == 2
    assert any((session_dir / "tests").glob("*/attempt-001/run.log"))
    assert any((session_dir / "tests").glob("*/attempt-002/run.log"))


def verify_repeated_run_isolation(pytester, tmp_path) -> None:
    log_dir = tmp_path / "autox-repeated-logs"
    pytester.makepyfile(
        """
        def test_repeat():
            assert True
        """
    )

    for _ in range(2):
        result = pytester.runpytest_subprocess(
            "-p", "autox_tests.lib.test_logging",
            "--autox-log-dir", str(log_dir),
        )
        assert result.ret == 0

    session_dirs = [path for path in log_dir.iterdir() if path.is_dir()]
    assert len(session_dirs) == 2
    for session_dir in session_dirs:
        summary = json.loads((session_dir / "summary.json").read_text())
        assert summary["counts"] == {"passed": 1, "failed": 0, "skipped": 0}
        run_log = next((session_dir / "tests").glob("*/attempt-001/run.log"))
        assert run_log.read_text().count("RUN_START") == 1
        instrumentation = (session_dir / "instrumentation.jsonl").read_text()
        assert instrumentation.count('"event": "suite_start"') == 1


def verify_attempt_status() -> None:
    from autox_tests.lib.test_logging import TestAttempt, _attempt_status

    attempt = TestAttempt(
        nodeid="autox_tests/example.py::test_status",
        number=1,
        path=Path("unused"),
        started_at=datetime.now(UTC),
    )

    attempt.stages = {"setup": "skipped", "teardown": "error"}
    assert _attempt_status(attempt) == "failed"

    attempt.stages = {"setup": "skipped"}
    assert _attempt_status(attempt) == "skipped"

    attempt.stages = {"setup": "passed", "call": "passed", "teardown": "passed"}
    assert _attempt_status(attempt) == "passed"


def verify_retry_layout(tmp_path) -> None:
    from autox_tests.lib.test_logging import AutoXTestLogManager

    manager = AutoXTestLogManager(tmp_path)
    first = manager.start_attempt("autox_tests/example.py::test_retry")
    manager.end_attempt()
    second = manager.start_attempt("autox_tests/example.py::test_retry")
    manager.end_attempt()
    manager.close()

    assert first.number == 1
    assert second.number == 2
    assert (first.path / "run.log").is_file()
    assert (second.path / "run.log").is_file()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["retried_tests"] == 1
