"""Unit tests: credentials must never reach pytest output or logs."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from autox_tests.lib.redaction import (
    REDACTED,
    SecretStr,
    install_log_redaction,
    redact_report,
    redact_text,
    register_secret,
    restore_log_redaction,
)

SECRET = "sha256~unit-test-secret-value"

# Unit tests for the reporting layer, not cluster-backed functional scenarios.
# The ``config`` marker keeps them out of ``run_tests.sh --suite automl``,
# which selects ``-m "not config"`` for the functional suites.
pytestmark = pytest.mark.config


class _StubReport:
    """Mimics ``_pytest.reports.TestReport``: captured views derive from sections."""

    def __init__(self, secret: str) -> None:
        self.longrepr = f"automl_functional_config = {{'rhoai_token': '{secret}'}}"
        self.sections = [
            ("Captured stdout call", f"printed token {secret}"),
            ("Captured log call", f"INFO token={secret}"),
        ]

    @property
    def capstdout(self) -> str:
        return "".join(
            content
            for title, content in self.sections
            if title == "Captured stdout call"
        )

    @property
    def caplog(self) -> str:
        return "".join(
            content for title, content in self.sections if title == "Captured log call"
        )


def test_redact_text_removes_registered_secret() -> None:
    register_secret(SECRET)

    assert SECRET not in redact_text(f"config={{'rhoai_token': '{SECRET}'}}")
    assert REDACTED in redact_text(SECRET)


def test_redact_text_uses_environment(monkeypatch) -> None:
    monkeypatch.setenv("RHOAI_TOKEN", SECRET)

    assert redact_text(f"Bearer {SECRET}") == f"Bearer {REDACTED}"


def test_redact_text_handles_pytest_truncation(monkeypatch) -> None:
    secret = "sha256~abcdefghijklmnopqrstuvwxyz0123456789"
    monkeypatch.setenv("RHOAI_TOKEN", secret)
    # pytest renders long reprs as head + "..." + tail.
    truncated = f"{{'rhoai_token': '{secret[:12]}...{secret[-12:]}'}}"

    redacted = redact_text(truncated)

    assert secret[:12] not in redacted
    assert secret[-12:] not in redacted
    assert REDACTED in redacted


def test_redact_text_ignores_short_values(monkeypatch) -> None:
    monkeypatch.setenv("RHOAI_TOKEN", "token")

    assert redact_text("a token appears here") == "a token appears here"


def test_redact_report_scrubs_every_channel() -> None:
    register_secret(SECRET)
    report = _StubReport(SECRET)

    redact_report(report)

    assert isinstance(report.longrepr, str)
    assert SECRET not in report.longrepr
    assert SECRET not in report.capstdout
    assert SECRET not in report.caplog
    assert SECRET not in report.sections[0][1]


def test_secret_str_masks_repr_only() -> None:
    secret = SecretStr(SECRET)

    assert repr(secret) == f"'{REDACTED}'"
    assert repr({"rhoai_token": secret}) == f"{{'rhoai_token': '{REDACTED}'}}"
    assert str(secret) == SECRET
    assert secret == SECRET


def test_install_log_redaction_is_idempotent() -> None:
    install_log_redaction()
    installed = logging.getLogRecordFactory()

    install_log_redaction()

    assert logging.getLogRecordFactory() is installed


def test_install_log_redaction_scrubs_new_records(monkeypatch) -> None:
    monkeypatch.setenv("RHOAI_TOKEN", SECRET)
    install_log_redaction()

    record = logging.getLogRecordFactory()(
        "test", logging.INFO, __file__, 1, "token=%s", (SECRET,), None
    )

    assert SECRET not in record.getMessage()
    assert REDACTED in record.getMessage()


def test_redact_text_handles_head_only_truncation(monkeypatch) -> None:
    """pytest prints long fixture values as ``head...`` and drops the tail."""
    monkeypatch.setenv("RHOAI_TOKEN", SECRET)
    leaked = f"{{'rhoai_token': '{SECRET[:20]}...'}}"

    redacted = redact_text(leaked)

    assert SECRET[:20] not in redacted
    assert SECRET[:12] not in redacted
    assert REDACTED in redacted


def test_redact_text_preserves_unrelated_text(monkeypatch) -> None:
    monkeypatch.setenv("RHOAI_TOKEN", SECRET)
    text = f"head={SECRET[:16]} KEEP_THIS_MIDDLE_MESSAGE tail={SECRET[-16:]}"

    redacted = redact_text(text)

    assert "KEEP_THIS_MIDDLE_MESSAGE" in redacted
    assert SECRET[:16] not in redacted
    assert SECRET[-16:] not in redacted


def test_redact_report_scrubs_truncated_config_repr(monkeypatch) -> None:
    """Reproduces the leaking ``automl_functional_config = {...}`` failure line."""
    monkeypatch.setenv("RHOAI_TOKEN", SECRET)
    report = _StubReport(SECRET)
    report.longrepr = (
        "automl_functional_config = {'rhoai_url': 'https://api', "
        f"'rhoai_token': '{SECRET[:20]}...', "
        "'rhoai_project': 'automl-integration-test'}}"
    )

    redact_report(report)

    assert SECRET[:12] not in report.longrepr
    assert "automl-integration-test" in report.longrepr


def test_log_record_exc_info_is_redacted(monkeypatch) -> None:
    monkeypatch.setenv("RHOAI_TOKEN", SECRET)
    install_log_redaction()
    try:
        raise ValueError(f"auth failed token={SECRET}")
    except ValueError:
        record = logging.getLogRecordFactory()(
            "test", logging.ERROR, __file__, 1, "task failed", (), sys.exc_info()
        )

    rendered = logging.Formatter("%(message)s").format(record)

    assert SECRET not in rendered
    assert REDACTED in rendered


class _SkipStubReport:
    """Mimics a skipped ``TestReport``: longrepr is ``(path, lineno, reason)``."""

    def __init__(self, secret: str) -> None:
        self.longrepr = ("autox_tests/test_x.py", 12, f"skipped: token {secret}")
        self.sections: list[tuple[str, str]] = []


def test_redact_report_preserves_skip_tuple_shape(monkeypatch) -> None:
    """The JUnit writer and ``-rs`` summary require the 3-tuple, not a string."""
    monkeypatch.setenv("RHOAI_TOKEN", SECRET)
    report = _SkipStubReport(SECRET)

    redact_report(report)

    assert isinstance(report.longrepr, tuple)
    assert len(report.longrepr) == 3
    path, lineno, reason = report.longrepr
    assert path == "autox_tests/test_x.py"
    assert lineno == 12
    assert SECRET not in reason
    assert REDACTED in reason


def test_redact_report_leaves_clean_skip_reason_untouched(monkeypatch) -> None:
    monkeypatch.setenv("RHOAI_TOKEN", SECRET)
    report = _SkipStubReport("benign")
    original = report.longrepr

    redact_report(report)

    assert report.longrepr == original
    assert isinstance(report.longrepr, tuple)


def test_redact_text_redacts_escaped_repr(monkeypatch) -> None:
    """``repr`` doubles backslashes; the escaped form must be scrubbed too."""
    secret = "p@ss\\word!"
    monkeypatch.setenv("NEO4J_PASSWORD", secret)
    escaped = f"password={secret!r}"
    assert "\\\\" in escaped  # sanity: repr doubled the backslash

    redacted = redact_text(escaped)

    assert secret not in redacted
    assert secret.replace("\\", "\\\\") not in redacted
    assert REDACTED in redacted


def test_redact_text_keeps_raw_value_redaction(monkeypatch) -> None:
    secret = "p@ss\\word!"
    monkeypatch.setenv("NEO4J_PASSWORD", secret)

    redacted = redact_text(f"password={secret}")

    assert secret not in redacted
    assert REDACTED in redacted


def _credential_with_backslash(index: int) -> str:
    """Return ``SECRET`` with a backslash inserted at ``index``.

    Derived from the existing constant rather than a new high-entropy literal so
    commit secret scanners do not flag the test fixture.
    """
    return SECRET[:index] + "\\" + SECRET[index:]


def test_redact_text_handles_escaped_head_truncation(monkeypatch) -> None:
    """A truncated repr keeps escaped backslashes in the head fragment.

    The backslash sits near the start of the value.
    """
    secret = _credential_with_backslash(7)
    monkeypatch.setenv("RHOAI_TOKEN", secret)
    escaped = repr(secret)[1:-1]
    head = escaped[:24]
    leaked = f"{{'rhoai_token': '{head}...'}}"
    assert "\\\\" in head  # sanity: the backslash is escaped in the head

    redacted = redact_text(leaked)

    assert head not in redacted
    assert escaped[:13] not in redacted
    assert REDACTED in redacted


def test_redact_text_handles_escaped_tail_truncation(monkeypatch) -> None:
    """A ``...tail`` fragment can also carry an escaped backslash.

    The backslash sits near the end of the value.
    """
    secret = _credential_with_backslash(len(SECRET) - 8)
    monkeypatch.setenv("RHOAI_TOKEN", secret)
    escaped = repr(secret)[1:-1]
    tail = escaped[-24:]
    leaked = f"{{'rhoai_token': '...{tail}'}}"
    assert "\\\\" in tail

    redacted = redact_text(leaked)

    assert tail not in redacted
    assert escaped[-13:] not in redacted
    assert REDACTED in redacted


_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_collection_error_redacted_in_terminal_and_junit(
    tmp_path: Path,
) -> None:
    """Import errors must be masked before the JUnit plugin captures them.

    The JUnit plugin stringifies ``report.longrepr`` inside its own
    ``pytest_collectreport`` hook, so this guards the ``tryfirst`` ordering in
    ``autox_tests/conftest.py`` by checking the terminal *and* the XML.
    """
    secret = "sha256~subprocess-collect-secret-9f3a"
    test_file = tmp_path / "test_collect_secret.py"
    test_file.write_text(
        "import os\n\n"
        'raise RuntimeError("import boom " + os.environ["RHOAI_TOKEN"])\n',
        encoding="utf-8",
    )
    junit = tmp_path / "junit.xml"
    env = {**os.environ, "RHOAI_TOKEN": secret, "PYTHONPATH": str(_REPO_ROOT)}
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_CURRENT_TEST", None)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(test_file),
            "-p",
            "autox_tests.conftest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit}",
        ],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    combined = result.stdout + result.stderr
    assert result.returncode != 0
    assert secret not in combined, combined
    assert REDACTED in combined

    xml = junit.read_text(encoding="utf-8")
    assert secret not in xml, xml
    assert REDACTED in xml


def test_redact_report_keeps_structured_crash_info() -> None:
    """Redacting a failure repr must keep ``reprcrash`` intact.

    The terminal short summary, ``--tb=line`` and the JUnit ``message``
    attribute read ``longrepr.reprcrash`` directly, so replacing the repr with
    a plain string degrades all three even though the credential is gone.
    """
    from _pytest._code.code import (
        ReprEntry,
        ReprExceptionInfo,
        ReprFileLocation,
        ReprFuncArgs,
        ReprLocals,
        ReprTraceback,
    )

    register_secret(SECRET)
    message = f"AssertionError: boom {SECRET}"
    entry = ReprEntry(
        lines=[f"E   {message}"],
        reprfuncargs=ReprFuncArgs([("token", repr(SECRET))]),
        reprlocals=ReprLocals([f"token = '{SECRET}'"]),
        reprfileloc=ReprFileLocation("test_x.py", 3, message),
        style="long",
    )
    traceback = ReprTraceback(
        reprentries=[entry], extraline=f"extra {SECRET}", style="long"
    )
    info = ReprExceptionInfo(
        reprtraceback=traceback,
        reprcrash=ReprFileLocation("test_x.py", 3, message),
    )
    info.addsection("Captured log call", f"token={SECRET}")
    report = _StubReport(SECRET)
    report.longrepr = info
    report.sections = []

    redact_report(report)

    assert report.longrepr is info
    assert info.reprcrash is not None
    assert SECRET not in str(info)
    assert SECRET not in info.reprcrash.message
    assert info.reprcrash.message.startswith("AssertionError: boom ")
    assert REDACTED in info.reprcrash.message


def test_failure_summary_and_junit_keep_reprcrash(tmp_path: Path) -> None:
    """A failing test's summary, ``--tb=line`` and JUnit stay concise."""
    secret = "sha256~subprocess-failure-secret-4c1d"
    test_file = tmp_path / "test_fail_secret.py"
    test_file.write_text(
        "import os\n\n\n"
        "def test_fail():\n"
        '    assert False, "boom " + os.environ["RHOAI_TOKEN"]\n',
        encoding="utf-8",
    )
    junit = tmp_path / "junit.xml"
    env = {**os.environ, "RHOAI_TOKEN": secret, "PYTHONPATH": str(_REPO_ROOT)}
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_CURRENT_TEST", None)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            test_file.name,
            "-p",
            "autox_tests.conftest",
            "-q",
            "-rf",
            "--tb=line",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit.name}",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    combined = result.stdout + result.stderr
    assert result.returncode != 0
    assert secret not in combined, combined
    summary_line = re.search(
        r"FAILED .*test_fail_secret\.py::test_fail - (.*)", combined
    )
    assert summary_line is not None, combined
    assert summary_line.group(1).startswith("AssertionError: boom")
    # ``--tb=line`` renders one crash line, not the whole traceback.
    assert "def test_fail():" not in combined

    xml = junit.read_text(encoding="utf-8")
    assert secret not in xml, xml
    assert 'message="AssertionError: boom' in xml


def test_redact_report_redacts_exception_chain() -> None:
    """Every entry in an exception chain is scrubbed, chain shape intact."""
    from _pytest._code.code import (
        ExceptionChainRepr,
        ReprFileLocation,
        ReprTracebackNative,
    )

    register_secret(SECRET)
    first_tb = ReprTracebackNative([f"Traceback token={SECRET}\n"])
    first_crash = ReprFileLocation("test_x.py", 1, f"ValueError: {SECRET}")
    second_tb = ReprTracebackNative([f"Traceback token={SECRET}\n"])
    second_crash = ReprFileLocation("test_x.py", 2, f"RuntimeError: {SECRET}")
    info = ExceptionChainRepr(
        [(first_tb, first_crash, f"from {SECRET}"), (second_tb, second_crash, None)]
    )
    report = _StubReport(SECRET)
    report.longrepr = info
    report.sections = []

    redact_report(report)

    assert len(info.chain) == 2
    assert info.chain[1][0] is second_tb
    assert info.chain[1][1] is second_crash
    assert info.reprcrash is second_crash
    assert SECRET not in str(info)
    assert SECRET not in info.chain[0][2]


def test_restore_log_redaction_uninstalls_factory() -> None:
    install_log_redaction()
    assert getattr(logging.getLogRecordFactory(), "_autox_secret_redaction", False)

    restore_log_redaction()
    assert not getattr(logging.getLogRecordFactory(), "_autox_secret_redaction", False)

    # Leave the session-wide redaction installed for the remaining tests.
    install_log_redaction()
