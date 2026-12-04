"""AutoRAG coverage for persistent AutoX test artifacts."""

import pytest

from autox_tests.lib.test_logging_contract import (
    verify_attempt_status,
    verify_logging_artifacts,
    verify_protocol_retries,
    verify_repeated_run_isolation,
    verify_retry_layout,
)

pytestmark = pytest.mark.config


def test_autorag_logging_artifacts(pytester, tmp_path):
    verify_logging_artifacts(pytester, tmp_path)


def test_autorag_logging_retry_layout(tmp_path):
    verify_retry_layout(tmp_path)


def test_autorag_logging_protocol_retries(pytester, tmp_path):
    verify_protocol_retries(pytester, tmp_path)


def test_autorag_logging_repeated_run_isolation(pytester, tmp_path):
    verify_repeated_run_isolation(pytester, tmp_path)


def test_autorag_logging_attempt_status():
    verify_attempt_status()
