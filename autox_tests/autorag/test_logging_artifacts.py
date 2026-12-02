"""AutoRAG coverage for persistent AutoX test artifacts."""

from autox_tests.lib.test_logging_contract import (
    verify_logging_artifacts,
    verify_protocol_retries,
    verify_retry_layout,
)


def test_autorag_logging_artifacts(pytester, tmp_path):
    verify_logging_artifacts(pytester, tmp_path)


def test_autorag_logging_retry_layout(tmp_path):
    verify_retry_layout(tmp_path)


def test_autorag_logging_protocol_retries(pytester, tmp_path):
    verify_protocol_retries(pytester, tmp_path)
