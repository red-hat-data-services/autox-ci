"""Parametrized functional tests for Documents Indexing pipeline on RHOAI.

Test scenarios are defined in configs/indexing_test_configs.json. Local datasets are uploaded
to S3 before the session and deleted afterward. Filter by tags
with AUTORAG_FUNCTIONAL_TESTS_TAGS (e.g. smoke, remote::milvus, negative).

Passing criteria for positive scenarios:
- Pipeline run finishes with SUCCEEDED status within timeout
- indexing_report.json artifact is present in S3 (when RHOAI_TEST_ARTIFACTS_BUCKET is set)
- All discovered documents were indexed without failures
- At least one chunk was produced
- Report settings match the submitted pipeline arguments

Passing criteria for negative scenarios:
- Pipeline run finishes with FAILED status within capped timeout
- At least one of the expected_failing_task names appears in the run's failed tasks
"""

import logging
import os
import time

import pytest

from autox_tests.lib.k8s_utils import add_kubeconfig_to_config
from autox_tests.lib.s3_data import list_s3_objects, read_s3_json

from .conftest import get_indexing_functional_config, scenario_params
from .configs.configs import IndexingTestConfig, get_indexing_configs_for_run
from autox_tests.lib.kfp_run_state import _get_run_state, _run_failed, _run_succeeded
from .utils import (
    _collect_failure_details,
    _get_failed_task_names,
    _run_pipeline_and_wait,
)

logger = logging.getLogger(__name__)

INDEXING_FUNCTIONAL_CONFIG = get_indexing_functional_config()

_EXPECTED_FAIL_TIMEOUT_CAP = 600

# Vector backends the pipeline can auto-detect from the vector-DB secret.
_SUPPORTED_VECTOR_PROVIDERS = frozenset({"milvus", "neo4j", "pgvector", "chroma"})


def _fetch_indexing_report(
    s3_client,
    env_config: dict,
    pipeline_run_target,
    run_id: str,
    test_id: str,
) -> dict | None:
    """Download and parse indexing_report.json from S3; return None and warn if unavailable."""
    bucket = (env_config or {}).get("s3_bucket_artifacts")
    if not s3_client or not bucket:
        logger.warning(
            "[%s] S3 client or artifact bucket not configured — skipping artifact assertions",
            test_id,
        )
        return None

    prefix = f"{pipeline_run_target.artifact_prefix}/{run_id}"
    try:
        objects = list_s3_objects(s3_client, bucket, prefix)
    except Exception as exc:
        pytest.fail(
            f"[{test_id}] Failed to list S3 artifacts under s3://{bucket}/{prefix}: {exc}"
        )

    report_key = next(
        (
            obj["Key"] for obj in objects
            if obj["Key"].rsplit("/", 1)[-1] in {"indexing_report", "indexing_report.json"}
        ),
        None,
    )
    if report_key is None:
        pytest.fail(
            f"[{test_id}] indexing_report artifact not found in s3://{bucket}/{prefix}; "
            f"found keys: {[o['Key'] for o in objects]}"
        )

    report = read_s3_json(s3_client, bucket, report_key)
    if report is None:
        pytest.fail(f"[{test_id}] Failed to download/parse s3://{bucket}/{report_key}")
    return report


def _assert_indexing_report(report: dict, test_config: IndexingTestConfig, arguments: dict) -> None:
    """Assert correctness of the indexing_report.json produced by the pipeline."""
    tid = test_config.id
    vsb = report.get("settings", {}).get("store_binding", {})
    chk = report.get("settings", {}).get("chunking", {})
    emb = report.get("settings", {}).get("embedding", {})

    logger.info(
        "[%s] indexing_report: total_documents=%s completed=%s failed=%s total_chunks=%s "
        "collection_name=%r provider_type=%r embedding_model=%r "
        "chunk_size=%s chunk_overlap=%s",
        tid,
        report.get("total_documents"),
        report.get("completed"),
        report.get("failed"),
        report.get("total_chunks"),
        vsb.get("collection_name"),
        vsb.get("provider_type"),
        emb.get("model_id"),
        chk.get("chunk_size"),
        chk.get("chunk_overlap"),
    )

    assert report.get("total_documents", 0) > 0, (
        f"[{tid}] total_documents is 0 — documents_discovery or text_extraction produced no output"
    )
    failed = report.get("failed")
    assert failed is not None, (
        f"[{tid}] indexing_report missing 'failed' field — report may be malformed"
    )
    assert failed == 0, (
        f"[{tid}] {failed} document(s) failed indexing: "
        + str([e for e in report.get("documents", []) if e.get("status") == "failed"])
    )
    assert report.get("total_chunks", 0) > 0, (
        f"[{tid}] total_chunks is 0 — chunker produced no output for any document"
    )

    assert vsb.get("collection_name"), (
        f"[{tid}] collection_name is empty — vector store collection was not created"
    )
    provider_type = vsb.get("provider_type")
    assert provider_type in _SUPPORTED_VECTOR_PROVIDERS, (
        f"[{tid}] provider_type {provider_type!r} not in supported "
        f"{sorted(_SUPPORTED_VECTOR_PROVIDERS)} — vector backend was not auto-detected "
        "from the vector-DB secret"
    )
    expected_provider = test_config.expected_vector_provider or (
        os.getenv("AUTORAG_EXPECTED_VECTOR_PROVIDER") or ""
    ).strip().lower()
    if expected_provider:
        assert provider_type == expected_provider, (
            f"[{tid}] provider_type mismatch: got {provider_type!r}, "
            f"expected {expected_provider!r}"
        )

    expected_model_id = arguments["embedding_model_id"]
    assert emb.get("model_id") == expected_model_id, (
        f"[{tid}] embedding model_id mismatch: got {emb.get('model_id')!r}, "
        f"expected {expected_model_id!r}"
    )
    if test_config.use_direct_models:
        assert provider_type in {"milvus", "pgvector"}, (
            f"[{tid}] Expected Milvus or PGVector for direct vector indexing, got {provider_type!r}"
        )
        assert report.get("completed") == report["total_documents"], (
            f"[{tid}] Completed {report.get('completed')} of {report['total_documents']} documents"
        )
        binding = emb.get("binding") or {}
        expected_binding = {
            "type": "direct",
            "secret_name": arguments["embedding_model_secret_name"],
        }
        for field, expected in expected_binding.items():
            assert binding.get(field) == expected, (
                f"[{tid}] Embedding binding {field}: got {binding.get(field)!r}, expected {expected!r}"
            )
        assert binding.get("base_url"), f"[{tid}] Direct embedding binding is missing its endpoint URL"

    if test_config.chunk_size is not None:
        assert chk.get("chunk_size") == test_config.chunk_size, (
            f"[{tid}] chunk_size mismatch: got {chk.get('chunk_size')!r}, "
            f"expected {test_config.chunk_size!r}"
        )

    if test_config.chunk_overlap is not None:
        assert chk.get("chunk_overlap") == test_config.chunk_overlap, (
            f"[{tid}] chunk_overlap mismatch: got {chk.get('chunk_overlap')!r}, "
            f"expected {test_config.chunk_overlap!r}"
        )


@pytest.mark.autorag
@pytest.mark.indexing
@pytest.mark.skipif(
    INDEXING_FUNCTIONAL_CONFIG is None,
    reason=(
        "Indexing pipeline env incomplete "
        "(RHOAI_URL or RHOAI_KFP_URL, RHOAI_TOKEN, INPUT_DATA_BUCKET_NAME, "
        "VECTOR_DB_SECRET_NAME; see autox_tests/.env.rag.example)"
    ),
)
class TestAutoRAGIndexingFunctional:
    """Functional tests for the Documents Indexing pipeline."""

    @pytest.mark.negative
    @pytest.mark.parametrize(
        "test_config",
        scenario_params(get_indexing_configs_for_run("negative"), INDEXING_FUNCTIONAL_CONFIG),
    )
    def test_indexing_pipeline_functional_negative(
        self,
        test_config: IndexingTestConfig,
        indexing_functional_env_config,
        kfp_client_indexing_functional,
        indexing_pipeline_run_target,
        pipeline_run_timeout,
        s3_cleanup_tracker,
        rhoai_cluster_kubeconfig,
    ):
        """Submit pipeline with injected fault; assert FAILED within capped timeout."""
        if not kfp_client_indexing_functional:
            pytest.fail("Indexing pipeline functional test prerequisites not available")

        arguments = test_config.get_pipeline_arguments(indexing_functional_env_config)
        timeout = min(pipeline_run_timeout, _EXPECTED_FAIL_TIMEOUT_CAP)

        start = time.monotonic()
        run_id, detail = _run_pipeline_and_wait(
            kfp_client_indexing_functional,
            indexing_pipeline_run_target,
            arguments,
            timeout,
        )
        elapsed = time.monotonic() - start
        bucket = (indexing_functional_env_config or {}).get("s3_bucket_artifacts")
        if bucket:
            s3_cleanup_tracker.track_artifact_prefix(
                bucket, f"{indexing_pipeline_run_target.artifact_prefix}/{run_id}"
            )
        state = _get_run_state(detail)
        failed_task_names = _get_failed_task_names(
            kfp_client_indexing_functional,
            run_id,
            config=add_kubeconfig_to_config(
                indexing_functional_env_config, rhoai_cluster_kubeconfig
            ),
        )

        logger.info(
            "[%s] run_id=%s state=%s elapsed=%.1fs failed_tasks=%s expected=%s",
            test_config.id,
            run_id,
            state,
            round(elapsed, 1),
            failed_task_names,
            test_config.expected_failing_task,
        )

        failure_details = _collect_failure_details(
            kfp_client_indexing_functional,
            run_id,
            config=add_kubeconfig_to_config(
                indexing_functional_env_config, rhoai_cluster_kubeconfig
            ),
        )
        logger.info(failure_details)

        if "POD LOGS FOR FAILED PODS:" not in failure_details:
            logger.warning("Pod logs not collected for run %s — check k8s connectivity", run_id)

        assert _run_failed(detail), (
            f"[{test_config.id}] Pipeline run {run_id} expected FAILED but got {state}"
        )

        if test_config.expected_failing_task:
            matched = any(t in failed_task_names for t in test_config.expected_failing_task)
            assert matched, (
                f"[{test_config.id}] Expected one of {test_config.expected_failing_task} to fail; "
                f"actual failed tasks: {failed_task_names}"
            )

    @pytest.mark.positive
    @pytest.mark.parametrize(
        "test_config",
        scenario_params(get_indexing_configs_for_run("positive"), INDEXING_FUNCTIONAL_CONFIG),
    )
    def test_indexing_pipeline_functional_positive(
        self,
        test_config: IndexingTestConfig,
        indexing_functional_env_config,
        kfp_client_indexing_functional,
        indexing_pipeline_run_target,
        pipeline_run_timeout,
        s3_cleanup_tracker,
        s3_client_indexing_functional,
        rhoai_cluster_kubeconfig,
    ):
        """Submit indexing pipeline run; assert SUCCEEDED and validate indexing_report artifact.

        Positive passing criteria:
        - Pipeline run finishes with SUCCEEDED status within timeout
        - indexing_report.json artifact is present in S3
        - All discovered documents were indexed (failed == 0)
        - At least one chunk was produced (total_chunks > 0)
        - Settings in the report match the pipeline arguments (provider, embedding model,
          chunking params when explicitly set)
        - A vector store collection name was assigned by the pipeline
        """
        if not kfp_client_indexing_functional:
            pytest.fail("Indexing pipeline functional test prerequisites not available")

        arguments = test_config.get_pipeline_arguments(indexing_functional_env_config)
        bucket = indexing_functional_env_config.get("s3_bucket_artifacts")
        if test_config.use_direct_models and (not s3_client_indexing_functional or not bucket):
            pytest.fail("Direct indexing report validation requires S3 access and RHOAI_TEST_ARTIFACTS_BUCKET")

        start = time.monotonic()
        run_id, detail = _run_pipeline_and_wait(
            kfp_client_indexing_functional,
            indexing_pipeline_run_target,
            arguments,
            pipeline_run_timeout,
        )
        elapsed = time.monotonic() - start
        if bucket:
            s3_cleanup_tracker.track_artifact_prefix(
                bucket, f"{indexing_pipeline_run_target.artifact_prefix}/{run_id}"
            )
        state = _get_run_state(detail)

        logger.info(
            "[%s] run_id=%s state=%s elapsed=%.1fs",
            test_config.id,
            run_id,
            state,
            round(elapsed, 1),
        )

        if not _run_succeeded(detail):
            failure_info = _collect_failure_details(
                kfp_client_indexing_functional,
                run_id,
                config=add_kubeconfig_to_config(
                    indexing_functional_env_config, rhoai_cluster_kubeconfig
                ),
            )
            pytest.fail(
                f"[{test_config.id}] Pipeline run {run_id} expected SUCCEEDED but got "
                f"{state}{failure_info}"
            )

        report = _fetch_indexing_report(
            s3_client_indexing_functional,
            indexing_functional_env_config,
            indexing_pipeline_run_target,
            run_id,
            test_config.id,
        )
        if report is not None:
            _assert_indexing_report(report, test_config, arguments)
