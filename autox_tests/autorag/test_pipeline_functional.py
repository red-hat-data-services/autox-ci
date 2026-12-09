"""Parametrized functional tests for Documents RAG Optimization pipeline on RHOAI.

These tests require a Red Hat OpenShift AI (RHOAI) cluster with Data Science Pipelines
enabled, and environment variables set for cluster URL, credentials, and pipeline
parameters. When not set, tests are skipped. See autox_tests/.env.rag.example for required variables.

Test scenarios are defined in optimisation_test_configs.json and loaded via configs.py. Each
scenario specifies pipeline parameter overrides and an expected result (pass or fail).
Filter scenarios by tags with AUTORAG_FUNCTIONAL_TESTS_TAGS (e.g. smoke, milvus-lite).

Passing criteria for expected-pass tests (from RHAIENG-4142):
- Pipeline run finishes with status success
- At least 1 pattern is generated
- All desired artifacts exist (indexing notebook, inference notebook, evaluation_results.json, pattern.json)
- Every uploaded input document has extracted text (no document silently skipped, RHOAIENG-91789)
- When run_notebook is enabled, the selected indexing and inference notebooks execute in a Kubernetes Job.
"""

import logging

import pytest

from autox_tests.lib.k8s_utils import add_kubeconfig_to_config

from .conftest import get_functional_config, scenario_params
from autox_tests.autorag.configs.configs import (
    AutoRAGTestConfig,
    get_test_configs_for_run,
)

from autox_tests.lib.kfp_run_state import _get_run_state, _run_failed, _run_succeeded
from autox_tests.lib.notebooks import RHOAI_NOTEBOOK_RUNNER_IMAGE_ENV, notebook_runner_image
from .utils import (
    _assert_expected_task_failure,
    _collect_failure_details,
    _download_and_execute_notebooks,
    _pick_best_pattern_notebooks,
    _run_pipeline_and_wait,
    _validate_artifacts_in_s3,
    _validate_direct_model_pattern,
    validate_extracted_documents,
)

logger = logging.getLogger(__name__)


DOCRAG_FUNCTIONAL_CONFIG = get_functional_config()

# Shorter timeout for expected-fail tests (failures should surface quickly)
_EXPECTED_FAIL_TIMEOUT_CAP = 600


@pytest.mark.autorag
@pytest.mark.skipif(
    DOCRAG_FUNCTIONAL_CONFIG is None,
    reason="RHOAI functional test env not set (set RHOAI_KFP_URL, RHOAI_TOKEN, pipeline params; see autox_tests/.env.rag.example)",
)
class TestAutoRAGFunctional:
    """Functional tests for the Documents RAG Optimization pipeline."""

    @pytest.mark.negative
    @pytest.mark.parametrize(
        "test_scenario_config",
        scenario_params(get_test_configs_for_run("negative"), DOCRAG_FUNCTIONAL_CONFIG),
    )
    def test_autorag_pipelines_functional_negative(
        self,
        test_scenario_config: AutoRAGTestConfig,
        functional_env_config,
        kfp_client_functional,
        autorag_pipeline_run_target,
        pipeline_run_timeout,
        s3_client_functional,
        s3_cleanup_tracker,
        rhoai_cluster_kubeconfig,
    ):
        """Verify pipeline fails as expected for negative test scenarios."""
        if not kfp_client_functional:
            pytest.fail("Functional test prerequisites not available")

        arguments = test_scenario_config.get_pipeline_arguments(functional_env_config)

        timeout = min(pipeline_run_timeout, _EXPECTED_FAIL_TIMEOUT_CAP)

        run_id, detail = _run_pipeline_and_wait(
            kfp_client_functional,
            autorag_pipeline_run_target,
            arguments,
            timeout,
        )

        state = _get_run_state(detail)

        bucket = functional_env_config.get("s3_bucket_artifacts")
        if s3_client_functional and bucket:
            prefix = f"{autorag_pipeline_run_target.artifact_prefix}/{run_id}"
            s3_cleanup_tracker.track_artifact_prefix(bucket, prefix)

        assert _run_failed(detail), (
            f"[{test_scenario_config.id}] Pipeline run {run_id} expected state FAILED but got {state}"
        )

        config = add_kubeconfig_to_config(functional_env_config, rhoai_cluster_kubeconfig)
        if test_scenario_config.expected_failing_task:
            _assert_expected_task_failure(
                kfp_client_functional,
                run_id,
                config,
                task_name=test_scenario_config.expected_failing_task,
                error_message=test_scenario_config.expected_error,
            )
            return

        # Log failure details for observability even on expected failures
        failure_details = _collect_failure_details(
            kfp_client_functional, run_id, config=config
        )
        logger.info(failure_details)

        if "POD LOGS FOR FAILED PODS:" not in failure_details:
            logger.warning("Pod logs not collected for run %s — check k8s connectivity", run_id)

    @pytest.mark.positive
    @pytest.mark.parametrize(
        "test_scenario_config",
        scenario_params(get_test_configs_for_run("positive"), DOCRAG_FUNCTIONAL_CONFIG),
    )
    def test_autorag_pipeline_functional_positive(
        self,
        test_scenario_config: AutoRAGTestConfig,
        functional_env_config,
        kfp_client_functional,
        autorag_pipeline_run_target,
        pipeline_run_timeout,
        s3_client_functional,
        s3_cleanup_tracker,
        rhoai_cluster_kubeconfig,
    ):
        """Assert optimization succeeds and validate the generated artifacts."""
        if not kfp_client_functional:
            pytest.fail("Functional test prerequisites not available")

        arguments = test_scenario_config.get_pipeline_arguments(functional_env_config)
        artifact_bucket = functional_env_config.get("s3_bucket_artifacts")
        direct_model_secrets = None
        if test_scenario_config.use_direct_models:
            if not s3_client_functional or not artifact_bucket:
                pytest.fail("Direct-model artifact validation requires S3 access and RHOAI_TEST_ARTIFACTS_BUCKET")
            direct_model_secrets = {
                role: arguments[f"{role}_model_secret_name"] for role in ("embedding", "generation")
            }
        if test_scenario_config.run_notebook and direct_model_secrets and not notebook_runner_image():
            pytest.fail(f"Direct-model notebook execution requires {RHOAI_NOTEBOOK_RUNNER_IMAGE_ENV}")

        run_id, detail = _run_pipeline_and_wait(
            kfp_client_functional,
            autorag_pipeline_run_target,
            arguments,
            pipeline_run_timeout,
        )

        prefix = f"{autorag_pipeline_run_target.artifact_prefix}/{run_id}"
        if s3_client_functional and artifact_bucket:
            s3_cleanup_tracker.track_artifact_prefix(artifact_bucket, prefix)

        if not _run_succeeded(detail):
            failure_info = _collect_failure_details(
                kfp_client_functional,
                run_id,
                config=add_kubeconfig_to_config(
                    functional_env_config, rhoai_cluster_kubeconfig
                ),
            )
            pytest.fail(
                f"[{test_scenario_config.id}] Pipeline run {run_id} was expected to PASS but failed; "
                f"state={_get_run_state(detail)}"
                f"{failure_info}"
            )

        # Artifact validation (requires S3 config)
        if not s3_client_functional or not artifact_bucket:
            return

        artifacts = _validate_artifacts_in_s3(s3_client_functional, artifact_bucket, prefix)

        assert len(artifacts["pattern_keys"]) >= 1, (
            f"[{test_scenario_config.id}] Expected at least 1 pattern artifact under {prefix}; "
            f"found {artifacts['pattern_keys']}"
        )
        assert len(artifacts["indexing_notebook_keys"]) >= 1, (
            f"[{test_scenario_config.id}] Expected at least 1 indexing notebook under {prefix}; "
            f"found {artifacts['indexing_notebook_keys']}"
        )
        assert len(artifacts["inference_notebook_keys"]) >= 1, (
            f"[{test_scenario_config.id}] Expected at least 1 inference notebook under {prefix}; "
            f"found {artifacts['inference_notebook_keys']}"
        )
        assert len(artifacts["evaluation_results_keys"]) >= 1, (
            f"[{test_scenario_config.id}] Expected evaluation_results.json under {prefix}; "
            f"found {artifacts['evaluation_results_keys']}"
        )

        # Every uploaded document must appear in the text-extraction output; a format the
        # running ai4rag cannot read is skipped silently and would otherwise pass
        # (RHOAIENG-91789). Checked before notebook execution so a document gap fails fast.
        # ai4rag discovers the union of all configured prefixes. An empty list
        # is the supported whole-bucket mode, so validate that same scope.
        validate_extracted_documents(
            s3_client_functional,
            functional_env_config["input_data_bucket_name"],
            test_scenario_config.input_data_keys,
            artifact_bucket,
            prefix,
            test_scenario_config,
        )

        if not (test_scenario_config.run_notebook or direct_model_secrets):
            return

        indexing_notebook_key, inference_notebook_key = _pick_best_pattern_notebooks(
            s3_client_functional, artifact_bucket, artifacts
        )
        if direct_model_secrets:
            _validate_direct_model_pattern(
                s3_client_functional,
                artifact_bucket,
                indexing_notebook_key,
                inference_notebook_key,
                direct_model_secrets,
            )
        if test_scenario_config.run_notebook:
            _download_and_execute_notebooks(
                s3_client_functional,
                artifact_bucket,
                [indexing_notebook_key, inference_notebook_key],
                config=add_kubeconfig_to_config(
                    functional_env_config, rhoai_cluster_kubeconfig
                ),
                db_secret_name=arguments["db_secret_name"],
                direct_model_secrets=direct_model_secrets,
            )
