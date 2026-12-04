"""Parametrized functional tests for AutoGluon timeseries training pipeline on RHOAI.

Test scenarios are defined in configs/timeseries_test_configs.json. Local datasets are uploaded
to S3 before the session and deleted afterward. Filter by tags
with AUTOML_FUNCTIONAL_TESTS_TAGS (e.g. smoke, timeseries, negative).

Passing criteria for positive scenarios:
- Pipeline run finishes with SUCCEEDED status within timeout
- At least 1 model with metrics exists in S3 (MASE metric present)
- Leaderboard HTML artifact exists in S3
- Test dataset artifact exists in S3 (Parquet or CSV)
- Scenarios with an expected holdout size: `sampled_test_dataset` has the configured row count
- Frequency scenarios: selection and refit report the configured cadence and source

Passing criteria for negative scenarios:
- Pipeline run finishes with FAILED status within capped timeout
- At least one of the expected_failing_task names appears in the run's failed tasks
- expected_error_pattern (when set) matches the task errors or failed-pod logs, so the run
  cannot pass on an unrelated fault that happens to hit the expected task
"""

import logging
import random
import time

import pytest

from .configs.configs import (
    AutoMLTimeseriesFunctionalConfig,
    get_timeseries_configs_for_run,
)
from autox_tests.lib.k8s_utils import add_kubeconfig_to_config

from .conftest import get_automl_functional_config
from autox_tests.lib.kfp_run_state import _get_run_state, _run_failed, _run_succeeded
from .utils import (
    TS_PRIMARY_METRIC,
    _collect_failure_details,
    _get_failed_task_names,
    _run_pipeline_and_wait,
    assert_experiment_notebook_artifact,
    assert_expected_error_pattern,
    assert_timeseries_training_frequency,
    collect_model_metrics_and_sizes,
    download_and_execute_automl_notebook,
    failed_task_matches_expected_stage,
    assert_sampled_test_dataset,
    find_leaderboard_html,
    find_test_dataset_artifact,
    find_top_model_predictor_prefix,
    rows_to_v2_inputs,
    run_deployment_test,
)
from autox_tests.lib.s3_data import list_s3_objects

logger = logging.getLogger(__name__)

AUTOML_FUNCTIONAL_CONFIG = get_automl_functional_config()

TIMESERIES_POSITIVE_CONFIGS = get_timeseries_configs_for_run(pass_type="positive")
TIMESERIES_NEGATIVE_CONFIGS = get_timeseries_configs_for_run(pass_type="negative")

_EXPECTED_FAIL_TIMEOUT_CAP = 600

@pytest.mark.timeseries
@pytest.mark.positive
@pytest.mark.skipif(
    AUTOML_FUNCTIONAL_CONFIG is None,
    reason="AutoML env incomplete (RHOAI_URL, RHOAI_TOKEN, RHOAI_PROJECT_NAME, S3, RHOAI_TRAIN_DATA_*; see autox_tests/.env.ml.example)",
)
class TestAutoMLTimeseriesFunctional:
    """Positive functional tests for AutoGluon timeseries training pipeline."""

    @pytest.mark.parametrize(
        "test_config",
        TIMESERIES_POSITIVE_CONFIGS,
        ids=[c.id for c in TIMESERIES_POSITIVE_CONFIGS],
    )
    def test_timeseries_pipeline_run_succeeds(
        self,
        test_config: AutoMLTimeseriesFunctionalConfig,
        automl_functional_config,
        kfp_client_automl_functional,
        timeseries_pipeline_run_target,
        pipeline_run_timeout,
        s3_client_automl_functional,
        s3_cleanup_tracker,
        rhoai_cluster_kubeconfig,
    ):
        """Submit pipeline, assert SUCCEEDED, validate artifacts in S3."""
        if not kfp_client_automl_functional:
            pytest.fail("AutoML functional test prerequisites not available")

        arguments = test_config.get_pipeline_arguments(automl_functional_config)

        start = time.monotonic()
        run_id, detail = _run_pipeline_and_wait(
            kfp_client_automl_functional,
            timeseries_pipeline_run_target,
            arguments,
            pipeline_run_timeout,
        )
        elapsed = time.monotonic() - start

        state = _get_run_state(detail)
        logger.info(
            "[%s] run_id=%s state=%s elapsed=%.1fs",
            test_config.id,
            run_id,
            state,
            elapsed,
        )

        bucket = automl_functional_config.get("s3_bucket_artifacts")
        if s3_client_automl_functional and bucket:
            prefix = f"{timeseries_pipeline_run_target.artifact_prefix}/{run_id}"
            s3_cleanup_tracker.track_artifact_prefix(bucket, prefix)

        if not _run_succeeded(detail):
            failure_info = _collect_failure_details(
                kfp_client_automl_functional,
                run_id,
                config=add_kubeconfig_to_config(
                    automl_functional_config, rhoai_cluster_kubeconfig
                ),
            )
            pytest.fail(
                f"[{test_config.id}] Pipeline run {run_id} expected SUCCEEDED but got "
                f"{state}{failure_info}"
            )

        deployment_result: dict = {}
        if s3_client_automl_functional and bucket:

            model_entries = collect_model_metrics_and_sizes(
                s3_client_automl_functional, bucket, prefix
            )
            artifact_keys = [
                obj["Key"]
                for obj in list_s3_objects(
                    s3_client_automl_functional, bucket, prefix
                )
            ]
            model_keys = [
                key
                for key in artifact_keys
                if key.endswith((".pkl", ".zip")) or "predictor" in key.lower()
            ]
            leaderboard_key, leaderboard_html = find_leaderboard_html(
                s3_client_automl_functional, bucket, prefix
            )
            test_dataset_key = find_test_dataset_artifact(
                s3_client_automl_functional, bucket, prefix
            )

            total_predictor_size_mb = sum(
                e["total_predictor_size_mb"] for e in model_entries
            )
            for entry in model_entries:
                logger.info(
                    "[%s] model=%s predictor_size_mb=%.2f metrics=%s",
                    test_config.id,
                    entry["model_name"],
                    entry["total_predictor_size_mb"],
                    entry["metrics"],
                )
            logger.info(
                "[%s] total_predictor_size_mb=%.2f models=%d",
                test_config.id,
                total_predictor_size_mb,
                len(model_entries),
            )
            logger.info(
                "[%s] leaderboard_key=%s test_dataset_key=%s",
                test_config.id,
                leaderboard_key,
                test_dataset_key,
            )

            assert len(model_entries) >= 1, (
                f"[{test_config.id}] Expected at least 1 model with metrics under {prefix}; "
                f"found {len(model_entries)}"
            )
            assert len(artifact_keys) >= 1, (
                f"[{test_config.id}] Expected at least one artifact under {prefix}; "
                f"found {artifact_keys}"
            )
            assert len(model_keys) >= 1, (
                f"[{test_config.id}] Expected at least one model artifact under {prefix}; "
                f"found {model_keys}"
            )

            for entry in model_entries:
                metrics = entry["metrics"]
                assert TS_PRIMARY_METRIC in metrics, (
                    f"[{test_config.id}] Model '{entry['model_name']}' metrics missing "
                    f"'{TS_PRIMARY_METRIC}': {list(metrics.keys())}"
                )

            # Timeseries predictors must ship predictor_metadata.json next to predictor.pkl.
            top_model_name = model_entries[0]["model_name"]
            predictor_prefix = find_top_model_predictor_prefix(
                s3_client_automl_functional, bucket, prefix, top_model_name
            )
            assert predictor_prefix is not None, (
                f"[{test_config.id}] Predictor prefix not found for model '{top_model_name}' under {prefix}"
            )
            predictor_files = {
                obj["Key"].split("/")[-1]
                for obj in list_s3_objects(
                    s3_client_automl_functional, bucket, predictor_prefix
                )
            }
            for expected_file in ("predictor.pkl", "predictor_metadata.json"):
                assert expected_file in predictor_files, (
                    f"[{test_config.id}] {expected_file} not found under "
                    f"s3://{bucket}/{predictor_prefix} (found: {sorted(predictor_files) or 'nothing'})"
                )

            assert leaderboard_key is not None, (
                f"[{test_config.id}] No leaderboard HTML artifact found under {prefix}"
            )
            assert leaderboard_html is not None, (
                f"[{test_config.id}] Leaderboard HTML found at {leaderboard_key} but could not be read"
            )

            assert test_dataset_key is not None, (
                f"[{test_config.id}] No sampled_test_dataset artifact found under {prefix}"
            )
            experiment_notebook_key = assert_experiment_notebook_artifact(
                s3_client_automl_functional,
                bucket,
                prefix,
            )
            logger.info(
                "[%s] experiment_notebook_key=%s",
                test_config.id,
                experiment_notebook_key,
            )
            if (
                test_config.expected_test_dataset_rows is not None
                or test_config.expected_test_dataset_contains
            ):
                assert_sampled_test_dataset(
                    s3_client_automl_functional,
                    bucket,
                    test_dataset_key,
                    scenario_id=test_config.id,
                    expected_rows=test_config.expected_test_dataset_rows,
                    must_contain=test_config.expected_test_dataset_contains,
                )

            if (
                test_config.expected_freq is not None
                or test_config.expected_frequency_source is not None
            ):
                assert_timeseries_training_frequency(
                    s3_client_automl_functional,
                    bucket,
                    model_entries[0]["artifact_key"],
                    expected_freq=test_config.expected_freq,
                    expected_frequency_source=test_config.expected_frequency_source,
                )

            notebook_entries = [e for e in model_entries if e["notebook_key"]]
            if test_config.run_notebook and notebook_entries:
                chosen = random.choice(notebook_entries)
                download_and_execute_automl_notebook(
                    s3_client_automl_functional,
                    bucket,
                    chosen["notebook_key"],
                    config=add_kubeconfig_to_config(
                        automl_functional_config, rhoai_cluster_kubeconfig
                    ),
                )

            if test_config.deploy and model_entries:
                v2_inputs = (
                    rows_to_v2_inputs(test_config.inference_sample)
                    if test_config.inference_sample
                    else None
                )
                deployment_result = run_deployment_test(
                    scenario_id=test_config.id,
                    model_entries=model_entries,
                    s3_client=s3_client_automl_functional,
                    artifacts_bucket=bucket,
                    run_prefix=prefix,
                    run_id=run_id,
                    automl_functional_config=automl_functional_config,
                    temp_kubeconfig_path=rhoai_cluster_kubeconfig,
                    instances=test_config.inference_sample or None,
                    v2_inputs=v2_inputs,
                    known_covariates=test_config.known_covariates_sample or None,
                )
                logger.info(
                    "[%s] deployment: isvc=%s ready=%s url=%s",
                    test_config.id,
                    deployment_result.get("isvc_name"),
                    deployment_result.get("isvc_ready"),
                    deployment_result.get("isvc_url"),
                )
                logger.info(
                    "[%s] v1 response: scored=%s body=%s error=%s",
                    test_config.id,
                    deployment_result.get("scored"),
                    deployment_result.get("v1_response"),
                    deployment_result.get("score_error"),
                )
                logger.info(
                    "[%s] v2 response: status=%s body=%s",
                    test_config.id,
                    deployment_result.get("v2_status_code"),
                    deployment_result.get("v2_response"),
                )

        if (
            test_config.deploy
            and deployment_result
            and not deployment_result.get("skipped")
        ):
            assert deployment_result.get("scored"), (
                f"[{test_config.id}] KServe v1 scoring failed: {deployment_result.get('score_error')}"
            )
            predictions = deployment_result.get("predictions")
            assert isinstance(predictions, list) and len(predictions) > 0, (
                f"[{test_config.id}] v1 predictions must be a non-empty list, got: {predictions!r}"
            )
            if deployment_result.get("v2_status_code") is not None:
                assert deployment_result["v2_status_code"] >= 400, (
                    f"[{test_config.id}] KServe v2 scoring should fail for timeseries "
                    f"(AutoGluon TimeSeriesPredictor does not support v2 protocol), "
                    f"but got HTTP {deployment_result['v2_status_code']}"
                )


@pytest.mark.timeseries
@pytest.mark.negative
@pytest.mark.skipif(
    AUTOML_FUNCTIONAL_CONFIG is None,
    reason="AutoML env incomplete (RHOAI_URL, RHOAI_TOKEN, RHOAI_PROJECT_NAME, S3, RHOAI_TRAIN_DATA_*; see autox_tests/.env.ml.example)",
)
class TestAutoMLTimeseriesFunctionalNegative:
    """Negative functional tests for AutoGluon timeseries training pipeline."""

    @pytest.mark.parametrize(
        "test_config",
        TIMESERIES_NEGATIVE_CONFIGS,
        ids=[c.id for c in TIMESERIES_NEGATIVE_CONFIGS],
    )
    def test_timeseries_fault_scenario(
        self,
        test_config: AutoMLTimeseriesFunctionalConfig,
        automl_functional_config,
        kfp_client_automl_functional,
        timeseries_pipeline_run_target,
        pipeline_run_timeout,
        s3_client_automl_functional,
        s3_cleanup_tracker,
        rhoai_cluster_kubeconfig,
    ):
        """Submit pipeline with injected fault; assert FAILED within capped timeout."""
        if not kfp_client_automl_functional:
            pytest.fail("AutoML functional test prerequisites not available")

        arguments = test_config.get_pipeline_arguments(automl_functional_config)
        timeout = min(pipeline_run_timeout, _EXPECTED_FAIL_TIMEOUT_CAP)

        start = time.monotonic()
        run_id, detail = _run_pipeline_and_wait(
            kfp_client_automl_functional,
            timeseries_pipeline_run_target,
            arguments,
            timeout,
        )
        elapsed = time.monotonic() - start

        state = _get_run_state(detail)
        failed_task_names = _get_failed_task_names(
            kfp_client_automl_functional,
            run_id,
            config=add_kubeconfig_to_config(
                automl_functional_config, rhoai_cluster_kubeconfig
            ),
        )

        bucket = automl_functional_config.get("s3_bucket_artifacts")
        if s3_client_automl_functional and bucket:
            prefix = f"{timeseries_pipeline_run_target.artifact_prefix}/{run_id}"
            s3_cleanup_tracker.track_artifact_prefix(bucket, prefix)

        logger.info(
            "[%s] run_id=%s state=%s elapsed=%.1fs fault=%r category=%r failed_tasks=%s expected=%s",
            test_config.id,
            run_id,
            state,
            round(elapsed, 1),
            test_config.injected_fault,
            test_config.fault_category,
            failed_task_names,
            test_config.expected_failing_task,
        )
        failure_details = _collect_failure_details(
            kfp_client_automl_functional,
            run_id,
            config=add_kubeconfig_to_config(
                automl_functional_config, rhoai_cluster_kubeconfig
            ),
        )
        logger.info(failure_details)

        if "POD LOGS FOR FAILED PODS:" not in failure_details:
            logger.warning("Pod logs not collected for run %s — check k8s connectivity", run_id)

        assert _run_failed(detail), (
            f"[{test_config.id}] Pipeline run {run_id} expected FAILED but got {state}. "
            f"Injected fault: {test_config.injected_fault}"
        )

        if test_config.expected_failing_task:
            matched = any(
                failed_task_matches_expected_stage(expected, actual)
                for expected in test_config.expected_failing_task
                for actual in failed_task_names
            )
            assert matched, (
                f"[{test_config.id}] Expected one of {test_config.expected_failing_task} to fail; "
                f"actual failed tasks: {failed_task_names}"
            )

        assert_expected_error_pattern(
            test_config.id, test_config.expected_error_pattern, failure_details
        )
