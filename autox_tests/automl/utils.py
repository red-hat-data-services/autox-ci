"""Shared utilities for AutoML functional tests."""

import csv
import json
import logging
import os
import re
import secrets
import ssl
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path

from autox_tests.lib.k8s_utils import load_k8s_config
from autox_tests.lib.kfp_run_state import _get_failed_task_names, _normalize_state  # noqa: F401
from autox_tests.lib.s3_data import list_s3_objects, read_s3_json
from autox_tests.lib.notebooks import run_notebooks_as_k8s_job

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# KServe / Kubernetes constants
# ---------------------------------------------------------------------------

_KSERVE_GROUP = "serving.kserve.io"
_KSERVE_ISVC_VERSION = "v1beta1"
_KSERVE_SR_VERSION = "v1alpha1"
_KSERVE_ISVC_PLURAL = "inferenceservices"
_KSERVE_SR_PLURAL = "servingruntimes"

# OpenShift Template API (used by RHOAI ModelController to ship serving runtime templates)
_OS_TEMPLATE_GROUP = "template.openshift.io"
_OS_TEMPLATE_VERSION = "v1"
_OS_TEMPLATE_PLURAL = "templates"
_RHOAI_SR_TEMPLATE_NAMESPACE = "redhat-ods-applications"

# Annotations safe to propagate from an OpenShift Template's embedded ServingRuntime
# into a namespace-scoped copy. All others (management stamps, owner encodings) are dropped.
_ALLOWED_SR_ANNOTATIONS = frozenset({
    "opendatahub.io/apiProtocol",
    "opendatahub.io/runtime-version",
    "openshift.io/display-name",
    "monitoring.opendatahub.io/scrape",
    "opendatahub.io/kserve-runtime",
    "prometheus.io/path",
    "prometheus.io/port",
})

# Tail of the failure-details blob echoed into a negative-test assertion message.
_FAILURE_DETAILS_TAIL_CHARS = 4000

_K8S_CALL_TIMEOUT = 30  # seconds per Kubernetes API call
_HW_PROFILE_FETCH_ATTEMPTS = 6
_HW_PROFILE_FETCH_DELAY_SECONDS = 3.0

# Expected primary metric key per task type (tabular pipeline).
TASK_PRIMARY_METRICS_TABULAR: dict[str, str] = {
    "regression": "r2",
    "binary": "accuracy",
    "multiclass": "accuracy",
}

# Acceptable primary metric keys for timeseries models (key name varies across AutoGluon versions).
TS_PRIMARY_METRIC = "mean_absolute_scaled_error"


def failed_task_matches_expected_stage(expected_task: str, failed_task: str) -> bool:
    """Match a component stage despite KFP's conditional-branch task suffixes.

    KFP assigns ``-2``, ``-3``, etc. to otherwise identical component tasks when
    a pipeline compiles multiple conditional branches.  Those ordinal suffixes are
    graph structure, not part of the AutoML component stage being tested.
    """
    return re.sub(r"-\d+$", "", expected_task) == re.sub(r"-\d+$", "", failed_task)


def _make_run_name(prefix: str) -> str:
    """Return a unique run name: ``<prefix>-<6 hex chars>-<YYYYMMDD-HHMMSS>``."""
    hex_part = secrets.token_hex(3)
    time_part = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{hex_part}-{time_part}"


def _run_pipeline_and_wait(client, pipeline_target, arguments, timeout):
    """Submit a pipeline run and block until completion; return ``(run_id, detail)``."""
    from autox_tests.lib.managed_pipelines import submit_pipeline_run_and_wait

    run_name = _make_run_name("automl-func")
    return submit_pipeline_run_and_wait(
        client,
        pipeline_target,
        arguments,
        run_name=run_name,
        timeout=timeout,
    )



def _collect_failure_details(client, run_id, config=None):
    """Collect failure details from a failed pipeline run.

    For managed/Tekton-backed pipelines, task.error is None — this function fetches
    pod logs from the Kubernetes API to provide the actual error output.

    Args:
        client: KFP client instance.
        run_id: The pipeline run ID.
        config: Functional config dict with 'rhoai_project' (namespace), 'temp_kubeconfig_path',
                or ('rhoai_token' + 'rhoai_kfp_url') for Kubernetes API authentication.

    Returns:
        Formatted string with failure details and pod logs.
    """
    lines = [f"\n{'=' * 80}", f"FAILURE DETAILS FOR RUN: {run_id}", "=" * 80]

    failed_task_names = []

    try:
        run_detail = client.get_run(run_id)
        run_obj = getattr(run_detail, "run", run_detail)

        run_error = getattr(run_obj, "error", None)
        if run_error:
            error_msg = getattr(run_error, "message", str(run_error))
            lines.append(f"\nRUN ERROR: {error_msg}")

        rd = getattr(run_obj, "run_details", None)
        task_list = getattr(rd, "task_details", None) if rd else None

        if task_list:
            for task in task_list:
                name = getattr(task, "display_name", None) or getattr(
                    task, "task_id", "?"
                )
                state = getattr(task, "state", None)
                state_str = _normalize_state(state) or "NOT_STARTED"

                if name in ("root", "executor") or name.endswith("-driver"):
                    continue

                if state_str in ("FAILED", "ERROR", "SYSTEM_ERROR"):
                    lines.append(f"\nFAILED TASK: {name}")
                    lines.append(f"  State: {state_str}")
                    task_error = getattr(task, "error", None)
                    if task_error:
                        error_msg = getattr(task_error, "message", str(task_error))
                        lines.append(f"  Error: {error_msg}")
                    failed_task_names.append(name)
                else:
                    lines.append(f"  TASK: {name} -- {state_str}")
    except Exception as e:
        lines.append(f"\n[Could not fetch run details: {e}]")

    # Fetch logs from failed pods only (Tekton-backed managed pipelines)
    if config:
        from autox_tests.lib.k8s_utils import append_failed_task_pod_logs_safe

        append_failed_task_pod_logs_safe(
            lines, run_id, config, failed_task_names, logger=logger
        )

    lines.append("=" * 80)
    return "\n".join(lines)






def collect_model_metrics_and_sizes(
    s3_client, bucket: str, run_prefix: str
) -> list[dict]:
    """Scan S3 artifacts for metrics.json files and compute per-model predictor size.

    Returns list of dicts with keys:
        {model_name, metrics, artifact_key, total_predictor_size_bytes,
         total_predictor_size_mb, notebook_key}
    """
    objects = list_s3_objects(s3_client, bucket, run_prefix)

    metrics_by_model: dict[str, dict] = {}
    for obj in objects:
        key = obj["Key"]
        if key.endswith("metrics.json") and "/metrics/metrics.json" in key:
            data = read_s3_json(s3_client, bucket, key)
            if data is not None:
                # Path: .../ModelName/metrics/metrics.json → model name is 3 parts up
                parts = key.rsplit("/", 3)
                model_name = parts[-3] if len(parts) >= 3 else "unknown"
                metrics_by_model[model_name] = {
                    "model_name": model_name,
                    "metrics": data,
                    "artifact_key": key,
                    "total_predictor_size_bytes": 0,
                    "notebook_key": None,
                }

    for obj in objects:
        key = obj["Key"]
        size = obj.get("Size", 0)
        for model_name, entry in metrics_by_model.items():
            if f"/{model_name}/predictor/" in key:
                entry["total_predictor_size_bytes"] += size
            if (
                key.endswith("automl_predictor_notebook.ipynb")
                and f"/{model_name}/notebooks/" in key
            ):
                entry["notebook_key"] = key

    for entry in metrics_by_model.values():
        entry["total_predictor_size_mb"] = round(
            entry["total_predictor_size_bytes"] / (1024 * 1024), 2
        )

    return list(metrics_by_model.values())


def find_leaderboard_html(
    s3_client, bucket: str, run_prefix: str
) -> tuple[str | None, str | None]:
    """Find the leaderboard HTML artifact (html_artifact in key path) in S3.

    Returns (s3_key, html_content) on success or (None, None) if not found.
    """
    objects = list_s3_objects(s3_client, bucket, run_prefix)
    for obj in objects:
        key = obj["Key"]
        if "html_artifact" in key:
            try:
                resp = s3_client.get_object(Bucket=bucket, Key=key)
                content = resp["Body"].read().decode("utf-8")
                return key, content
            except Exception as exc:
                logger.warning(
                    "Failed to read leaderboard HTML s3://%s/%s: %s", bucket, key, exc
                )
                return key, None
    return None, None


def find_test_dataset_artifact(s3_client, bucket: str, run_prefix: str) -> str | None:
    """Find a Parquet or CSV sampled_test_dataset artifact in S3."""
    objects = list_s3_objects(s3_client, bucket, run_prefix)
    keys = {obj["Key"] for obj in objects}
    for suffix in (".parquet", ".csv"):
        matches = sorted(
            key
            for key in keys
            if key.rsplit("/", 1)[-1] == f"sampled_test_dataset{suffix}"
        )
        if matches:
            return matches[0]
    return None


def assert_experiment_notebook_artifact(
    s3_client, bucket: str, run_prefix: str
) -> str:
    """Assert the run-level AutoML experiment notebook exists and has core sections.

    This deliberately inspects notebook JSON only; it never executes notebook code.
    The output artifact key is discovered instead of hard-coded because KFP storage
    layouts differ between backends.
    """
    notebook_filename = "automl_experiment_notebook.ipynb"
    notebook_keys = sorted(
        obj["Key"]
        for obj in list_s3_objects(s3_client, bucket, run_prefix)
        if obj["Key"].endswith(notebook_filename)
    )
    assert notebook_keys, (
        f"No run-level experiment notebook artifact found under s3://{bucket}/{run_prefix}"
    )

    notebook_key = notebook_keys[0]
    try:
        payload = s3_client.get_object(Bucket=bucket, Key=notebook_key)["Body"].read()
        notebook = json.loads(payload)
    except Exception as exc:
        raise AssertionError(
            f"Could not read experiment notebook s3://{bucket}/{notebook_key}: {exc}"
        ) from exc

    assert notebook.get("nbformat", 0) >= 4, (
        f"Experiment notebook at s3://{bucket}/{notebook_key} is not nbformat 4+"
    )
    cells = notebook.get("cells")
    assert isinstance(cells, list) and cells, (
        f"Experiment notebook at s3://{bucket}/{notebook_key} has no cells"
    )

    markdown_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in cells
        if cell.get("cell_type") == "markdown"
    ).lower()
    for section in (
        "kfp-connection",
        "run-defaults",
        "training-data",
        "pipeline-parameters",
        "preflight-checks",
        "submit run",
    ):
        assert section in markdown_source, (
            f"Experiment notebook at s3://{bucket}/{notebook_key} is missing "
            f"the {section!r} section"
        )

    return notebook_key


def assert_timeseries_training_frequency(
    s3_client,
    bucket: str,
    model_metrics_key: str,
    *,
    expected_freq: str | None,
    expected_frequency_source: str | None,
) -> None:
    """Check both training stages from the execution that produced the model."""
    execution_prefix, separator, _ = model_metrics_key.rpartition("/models_artifact/")

    assert separator, (
        f"Cannot locate the training status from model metrics at {model_metrics_key}"
    )

    status_key = f"{execution_prefix}/component_status/component_status.json"
    status = read_s3_json(s3_client, bucket, status_key)
    location = f"s3://{bucket}/{status_key}"

    assert status is not None, f"Could not read training status at {location}"

    stages = {stage["id"]: stage for stage in status.get("stages", [])}

    for stage_id in ("model_selection", "refit_and_evaluate"):
        stage = stages.get(stage_id, {})

        assert stage.get("status", {}).get("state") == "completed", (
            f"Expected {stage_id} to be completed in {location}, found {stage}"
        )

        metrics = stage.get("metrics", {})
        for name, expected in (
            ("freq", expected_freq),
            ("frequency_source", expected_frequency_source),
        ):
            if expected is not None:
                assert metrics.get(name) == expected, (
                    f"{stage_id} in {location}: expected {name}={expected!r}, "
                    f"found {metrics.get(name)!r}"
                )


def assert_sampled_test_dataset(
    s3_client,
    bucket: str,
    test_dataset_key: str,
    *,
    scenario_id: str,
    expected_rows: int | None = None,
    must_contain: str | None = None,
) -> None:
    """Check the data-loader test artifact against scenario expectations.

    Row count distinguishes user test data from the default holdout. Optional
    ``must_contain`` checks parsed values for a distinctive substring that cannot
    appear in an auto-split of the training file.
    """
    try:
        resp = s3_client.get_object(Bucket=bucket, Key=test_dataset_key)
        payload = resp["Body"].read()
        suffix = Path(test_dataset_key).suffix.lower()
        if suffix == ".parquet":
            import pyarrow.parquet as pq

            rows = pq.read_table(BytesIO(payload)).to_pylist()
        elif suffix == ".csv":
            rows = list(csv.DictReader(StringIO(payload.decode("utf-8-sig"))))
        else:
            raise ValueError(
                f"Unsupported sampled_test_dataset format: {suffix or '<none>'}"
            )
    except Exception as exc:
        raise AssertionError(
            f"[{scenario_id}] Failed to read sampled_test_dataset "
            f"s3://{bucket}/{test_dataset_key}: {exc}"
        ) from exc

    n_data = len(rows)
    if expected_rows is not None:
        assert n_data == expected_rows, (
            f"[{scenario_id}] sampled_test_dataset row count {n_data} != "
            f"expected {expected_rows} (user-provided test data). "
            f"A default holdout would not match this size. "
            f"artifact=s3://{bucket}/{test_dataset_key}"
        )
    needle = (must_contain or "").strip()
    if needle:
        assert any(
            needle in (value.isoformat() if isinstance(value, date) else str(value))
            for row in rows
            for value in row.values()
        ), (
            f"[{scenario_id}] sampled_test_dataset does not contain {needle!r}; "
            f"the user-provided test data was not written to the artifact. "
            f"artifact=s3://{bucket}/{test_dataset_key}"
        )


# ---------------------------------------------------------------------------
# KServe deployment helpers
# ---------------------------------------------------------------------------


def make_isvc_name(scenario_id: str, run_id: str, namespace: str = "") -> str:
    """Return a valid Kubernetes name for an InferenceService, bounded by DNS label limits.

    Two constraints drive the cap:
    - KServe hostname label ``{name}-predictor-{namespace}`` must be ≤ 63 chars.
    - odh-model-controller volume ``{name}-kube-rbac-proxy-sar-config`` must be ≤ 63 chars (→ name ≤ 37).

    Layout: ``automl-`` (7) + clean (≤N) + ``-`` (1) + run_id[:8] (8) = 16 + N.
    """
    prefix = "automl-"
    suffix = f"-{run_id[:8]}"
    hostname_budget = 63 - len("-predictor-") - len(namespace)  # 52 - len(namespace)
    volume_budget = 37  # 63 - len("-kube-rbac-proxy-sar-config")
    max_name = min(hostname_budget, volume_budget)
    max_clean = max(1, max_name - len(prefix) - len(suffix))
    clean = re.sub(r"[^a-z0-9]+", "-", scenario_id.lower()).strip("-")[:max_clean]
    return f"{prefix}{clean}{suffix}"


def find_top_model_predictor_prefix(
    s3_client, bucket: str, run_prefix: str, model_name: str
) -> str | None:
    """Find the S3 prefix (with trailing slash) for a model's predictor directory."""
    objects = list_s3_objects(s3_client, bucket, run_prefix)
    needle = f"/{model_name}/predictor/"
    for obj in objects:
        key = obj["Key"]
        idx = key.find(needle)
        if idx != -1:
            return key[: idx + len(needle)]
    return None


def create_kserve_s3_secret(
    v1, namespace: str, secret_name: str, bucket: str, config: dict
) -> None:
    """Create (or replace) an RHOAI Data Connection secret for KServe storage initializer."""
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    string_data: dict[str, str] = {
        "AWS_ACCESS_KEY_ID": config["s3_access_key"],
        "AWS_SECRET_ACCESS_KEY": config["s3_secret_key"],
        "AWS_S3_ENDPOINT": config["s3_endpoint"],
        "AWS_S3_BUCKET": bucket,
    }
    secret = client.V1Secret(
        metadata=client.V1ObjectMeta(
            name=secret_name,
            namespace=namespace,
            labels={
                "opendatahub.io/managed": "true",
                "opendatahub.io/dashboard": "true",
            },
            annotations={
                "opendatahub.io/connection-type": "s3",
                "opendatahub.io/connection-type-protocol": "s3",
                "opendatahub.io/connection-type-ref": "s3",
                "openshift.io/display-name": secret_name,
            },
        ),
        type="Opaque",
        string_data=string_data,
    )
    try:
        v1.create_namespaced_secret(
            namespace, secret, _request_timeout=_K8S_CALL_TIMEOUT
        )
    except ApiException as e:
        if e.status == 409:
            v1.replace_namespaced_secret(
                secret_name, namespace, secret, _request_timeout=_K8S_CALL_TIMEOUT
            )
        else:
            raise


def create_connection_sa(v1, namespace: str, secret_name: str) -> str:
    """Create the companion ServiceAccount required by odh-model-controller for a Data Connection.

    Returns the ServiceAccount name (``{secret_name}-sa``).
    """
    from kubernetes import client as k8s_client
    from kubernetes.client.rest import ApiException

    sa_name = f"{secret_name}-sa"
    sa = k8s_client.V1ServiceAccount(
        metadata=k8s_client.V1ObjectMeta(name=sa_name, namespace=namespace),
        secrets=[k8s_client.V1ObjectReference(name=secret_name)],
    )
    try:
        v1.create_namespaced_service_account(
            namespace, sa, _request_timeout=_K8S_CALL_TIMEOUT
        )
        logger.info("Created ServiceAccount in namespace %r", namespace)
    except ApiException as exc:
        if exc.status == 409:
            logger.info("ServiceAccount already exists — reusing")
        else:
            raise
    return sa_name


def create_connection_rbac(
    rbac_v1, namespace: str, sa_name: str, secret_name: str
) -> str:
    """Create Role + RoleBinding so the SA can GET the Data Connection secret.

    Returns the RoleBinding name (same as ``sa_name``).
    """
    from kubernetes import client as k8s_client
    from kubernetes.client.rest import ApiException

    role_name = sa_name
    role = k8s_client.V1Role(
        metadata=k8s_client.V1ObjectMeta(
            name=role_name,
            namespace=namespace,
            labels={
                "opendatahub.io/managed": "true",
                "opendatahub.io/dashboard": "true",
            },
        ),
        rules=[
            k8s_client.V1PolicyRule(
                api_groups=[""],
                resources=["secrets"],
                verbs=["get"],
                resource_names=[secret_name],
            )
        ],
    )
    try:
        rbac_v1.create_namespaced_role(
            namespace, role, _request_timeout=_K8S_CALL_TIMEOUT
        )
    except ApiException as exc:
        if exc.status != 409:
            raise

    rb_name = sa_name
    role_binding = k8s_client.V1RoleBinding(
        metadata=k8s_client.V1ObjectMeta(
            name=rb_name,
            namespace=namespace,
            labels={
                "opendatahub.io/managed": "true",
                "opendatahub.io/dashboard": "true",
            },
        ),
        subjects=[
            k8s_client.RbacV1Subject(
                kind="ServiceAccount", name=sa_name, namespace=namespace
            )
        ],
        role_ref=k8s_client.V1RoleRef(
            api_group="rbac.authorization.k8s.io", kind="Role", name=role_name
        ),
    )
    try:
        rbac_v1.create_namespaced_role_binding(
            namespace, role_binding, _request_timeout=_K8S_CALL_TIMEOUT
        )
    except ApiException as exc:
        if exc.status != 409:
            raise
    return rb_name


def _serving_runtime_exists(co, namespace: str, name: str) -> bool:
    """Return True if a namespace-scoped ServingRuntime with the given name exists."""
    from kubernetes.client.rest import ApiException

    try:
        co.get_namespaced_custom_object(
            group=_KSERVE_GROUP,
            version=_KSERVE_SR_VERSION,
            namespace=namespace,
            plural=_KSERVE_SR_PLURAL,
            name=name,
            _request_timeout=_K8S_CALL_TIMEOUT,
        )
        return True
    except ApiException as e:
        if e.status != 404:
            raise
        return False


def ensure_serving_runtime(
    co, namespace: str, runtime_name: str, serving_image: str
) -> bool:
    """Create the AutoGluon ServingRuntime if it does not exist.

    Returns True if newly created, False if it already existed.
    """
    if _serving_runtime_exists(co, namespace, runtime_name):
        logger.info("ServingRuntime %r already exists — skipping creation", runtime_name)
        return False

    runtime = {
        "apiVersion": f"{_KSERVE_GROUP}/{_KSERVE_SR_VERSION}",
        "kind": "ServingRuntime",
        "metadata": {
            "name": runtime_name,
            "namespace": namespace,
            "annotations": {
                "opendatahub.io/apiProtocol": "REST",
                "opendatahub.io/serving-runtime-scope": "global",
                "opendatahub.io/template-display-name": "AutoGluon ServingRuntime for KServe",
                "openshift.io/display-name": "AutoGluon ServingRuntime for KServe",
            },
        },
        "spec": {
            "annotations": {
                "prometheus.kserve.io/path": "/metrics",
                "prometheus.kserve.io/port": "8080",
            },
            "supportedModelFormats": [{"name": "autogluon", "version": "1"}],
            "protocolVersions": ["v1", "v2"],
            "containers": [
                {
                    "name": "kserve-container",
                    "image": serving_image,
                    "args": [
                        "--model_name={{.Name}}",
                        "--model_dir=/mnt/models",
                        "--http_port=8080",
                    ],
                    "securityContext": {
                        "allowPrivilegeEscalation": False,
                        "privileged": False,
                        "runAsNonRoot": True,
                        "capabilities": {"drop": ["ALL"]},
                    },
                    "resources": {
                        "requests": {"cpu": "1", "memory": "2Gi"},
                        "limits": {"cpu": "1", "memory": "2Gi"},
                    },
                }
            ],
        },
    }
    co.create_namespaced_custom_object(
        group=_KSERVE_GROUP,
        version=_KSERVE_SR_VERSION,
        namespace=namespace,
        plural=_KSERVE_SR_PLURAL,
        body=runtime,
        _request_timeout=_K8S_CALL_TIMEOUT,
    )
    logger.info("Created ServingRuntime %r in %r", runtime_name, namespace)
    return True


def _fetch_serving_runtime_template(co, template_name: str, template_namespace: str) -> dict:
    """Fetch a RHOAI serving-runtime OpenShift Template and return the embedded ServingRuntime.

    RHOAI ModelController ships runtime templates as ``template.openshift.io/v1`` Template
    objects; the ServingRuntime definition lives in ``objects[]``.

    Returns a dict with ``metadata`` and ``spec`` from the embedded ServingRuntime.
    """
    from kubernetes.client.rest import ApiException

    try:
        obj = co.get_namespaced_custom_object(
            group=_OS_TEMPLATE_GROUP,
            version=_OS_TEMPLATE_VERSION,
            namespace=template_namespace,
            plural=_OS_TEMPLATE_PLURAL,
            name=template_name,
            _request_timeout=_K8S_CALL_TIMEOUT,
        )
    except ApiException as e:
        raise RuntimeError(
            f"Failed to fetch OpenShift Template {template_name!r} "
            f"from namespace {template_namespace!r}: {e.status} {e.reason}"
        ) from e

    for embedded in obj.get("objects", []):
        if (embedded.get("kind") == "ServingRuntime"
                and embedded.get("apiVersion") == f"{_KSERVE_GROUP}/{_KSERVE_SR_VERSION}"):
            return {"metadata": embedded.get("metadata", {}), "spec": embedded["spec"]}
    raise RuntimeError(
        f"OpenShift Template {template_name!r} contains no ServingRuntime object"
    )


def create_serving_runtime_from_template(
    co,
    namespace: str,
    template_name: str,
    runtime_name: str,
    template_namespace: str = _RHOAI_SR_TEMPLATE_NAMESPACE,
) -> bool:
    """Clone a serving-runtime template into a namespace-scoped ServingRuntime.

    Returns True if newly created, False if it already existed.
    """
    if _serving_runtime_exists(co, namespace, runtime_name):
        logger.info("ServingRuntime %r already exists — skipping creation", runtime_name)
        return False

    sr_template = _fetch_serving_runtime_template(co, template_name, template_namespace)
    template_meta = sr_template.get("metadata", {})
    runtime = {
        "apiVersion": f"{_KSERVE_GROUP}/{_KSERVE_SR_VERSION}",
        "kind": "ServingRuntime",
        "metadata": {
            "name": runtime_name,
            "namespace": namespace,
            "annotations": {
                k: v for k, v in template_meta.get("annotations", {}).items()
                if k in _ALLOWED_SR_ANNOTATIONS
            },
            "labels": {"opendatahub.io/dashboard": "true"},
        },
        "spec": sr_template["spec"],
    }
    co.create_namespaced_custom_object(
        group=_KSERVE_GROUP,
        version=_KSERVE_SR_VERSION,
        namespace=namespace,
        plural=_KSERVE_SR_PLURAL,
        body=runtime,
        _request_timeout=_K8S_CALL_TIMEOUT,
    )
    logger.info(
        "Created ServingRuntime %r in %r from template %r", runtime_name, namespace, template_name
    )
    return True


def ensure_deployment_storage_annotations(
    apps_v1,
    namespace: str,
    isvc_name: str,
    storage_key: str,
    artifacts_bucket: str,
    storage_path: str,
    wait_seconds: int = 60,
) -> bool:
    """Wait for the predictor Deployment and ensure it has storage initializer annotations.

    If odh-model-controller did not set them, patches the Deployment directly.
    Returns True if the Deployment was found, False if it never appeared.
    """
    from kubernetes.client.rest import ApiException

    deployment_name = f"{isvc_name}-predictor"
    deadline = time.monotonic() + wait_seconds
    dep = None
    while time.monotonic() < deadline:
        try:
            dep = apps_v1.read_namespaced_deployment(
                deployment_name, namespace, _request_timeout=_K8S_CALL_TIMEOUT
            )
            break
        except ApiException as exc:
            if exc.status == 404:
                time.sleep(5)
            else:
                break
        except Exception:
            break

    if dep is None:
        logger.warning(
            "Deployment %r did not appear within %ds", deployment_name, wait_seconds
        )
        return False

    ann = dep.metadata.annotations or {}
    if ann.get("internal.serving.kserve.io/storage-spec-key") and ann.get(
        "internal.serving.kserve.io/storage-initializer-sourceuri"
    ):
        return True

    storage_uri = f"s3://{artifacts_bucket}/{storage_path.rstrip('/')}"
    storage_annotations = {
        "internal.serving.kserve.io/storage-initializer-sourceuri": storage_uri,
        "internal.serving.kserve.io/storage-spec-key": storage_key,
        "internal.serving.kserve.io/storage-spec": "true",
    }
    patch_body = {
        "metadata": {"annotations": storage_annotations},
        "spec": {"template": {"metadata": {"annotations": storage_annotations}}},
    }
    try:
        apps_v1.patch_namespaced_deployment(
            deployment_name, namespace, patch_body, _request_timeout=_K8S_CALL_TIMEOUT
        )
        logger.info(
            "Patched Deployment %r with storage annotations (uri=%r)",
            deployment_name,
            storage_uri,
        )
    except Exception as exc:
        logger.warning("Failed to patch Deployment %r: %s", deployment_name, exc)
    return True


def log_isvc_events(v1, namespace: str, isvc_name: str) -> None:
    """Read and log Kubernetes Events for an InferenceService."""
    try:
        events = v1.list_namespaced_event(
            namespace,
            field_selector=f"involvedObject.name={isvc_name},involvedObject.kind=InferenceService",
            _request_timeout=_K8S_CALL_TIMEOUT,
        )
        for evt in events.items or []:
            logger.info(
                "ISVC %r event: type=%s reason=%r message=%r",
                isvc_name,
                evt.type,
                evt.reason or "",
                evt.message or "",
            )
    except Exception as exc:
        logger.warning("Could not read events for ISVC %r: %s", isvc_name, exc)


def create_inference_service(
    co,
    namespace: str,
    isvc_name: str,
    runtime_name: str,
    storage_path: str,
    storage_key: str,
    hardware_profile_name: str = "default-profile",
    hardware_profile_namespace: str = "redhat-ods-applications",
    hardware_profile_resource_version: str = "",
    predictor_cpu: str = "2",
    predictor_memory: str = "4Gi",
    service_account_name: str | None = None,
) -> None:
    """Create a KServe InferenceService in RawDeployment mode with an external Route."""
    from kubernetes.client.rest import ApiException

    annotations = {
        "serving.kserve.io/stop": "false",
        "serving.kserve.io/deploymentMode": "RawDeployment",
        "security.opendatahub.io/enable-auth": "true",
        "openshift.io/display-name": isvc_name,
        "openshift.io/description": "",
        "opendatahub.io/connections": storage_key,
        "opendatahub.io/connection-path": storage_path.rstrip("/"),
        "opendatahub.io/model-type": "predictive",
        "opendatahub.io/hardware-profile-name": hardware_profile_name,
        "opendatahub.io/hardware-profile-namespace": hardware_profile_namespace,
    }
    if hardware_profile_resource_version:
        annotations["opendatahub.io/hardware-profile-resource-version"] = (
            hardware_profile_resource_version
        )

    isvc = {
        "apiVersion": f"{_KSERVE_GROUP}/{_KSERVE_ISVC_VERSION}",
        "kind": "InferenceService",
        "metadata": {
            "name": isvc_name,
            "namespace": namespace,
            "labels": {
                "networking.kserve.io/visibility": "exposed",
                "opendatahub.io/dashboard": "true",
            },
            "annotations": annotations,
        },
        "spec": {
            "predictor": {
                "automountServiceAccountToken": False,
                "serviceAccountName": service_account_name or f"{storage_key}-sa",
                "deploymentStrategy": {"type": "RollingUpdate"},
                "maxReplicas": 1,
                "minReplicas": 1,
                "model": {
                    "modelFormat": {"name": "autogluon", "version": "1"},
                    "name": "",
                    "runtime": runtime_name,
                    "resources": {
                        "requests": {"cpu": predictor_cpu, "memory": predictor_memory},
                        "limits": {"cpu": predictor_cpu, "memory": predictor_memory},
                    },
                    "storage": {
                        "key": storage_key,
                        "path": storage_path.rstrip("/"),
                    },
                },
            }
        },
    }
    try:
        co.create_namespaced_custom_object(
            group=_KSERVE_GROUP,
            version=_KSERVE_ISVC_VERSION,
            namespace=namespace,
            plural=_KSERVE_ISVC_PLURAL,
            body=isvc,
            _request_timeout=_K8S_CALL_TIMEOUT,
        )
    except ApiException as e:
        if e.status != 409:
            raise


def wait_for_isvc_ready(
    co,
    namespace: str,
    isvc_name: str,
    timeout_seconds: int = 300,
    poll_interval: int = 30,
) -> tuple[bool, str | None]:
    """Poll an InferenceService until Ready=True, a terminal failure, or timeout.

    Returns ``(is_ready, blocking_reason)``.
    """
    from kubernetes.client.rest import ApiException

    _BLOCKING_REASONS = frozenset(
        {
            "ServingRuntimeNotFound",
            "NoSupportedRuntime",
            "InvalidStorageSpec",
            "RuntimeNotRecognized",
            "UnsupportedProtocol",
        }
    )

    start = time.monotonic()
    last_cond_fingerprint: frozenset = frozenset()

    while True:
        elapsed = time.monotonic() - start
        try:
            isvc = co.get_namespaced_custom_object(
                group=_KSERVE_GROUP,
                version=_KSERVE_ISVC_VERSION,
                namespace=namespace,
                plural=_KSERVE_ISVC_PLURAL,
                name=isvc_name,
                _request_timeout=_K8S_CALL_TIMEOUT,
            )
        except ApiException as exc:
            logger.warning(
                "ISVC %r: GET failed (elapsed %.0fs, HTTP %s)",
                isvc_name,
                elapsed,
                exc.status,
            )
        except Exception as exc:
            logger.warning(
                "ISVC %r: GET failed (elapsed %.0fs): %s", isvc_name, elapsed, exc
            )
        else:
            status = isvc.get("status") or {}
            conditions = status.get("conditions") or []

            cond_fingerprint = frozenset(
                (c.get("type"), c.get("status"), c.get("reason", ""))
                for c in conditions
            )
            if cond_fingerprint != last_cond_fingerprint:
                for cond in conditions:
                    logger.info(
                        "ISVC %r condition %s=%s%s",
                        isvc_name,
                        cond.get("type", "?"),
                        cond.get("status", "?"),
                        (f" | reason={cond['reason']}" if cond.get("reason") else "")
                        + (f" | {cond['message']!r}" if cond.get("message") else ""),
                    )
                last_cond_fingerprint = cond_fingerprint

            for cond in conditions:
                if cond.get("status") == "False":
                    reason = cond.get("reason", "")
                    if reason in _BLOCKING_REASONS:
                        blocking = f"{cond.get('type')}=False reason={reason}: {cond.get('message', '')}"
                        logger.error(
                            "ISVC %r: terminal failure — %s", isvc_name, blocking
                        )
                        return False, blocking

            cond_map = {c.get("type"): c.get("status") for c in conditions}
            if cond_map.get("Ready") == "True":
                logger.info("ISVC %r: Ready=True after %.0fs", isvc_name, elapsed)
                return True, None

        if elapsed >= timeout_seconds:
            logger.warning("ISVC %r: timed out after %.0fs", isvc_name, elapsed)
            return False, None

        sleep_secs = min(poll_interval, timeout_seconds - elapsed)
        time.sleep(sleep_secs)


def resolve_isvc_external_url(co, namespace: str, isvc_name: str) -> str | None:
    """Return the external HTTPS URL for an InferenceService, or None if not yet available."""
    from kubernetes.client.rest import ApiException

    try:
        isvc = co.get_namespaced_custom_object(
            group=_KSERVE_GROUP,
            version=_KSERVE_ISVC_VERSION,
            namespace=namespace,
            plural=_KSERVE_ISVC_PLURAL,
            name=isvc_name,
            _request_timeout=_K8S_CALL_TIMEOUT,
        )
        status_url = (isvc.get("status") or {}).get("url", "")
        if status_url.startswith("https://") and ".svc.cluster.local" not in status_url:
            return status_url
    except ApiException:
        pass

    for route_name in (isvc_name, f"{isvc_name}-predictor"):
        try:
            route = co.get_namespaced_custom_object(
                group="route.openshift.io",
                version="v1",
                namespace=namespace,
                plural="routes",
                name=route_name,
                _request_timeout=_K8S_CALL_TIMEOUT,
            )
            spec = route.get("spec") or {}
            host = spec.get("host")
            if not host:
                ingress = (route.get("status") or {}).get("ingress") or []
                host = ingress[0].get("host") if ingress else None
            if host:
                return f"https://{host}"
        except ApiException as exc:
            if exc.status != 404:
                pass
    return None


def column_sample_to_instances(sample: list[dict]) -> list[dict]:
    """Convert column-oriented [{col: [val, ...]}] to per-row instance dicts with list values.

    AutoGluon KServe server expects ``{col: [val], ...}`` per instance (list-wrapped scalars).
    """
    if not sample:
        return []
    col_data = sample[0]
    n_rows = len(next(iter(col_data.values()), []))
    return [
        {col: [values[i]] for col, values in col_data.items()} for i in range(n_rows)
    ]


def _encode_column_to_v2_input(name: str, values: list) -> dict:
    """Encode a single column as a KServe v2 input tensor dict."""
    first_non_null = next((v for v in values if v is not None), None)
    if isinstance(first_non_null, float):
        datatype = "FP64"
        data = [0.0 if v is None else float(v) for v in values]
    elif isinstance(first_non_null, int):
        datatype = "INT64"
        data = [0 if v is None else int(v) for v in values]
    else:
        datatype = "BYTES"
        data = ["" if v is None else str(v) for v in values]
    return {"name": name, "shape": [len(values), 1], "datatype": datatype, "data": data}


def column_sample_to_v2_inputs(sample: list[dict]) -> list[dict]:
    """Convert column-oriented [{col: [val, ...]}] to a KServe v2 ``inputs`` array."""
    if not sample:
        return []
    col_data = sample[0]
    return [_encode_column_to_v2_input(col, values) for col, values in col_data.items()]


def rows_to_v2_inputs(rows: list[dict]) -> list[dict]:
    """Convert row-oriented dicts to a KServe v2 ``inputs`` array."""
    if not rows:
        return []
    cols = list(rows[0].keys())
    return [
        _encode_column_to_v2_input(col, [row.get(col) for row in rows]) for col in cols
    ]


def score_inference_service(
    isvc_url: str,
    model_name: str,
    instances: list[dict],
    token: str | None,
    max_retries: int = 5,
    retry_interval_seconds: int = 30,
    known_covariates: list[dict] | None = None,
) -> dict:
    """Send a KServe v1 predict request with retry on 5xx transient errors.

    Returns the parsed JSON response dict.
    Raises RuntimeError after all retries are exhausted.
    """
    predict_url = f"{isvc_url.rstrip('/')}/v1/models/{model_name}:predict"
    body: dict = {"instances": instances}
    if known_covariates:
        body["known_covariates"] = known_covariates
    payload = json.dumps(body).encode()
    logger.info("Sending predict payload to %s: %s", predict_url, json.dumps(body))
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE

    last_error: str = ""
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                predict_url, data=payload, headers=headers, method="POST"
            )
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=60) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}: {exc.reason}"
            if exc.code in (500, 502, 503, 504) and attempt < max_retries - 1:
                logger.warning(
                    "Scoring attempt %d/%d got %s — retrying in %ds",
                    attempt + 1,
                    max_retries,
                    last_error,
                    retry_interval_seconds,
                )
                time.sleep(retry_interval_seconds)
                continue
            raise RuntimeError(last_error) from exc
        except Exception as exc:
            last_error = str(exc)
            if attempt < max_retries - 1:
                time.sleep(retry_interval_seconds)
                continue
            raise RuntimeError(last_error) from exc
    raise RuntimeError(
        f"All {max_retries} scoring attempts failed. Last error: {last_error}"
    )


def score_inference_service_v2(
    isvc_url: str,
    model_name: str,
    inputs: list[dict],
    token: str | None,
) -> tuple[int, dict]:
    """Send a single KServe v2 infer request; return ``(http_status, response_body)``. Never raises."""
    infer_url = f"{isvc_url.rstrip('/')}/v2/models/{model_name}/infer"
    payload = json.dumps({"inputs": inputs}).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE
    try:
        req = urllib.request.Request(
            infer_url, data=payload, headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, context=ssl_ctx, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode())
        except Exception:
            body = {"error": exc.reason}
        return exc.code, body
    except Exception as exc:
        return 0, {"error": str(exc)}


def fetch_hardware_profile_resource_version(co, namespace: str, name: str) -> str:
    """Fetch ``metadata.resourceVersion`` for a HardwareProfile CR with retries.

    Returns non-empty string or "" if all attempts fail.
    """
    last_exc: Exception | None = None
    for attempt in range(_HW_PROFILE_FETCH_ATTEMPTS):
        try:
            obj = co.get_namespaced_custom_object(
                group="infrastructure.opendatahub.io",
                version="v1",
                namespace=namespace,
                plural="hardwareprofiles",
                name=name,
                _request_timeout=_K8S_CALL_TIMEOUT,
            )
            rv = (obj.get("metadata") or {}).get("resourceVersion", "")
            if rv:
                return rv
        except Exception as exc:
            last_exc = exc
        if attempt < _HW_PROFILE_FETCH_ATTEMPTS - 1:
            time.sleep(_HW_PROFILE_FETCH_DELAY_SECONDS)

    logger.error(
        "Could not fetch resourceVersion for HardwareProfile %r in %r after %d attempts. Last error: %s",
        name,
        namespace,
        _HW_PROFILE_FETCH_ATTEMPTS,
        last_exc,
    )
    return ""


def delete_inference_service(co, namespace: str, isvc_name: str) -> None:
    """Delete an InferenceService, silently ignoring 404."""
    from kubernetes.client.rest import ApiException

    try:
        co.delete_namespaced_custom_object(
            group=_KSERVE_GROUP,
            version=_KSERVE_ISVC_VERSION,
            namespace=namespace,
            plural=_KSERVE_ISVC_PLURAL,
            name=isvc_name,
            _request_timeout=_K8S_CALL_TIMEOUT,
        )
    except ApiException as e:
        if e.status != 404:
            logger.warning("Failed to delete InferenceService %r: %s", isvc_name, e)


def run_deployment_test(
    *,
    scenario_id: str,
    model_entries: list[dict],
    s3_client,
    artifacts_bucket: str,
    run_prefix: str,
    run_id: str,
    automl_functional_config: dict,
    temp_kubeconfig_path: str | None,
    instances: list[dict] | None = None,
    v2_inputs: list[dict] | None = None,
    known_covariates: list[dict] | None = None,
) -> dict:
    """Deploy the top-1 model via KServe and validate readiness + scoring.

    ``instances`` — pre-computed scoring payload; pass None to skip scoring.
    ``known_covariates`` — future covariate rows required by timeseries models trained with known_covariates_names.
    """
    try:
        from kubernetes import client
    except ImportError:
        logger.warning("kubernetes package not installed; skipping deployment test")
        return {"skipped": True, "reason": "kubernetes package not installed"}

    namespace = automl_functional_config["rhoai_project"]
    token = automl_functional_config.get("rhoai_token")
    serving_image = os.environ.get("RHOAI_SERVING_IMAGE", "").strip()
    create_runtime = os.environ.get(
        "RHOAI_CREATE_SERVING_RUNTIME", ""
    ).strip().lower() in ("1", "true", "yes")
    hardware_profile_name = os.environ.get(
        "RHOAI_HARDWARE_PROFILE_NAME", "default-profile"
    ).strip()
    hardware_profile_namespace = os.environ.get(
        "RHOAI_HARDWARE_PROFILE_NAMESPACE", "redhat-ods-applications"
    ).strip()
    predictor_cpu = os.environ.get("RHOAI_PREDICTOR_CPU", "2").strip()
    predictor_memory = os.environ.get("RHOAI_PREDICTOR_MEMORY", "4Gi").strip()

    top_model = model_entries[0]
    model_name = top_model["model_name"]
    isvc_name = make_isvc_name(scenario_id, run_id, namespace=namespace)
    existing_runtime_name = os.environ.get("RHOAI_SERVING_RUNTIME_NAME", "").strip()
    serving_runtime_name = existing_runtime_name or isvc_name

    result: dict = {
        "model_name": model_name,
        "serving_runtime": serving_runtime_name,
        "storage_key": None,
        "isvc_name": isvc_name,
        "isvc_ready": False,
        "isvc_url": None,
        "scored": False,
        "predictions": None,
        "score_error": None,
        "v1_response": None,
        "v2_status_code": None,
        "v2_outputs": None,
        "v2_error": None,
        "v2_response": None,
    }

    predictor_prefix = find_top_model_predictor_prefix(
        s3_client, artifacts_bucket, run_prefix, model_name
    )
    if predictor_prefix is None:
        result["score_error"] = f"Predictor prefix not found for model {model_name!r}"
        return result

    predictor_objects = list_s3_objects(s3_client, artifacts_bucket, predictor_prefix)
    predictor_keys = {obj["Key"].split("/")[-1] for obj in predictor_objects}
    if "predictor.pkl" not in predictor_keys:
        result["score_error"] = (
            f"predictor.pkl not found under s3://{artifacts_bucket}/{predictor_prefix} "
            f"(found: {sorted(predictor_keys) or 'nothing'})"
        )
        return result

    storage_path = predictor_prefix
    isvc_created = False
    temp_secret_name: str | None = None
    temp_sa_name: str | None = None
    temp_rbac_name: str | None = None
    temp_runtime_name: str | None = None

    try:
        load_k8s_config(temp_kubeconfig_path)
        v1 = client.CoreV1Api()
        rbac_v1 = client.RbacAuthorizationV1Api()
        apps_v1 = client.AppsV1Api()
        co = client.CustomObjectsApi()

        precreated_sa_name = os.environ.get("RHOAI_KSERVE_SA_NAME", "").strip()
        existing_storage_key = os.environ.get("RHOAI_KSERVE_STORAGE_KEY", "").strip()
        if existing_storage_key:
            storage_key = existing_storage_key
            result["storage_key"] = storage_key
        else:
            temp_secret_name = f"kserve-s3-{isvc_name[:40]}"
            # The storage initializer runs inside the cluster, so it needs the
            # in-cluster S3 endpoint, not the external one used by the test client.
            incluster_endpoint = os.environ.get("INCLUSTER_AWS_S3_ENDPOINT", "").strip()
            kserve_s3_config = {
                **automl_functional_config,
                "s3_endpoint": incluster_endpoint or automl_functional_config["s3_endpoint"],
            }
            create_kserve_s3_secret(
                v1,
                namespace,
                temp_secret_name,
                artifacts_bucket,
                kserve_s3_config,
            )
            storage_key = temp_secret_name
            result["storage_key"] = storage_key
            if precreated_sa_name:
                logger.info("Using pre-created SA %r — skipping SA/RBAC creation", precreated_sa_name)
            else:
                temp_sa_name = create_connection_sa(v1, namespace, temp_secret_name)
                temp_rbac_name = create_connection_rbac(
                    rbac_v1, namespace, temp_sa_name, temp_secret_name
                )
            logger.info("Waiting 15s for controller informer to index secret and SA...")
            time.sleep(15)

        newly_created = False
        if create_runtime:
            runtime_template_name = os.environ.get(
                "RHOAI_SERVING_RUNTIME_TEMPLATE_NAME", ""
            ).strip()
            if runtime_template_name:
                newly_created = create_serving_runtime_from_template(
                    co, namespace, runtime_template_name, serving_runtime_name
                )
            elif serving_image:
                newly_created = ensure_serving_runtime(
                    co, namespace, serving_runtime_name, serving_image
                )
            else:
                logger.warning(
                    "RHOAI_CREATE_SERVING_RUNTIME=true but neither "
                    "RHOAI_SERVING_RUNTIME_TEMPLATE_NAME nor RHOAI_SERVING_IMAGE is set"
                )
            if newly_created:
                temp_runtime_name = serving_runtime_name
                logger.info(
                    "Waiting 30s for KServe controller to index ServingRuntime..."
                )
                time.sleep(30)

        hw_rv = os.environ.get("RHOAI_HARDWARE_PROFILE_RESOURCE_VERSION", "").strip()
        if not hw_rv:
            hw_rv = fetch_hardware_profile_resource_version(
                co, hardware_profile_namespace, hardware_profile_name
            )
        if not hw_rv:
            raise RuntimeError(
                f"Could not resolve hardware-profile-resource-version for {hardware_profile_name!r} "
                f"in {hardware_profile_namespace!r}. Set RHOAI_HARDWARE_PROFILE_RESOURCE_VERSION to override."
            )

        create_inference_service(
            co,
            namespace,
            isvc_name,
            serving_runtime_name,
            storage_path,
            storage_key,
            hardware_profile_name=hardware_profile_name,
            hardware_profile_namespace=hardware_profile_namespace,
            hardware_profile_resource_version=hw_rv,
            predictor_cpu=predictor_cpu,
            predictor_memory=predictor_memory,
            service_account_name=precreated_sa_name or None,
        )
        isvc_created = True
        logger.info("Created InferenceService %r in namespace %r", isvc_name, namespace)

        ensure_deployment_storage_annotations(
            apps_v1,
            namespace,
            isvc_name,
            storage_key=storage_key,
            artifacts_bucket=artifacts_bucket,
            storage_path=storage_path,
            wait_seconds=60,
        )
        log_isvc_events(v1, namespace, isvc_name)

        inference_timeout = int(os.environ.get("RHOAI_INFERENCE_TIMEOUT", "300"))
        isvc_ready, blocking_reason = wait_for_isvc_ready(
            co, namespace, isvc_name, timeout_seconds=inference_timeout
        )
        result["isvc_ready"] = isvc_ready

        if blocking_reason or not isvc_ready:
            from autox_tests.lib.k8s_utils import fetch_logs_by_selector, pod_log_tail_lines

            pod_logs = fetch_logs_by_selector(
                v1,
                namespace,
                f"serving.kserve.io/inferenceservice={isvc_name}",
                tail_lines=pod_log_tail_lines(),
            )
            logger.error("Predictor pod logs for %r:\n%s", isvc_name, pod_logs)
            if blocking_reason:
                result["score_error"] = (
                    f"ISVC {isvc_name!r} blocking condition: {blocking_reason}"
                )
            else:
                result["score_error"] = (
                    f"ISVC {isvc_name!r} not ready after {inference_timeout}s "
                    f"— predictor pod still initializing; increase RHOAI_INFERENCE_TIMEOUT"
                )
            return result

        external_url = resolve_isvc_external_url(co, namespace, isvc_name)
        result["isvc_url"] = external_url

        if not external_url:
            result["score_error"] = (
                f"No external Route found for ISVC {isvc_name!r} after {inference_timeout}s"
            )
            return result

        if instances:
            try:
                response = score_inference_service(
                    external_url,
                    isvc_name,
                    instances,
                    token,
                    known_covariates=known_covariates,
                )
                result["scored"] = True
                result["predictions"] = response.get("predictions")
                result["v1_response"] = response
            except Exception as score_err:
                from autox_tests.lib.k8s_utils import fetch_logs_by_selector, pod_log_tail_lines

                pod_logs = fetch_logs_by_selector(
                    v1,
                    namespace,
                    f"serving.kserve.io/inferenceservice={isvc_name}",
                    tail_lines=pod_log_tail_lines(),
                )
                result["score_error"] = f"{score_err}\n{pod_logs}"
        else:
            logger.info("No inference_sample for %r — skipping v1 scoring", scenario_id)

        if v2_inputs:
            v2_status, v2_body = score_inference_service_v2(
                external_url, isvc_name, v2_inputs, token
            )
            result["v2_status_code"] = v2_status
            result["v2_response"] = v2_body
            if v2_status == 200:
                result["v2_outputs"] = v2_body.get("outputs")
            else:
                result["v2_error"] = v2_body.get("error") or f"HTTP {v2_status}"
        else:
            logger.info("No v2_inputs for %r — skipping v2 scoring", scenario_id)

    except Exception as deploy_err:
        logger.error(
            "Deployment test failed for %r: %s",
            scenario_id,
            deploy_err,
            exc_info=True,
        )
        result["score_error"] = str(deploy_err)

    finally:
        if isvc_created:
            try:
                load_k8s_config(temp_kubeconfig_path)
                delete_inference_service(
                    client.CustomObjectsApi(), namespace, isvc_name
                )
                logger.info("Deleted InferenceService %r", isvc_name)
            except Exception as e:
                logger.warning("Failed to delete ISVC %r: %s", isvc_name, e)
        if temp_runtime_name:
            try:
                client.CustomObjectsApi().delete_namespaced_custom_object(
                    group=_KSERVE_GROUP,
                    version=_KSERVE_SR_VERSION,
                    namespace=namespace,
                    plural=_KSERVE_SR_PLURAL,
                    name=temp_runtime_name,
                    _request_timeout=_K8S_CALL_TIMEOUT,
                )
                logger.info("Deleted temporary ServingRuntime %r", temp_runtime_name)
            except Exception as e:
                logger.warning(
                    "Failed to delete ServingRuntime %r: %s", temp_runtime_name, e
                )
        if temp_secret_name:
            try:
                v1.delete_namespaced_secret(
                    temp_secret_name, namespace, _request_timeout=_K8S_CALL_TIMEOUT
                )
                logger.info("Deleted temporary S3 secret")
            except Exception as e:
                logger.warning("Failed to delete temporary S3 secret: %s", e)
        if temp_rbac_name:
            try:
                rbac_v1.delete_namespaced_role_binding(
                    temp_rbac_name, namespace, _request_timeout=_K8S_CALL_TIMEOUT
                )
                rbac_v1.delete_namespaced_role(
                    temp_rbac_name, namespace, _request_timeout=_K8S_CALL_TIMEOUT
                )
            except Exception as e:
                logger.warning("Failed to delete temporary RBAC resource: %s", e)
        if temp_sa_name:
            try:
                v1.delete_namespaced_service_account(
                    temp_sa_name, namespace, _request_timeout=_K8S_CALL_TIMEOUT
                )
            except Exception as e:
                logger.warning("Failed to delete temporary ServiceAccount: %s", e)

    return result


def upload_test_datasets(
    s3_client,
    bucket: str,
    s3_keys: list[str],
    local_data_dir: Path,
    optional_keys: list[str] | None = None,
    *,
    uploaded_keys: list[str] | None = None,
) -> list[str]:
    """Upload local CSV/Parquet dataset files to S3 for each key in s3_keys with a local match.

    Matching is done by filename only (basename, extension included — ``data.csv`` and
    ``data.parquet`` are distinct files), so local directory layout does not need
    to mirror the S3 key prefix structure. Only keys listed in ``optional_keys`` — the
    intentionally absent ones behind missing-object faults — may go unmatched; any other
    key without a local file, or whose upload fails, raises. A fixture that silently never
    reaches S3 turns into a bogus mid-pipeline ``NoSuchKey`` that reads like a product bug.

    Returns the list of S3 keys that were actually uploaded. When supplied,
    ``uploaded_keys`` records successful uploads even if a later upload fails,
    so the caller can clean up partial setup.
    """
    if not local_data_dir.is_dir():
        raise FileNotFoundError(
            f"Local dataset directory does not exist: {local_data_dir}"
        )

    optional = set(optional_keys or ())

    local_index: dict[str, Path] = {}
    for pattern in ("*.csv", "*.parquet"):
        for f in local_data_dir.rglob(pattern):
            if f.name in local_index:
                logger.warning(
                    "Duplicate local filename %r: %s shadows %s — using the latter",
                    f.name,
                    local_index[f.name],
                    f,
                )
            local_index[f.name] = f

    if uploaded_keys is None:
        uploaded_keys = []
    unmatched: list[str] = []
    failed: list[str] = []
    for s3_key in sorted(set(s3_keys)):
        filename = Path(s3_key).name
        local_path = local_index.get(filename)
        if local_path is None:
            if s3_key in optional:
                logger.debug(
                    "No local file for intentionally absent key %r — skipping upload", s3_key
                )
            else:
                unmatched.append(s3_key)
            continue
        try:
            logger.info("Uploading %s → s3://%s/%s", local_path, bucket, s3_key)
            s3_client.upload_file(str(local_path), bucket, s3_key)
            uploaded_keys.append(s3_key)
        except Exception as exc:
            logger.error(
                "Failed to upload %s → s3://%s/%s: %s", local_path, bucket, s3_key, exc
            )
            failed.append(f"{s3_key} ({exc})")

    if unmatched or failed:
        problems = []
        if unmatched:
            problems.append(
                f"no local CSV/Parquet file found under {local_data_dir} for: {unmatched} "
                "(matching is by filename only; add the file, or declare the key in "
                "missing_object_keys if its absence is the injected fault)"
            )
        if failed:
            problems.append(f"upload failed for: {failed}")
        raise FileNotFoundError("Dataset upload incomplete — " + "; ".join(problems))

    logger.info(
        "Dataset upload complete: %d file(s) uploaded to s3://%s",
        len(uploaded_keys),
        bucket,
    )
    return uploaded_keys


def verify_dataset_objects(
    s3_client,
    bucket: str,
    required_keys: list[str],
    absent_keys: list[str],
) -> None:
    """Assert the train-data bucket matches what the scenarios expect before any run starts.

    Required keys must exist; keys behind missing-object faults must not. A leftover object
    at an intentionally absent key would make that negative scenario fail for the wrong
    reason (or not fail at all), so both directions are checked.

    Raises:
        AssertionError: If any required key is missing or any expected-absent key exists.
    """

    def _exists(key: str) -> bool:
        try:
            s3_client.head_object(Bucket=bucket, Key=key)
            return True
        except Exception as exc:  # botocore ClientError 404/403 and transport errors alike
            response = getattr(exc, "response", None) or {}
            code = str((response.get("Error") or {}).get("Code", ""))
            if code not in ("404", "NotFound", "NoSuchKey"):
                # 403 or a transport error means "cannot tell", not "absent" — surface it.
                logger.warning("head_object(%r) failed unexpectedly: %s", key, exc)
            return False

    missing = [k for k in required_keys if not _exists(k)]
    present = [k for k in absent_keys if _exists(k)]

    problems = []
    if missing:
        problems.append(
            f"required dataset object(s) not found in s3://{bucket}: {missing} — "
            "check the dataset upload logs and S3 connection"
        )
    if present:
        problems.append(
            f"object(s) expected to be absent exist in s3://{bucket}: {present} — "
            "a missing-object negative scenario needs these deleted"
        )
    assert not problems, "Dataset precondition failed: " + "; ".join(problems)

    logger.info(
        "Dataset preconditions verified in s3://%s: %d present, %d absent",
        bucket,
        len(required_keys),
        len(absent_keys),
    )


def assert_expected_error_pattern(
    scenario_id: str,
    pattern: str | None,
    failure_details: str,
) -> None:
    """Assert the injected fault's own error text appears in the run's failure details.

    ``failure_details`` is the :func:`_collect_failure_details` blob (task errors plus
    failed-pod logs). Without this check a negative scenario passes on *any* failure in the
    expected task — a missing fixture, bad credentials or an OOM all look like success.

    Raises:
        AssertionError: If the pattern does not match. When pod logs could not be collected
            the message says so, since that (not the product) is then the likely cause.
    """
    if not pattern:
        return

    # No DOTALL: patterns describe a single error line, and letting '.' cross newlines
    # would let two unrelated log lines satisfy one pattern.
    if re.search(pattern, failure_details, re.IGNORECASE):
        return

    logs_missing = "POD LOGS FOR FAILED PODS:" not in failure_details
    hint = (
        " No pod logs were collected for this run, so the reason could not be read at all — "
        "check Kubernetes connectivity before suspecting the pipeline."
        if logs_missing
        else ""
    )
    raise AssertionError(
        f"[{scenario_id}] Run failed, but not for the injected reason: expected "
        f"/{pattern}/ in the task errors or failed-pod logs.{hint}\n"
        f"--- failure details (tail) ---\n{failure_details[-_FAILURE_DETAILS_TAIL_CHARS:]}"
    )


def download_and_execute_automl_notebook(
    s3_client, bucket: str, notebook_key: str, *, config: dict
) -> None:
    """Execute an AutoML predictor notebook in a Kubernetes Job.

    Raises:
        AssertionError: If the notebook fails to execute.
    """
    del s3_client  # The Job downloads the notebook with its injected S3 secret.
    run_notebooks_as_k8s_job(
        bucket=bucket,
        notebook_keys=[notebook_key],
        config=config,
        secret_names=[
            str(config.get("s3_secret_name") or config.get("train_data_secret_name") or "")
        ],
    )
