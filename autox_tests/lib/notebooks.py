"""Shared notebook execution helpers for AutoML and AutoRAG test suites."""

import json
import logging
import os
import secrets
import time
from typing import Any

from autox_tests.lib.k8s_utils import make_k8s_core_api_from_config

RHOAI_NOTEBOOK_RUNNER_IMAGE_ENV = "RHOAI_NOTEBOOK_RUNNER_IMAGE"
RHOAI_NOTEBOOK_JOB_TIMEOUT_ENV = "RHOAI_NOTEBOOK_JOB_TIMEOUT"
RHOAI_NOTEBOOK_CPU_ENV = "RHOAI_NOTEBOOK_CPU"
RHOAI_NOTEBOOK_MEMORY_ENV = "RHOAI_NOTEBOOK_MEMORY"
RHOAI_NOTEBOOK_PIP_SECRET_ENV = "RHOAI_NOTEBOOK_PIP_SECRET_NAME"
RHOAI_NOTEBOOK_DOCLING_SECRET_ENV = "RHOAI_NOTEBOOK_DOCLING_SECRET_NAME"
RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP_ENV = "RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP"
RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP_KEY_ENV = "RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP_KEY"
NOTEBOOK_PIP_INDEX_URL_ENV = "NOTEBOOK_PIP_INDEX_URL"
_DEFAULT_NOTEBOOK_JOB_TIMEOUT_SECONDS = 900
_DEFAULT_NOTEBOOK_CPU = "2"
_DEFAULT_NOTEBOOK_MEMORY = "4Gi"
_NOTEBOOK_JOB_POLL_SECONDS = 15
_DEFAULT_CA_BUNDLE_CONFIGMAP_KEY = "ca-bundle.crt"
# RHOAI workbench trust-store location; the generated notebooks read the file
# at {dir}/ca-bundle.crt themselves for AWS_CA_BUNDLE, so notebook Jobs must
# mount the configured CA-bundle ConfigMap at exactly this directory.
_WORKBENCH_CA_BUNDLE_DIR = "/etc/pki/tls/custom-certs"

logger = logging.getLogger(__name__)


_NOTEBOOK_JOB_PROGRAM = r"""import json
import os
import ssl
from pathlib import Path

import boto3
import nbformat
import papermill as pm


def _apply_ca_bundle_trust():
    # Make a private CA trusted by the notebook clients without disabling TLS.
    # ai4rag's create_maas_client reads MAAS_CA_BUNDLE as a PEM *file path*, but
    # a Kubernetes secret injected with env_from delivers PEM *data* — write the
    # data to a file in that case. Otherwise the RHOAI workbench trust bundle
    # mounted at /etc/pki/tls/custom-certs/ca-bundle.crt (see
    # RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP) is used, matching the workbench
    # location the generated notebooks read for AWS_CA_BUNDLE. A merged
    # system+private bundle is exported through SSL_CERT_FILE and
    # REQUESTS_CA_BUNDLE so generic clients (pip, requests, ...) also trust the
    # private CA without losing the system's public CAs.
    ca_paths = []
    ca_data = os.environ.get("MAAS_CA_BUNDLE", "").strip()
    if ca_data.startswith("-----BEGIN"):
        materialized = Path("/tmp/maas-ca-bundle.pem")
        materialized.write_text(ca_data + "\n", encoding="utf-8")
        os.environ["MAAS_CA_BUNDLE"] = str(materialized)
        ca_paths.append(materialized)
    else:
        workbench_ca = Path("/etc/pki/tls/custom-certs/ca-bundle.crt")
        if workbench_ca.is_file():
            os.environ.setdefault("MAAS_CA_BUNDLE", str(workbench_ca))
            os.environ.setdefault("AWS_CA_BUNDLE", str(workbench_ca))
            ca_paths.append(workbench_ca)
        elif ca_data:
            ca_paths.append(Path(ca_data))
        else:
            return
    merged_parts = []
    system_cafile = ssl.get_default_verify_paths().cafile
    if system_cafile and Path(system_cafile).is_file():
        merged_parts.append(Path(system_cafile).read_text(encoding="utf-8"))
    for ca_path in ca_paths:
        merged_parts.append(ca_path.read_text(encoding="utf-8"))
    merged = Path("/tmp/notebook-ca-bundle.pem")
    merged.write_text(
        "".join(part if part.endswith("\n") else part + "\n" for part in merged_parts),
        encoding="utf-8",
    )
    os.environ.setdefault("SSL_CERT_FILE", str(merged))
    os.environ.setdefault("REQUESTS_CA_BUNDLE", str(merged))


_apply_ca_bundle_trust()

s3 = boto3.client(
    "s3",
    endpoint_url=os.environ.get("AWS_S3_ENDPOINT"),
    region_name=os.environ.get("AWS_DEFAULT_REGION"),
    verify=os.environ.get("S3_SSL_VERIFY", "true").strip().lower()
    not in ("0", "false", "no"),
)
notebook_pip_index_url = os.environ.get("NOTEBOOK_PIP_INDEX_URL", "").strip()
if notebook_pip_index_url and not os.environ.get("PIP_INDEX_URL", "").strip():
    os.environ["PIP_INDEX_URL"] = notebook_pip_index_url
print(f"Running notebooks with image: {os.environ['NOTEBOOK_RUNNER_IMAGE']}", flush=True)


def _notebook_output_text(output):
    # Return the useful text from one nbformat output object.
    output_type = output.get("output_type", "unknown")
    if output_type == "stream":
        return output.get("text", "")
    if output_type == "error":
        return "\n".join(output.get("traceback", [])) or (
            f"{output.get('ename', 'Error')}: {output.get('evalue', '')}"
        )
    data = output.get("data", {})
    return data.get("text/plain", "") or str(data)


def _print_notebook_failure_diagnostics(notebook_key, output_path, error):
    # Papermill writes cell output to ``output_path`` rather than the Job's stdout.
    # The Job is ephemeral, so echo the relevant saved output before propagating
    # the error; the functional test already collects the failed Job's log.
    print(f"\n===== NOTEBOOK EXECUTION DIAGNOSTICS: {notebook_key} =====", flush=True)
    print(f"Papermill error: {error}", flush=True)
    if not output_path.exists():
        print("No executed notebook was written by Papermill.", flush=True)
        return

    try:
        with output_path.open(encoding="utf-8") as f:
            executed_notebook = nbformat.read(f, as_version=4)
    except Exception as diagnostics_error:
        print(f"Could not read executed notebook: {diagnostics_error}", flush=True)
        return

    failed_cell_index = getattr(error, "cell_index", None)
    for index, cell in enumerate(executed_notebook.cells):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        is_install_cell = "%pip" in source or "pip install" in source
        is_failed_cell = index == failed_cell_index or any(
            output.get("output_type") == "error" for output in cell.get("outputs", [])
        )
        if not (is_install_cell or is_failed_cell):
            continue

        label = "package-install output" if is_install_cell else "failed-cell output"
        print(f"--- {label} (cell {index}) ---", flush=True)
        text = "\n".join(
            _notebook_output_text(output) for output in cell.get("outputs", [])
        ).strip()
        # Keep diagnostics useful without letting a verbose resolver consume all
        # of the pod-log tail included in the assertion failure.
        if len(text) > 12000:
            text = "[output truncated to final 12000 characters]\n" + text[-12000:]
        print(text or "[cell produced no captured output]", flush=True)
    print("===== END NOTEBOOK EXECUTION DIAGNOSTICS =====", flush=True)


def _exclude_code_cells_before_next_markdown_after_sections(notebook, section_titles):
    # Replace code cells in each named Markdown section with no-ops.
    titles = {title.strip().lower() for title in section_titles}
    active_title = None

    for cell in notebook.cells:
        if cell.get("cell_type") == "markdown":
            active_title = None
            for line in cell.get("source", "").splitlines():
                heading = line.strip()
                if not heading.startswith("#"):
                    continue
                title = heading.lstrip("#").strip().lower()
                if title in titles:
                    active_title = title
                break
            continue

        if cell.get("cell_type") != "code" or active_title is None:
            continue

        cell["source"] = "# Skipped by the AutoX notebook runner.\npass\n"
        print(
            "Skipping code cell under section: " + active_title,
            flush=True,
        )


_DISCONNECTED_ONLY_NOTEBOOK_SECTIONS = (
    "Validate Offline Configuration",
)


docling_prefix = os.environ.get("DOCLING_ARTIFACTS_S3_PREFIX", "").strip().lstrip("/")
docling_bucket = os.environ.get("DOCLING_ARTIFACTS_S3_BUCKET", "").strip()
docling_path = os.environ.get("DOCLING_ARTIFACTS_PATH", "").strip()
if docling_prefix or docling_bucket or docling_path:
    if not (docling_prefix and docling_bucket and docling_path):
        raise RuntimeError(
            "Docling artifact configuration requires DOCLING_ARTIFACTS_S3_BUCKET, "
            "DOCLING_ARTIFACTS_S3_PREFIX, and DOCLING_ARTIFACTS_PATH"
        )
    destination = Path(docling_path)
    downloaded = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=docling_bucket, Prefix=docling_prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            relative = key.removeprefix(docling_prefix)
            if not relative:
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(docling_bucket, key, str(target))
            downloaded += 1
    if not downloaded:
        raise RuntimeError(f"No Docling artifacts found at s3://{docling_bucket}/{docling_prefix}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    print(f"Downloaded {downloaded} Docling artifacts to {destination}", flush=True)

for index, notebook_key in enumerate(json.loads(os.environ["NOTEBOOK_S3_KEYS"])):
    workdir = Path("/tmp/notebooks") / str(index)
    workdir.mkdir(parents=True, exist_ok=True)
    input_path = workdir / "input.ipynb"
    output_path = workdir / "output.ipynb"
    s3.download_file(os.environ["NOTEBOOK_S3_BUCKET"], notebook_key, str(input_path))

    if os.environ.get("NOTEBOOK_INJECT_MOCK_INPUT", "false").lower() == "true":
        with input_path.open(encoding="utf-8") as f:
            notebook = nbformat.read(f, as_version=4)
        notebook.cells.insert(0, nbformat.v4.new_code_cell('def input(prompt=""):\n    return "Sample query?"'))
        with input_path.open("w", encoding="utf-8") as f:
            nbformat.write(notebook, f)

    # DOCLING_ARTIFACTS_PATH is required by the generated notebook for
    # disconnected clusters. Preserve the offline setup and validation cells
    # whenever that disconnected-cluster signal is present.
    if not docling_path:
        with input_path.open(encoding="utf-8") as f:
            notebook = nbformat.read(f, as_version=4)
        _exclude_code_cells_before_next_markdown_after_sections(
            notebook, _DISCONNECTED_ONLY_NOTEBOOK_SECTIONS
        )
        with input_path.open("w", encoding="utf-8") as f:
            nbformat.write(notebook, f)

    try:
        pm.execute_notebook(
            str(input_path),
            str(output_path),
            cwd=str(workdir),
            kernel_name=os.environ.get("NOTEBOOK_KERNEL_NAME", "python3"),
        )
    except Exception as error:
        _print_notebook_failure_diagnostics(notebook_key, output_path, error)
        raise
"""


def notebook_runner_image() -> str | None:
    """Return the configured in-cluster notebook-runner image, if enabled."""
    return (os.environ.get(RHOAI_NOTEBOOK_RUNNER_IMAGE_ENV) or "").strip() or None


def _notebook_job_timeout_seconds() -> int:
    raw = (os.environ.get(RHOAI_NOTEBOOK_JOB_TIMEOUT_ENV) or "").strip()
    if not raw:
        return _DEFAULT_NOTEBOOK_JOB_TIMEOUT_SECONDS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{RHOAI_NOTEBOOK_JOB_TIMEOUT_ENV}={raw!r}: expected a positive integer"
        ) from exc
    if value <= 0:
        raise ValueError(f"{RHOAI_NOTEBOOK_JOB_TIMEOUT_ENV} must be a positive integer")
    return value


def _job_pod_logs(core_api: Any, namespace: str, job_name: str) -> str:
    """Return concise logs from pods owned by a notebook Job."""
    try:
        pods = core_api.list_namespaced_pod(
            namespace=namespace,
            label_selector=f"job-name={job_name}",
            _request_timeout=30,
        ).items
    except Exception as exc:
        return f"Unable to list Job pods: {exc}"

    logs: list[str] = []
    for pod in pods:
        name = getattr(getattr(pod, "metadata", None), "name", "unknown")
        pod_status = getattr(pod, "status", None)
        status_details = [f"phase={getattr(pod_status, 'phase', 'unknown')}"]
        for container_status in getattr(pod_status, "container_statuses", None) or []:
            state = getattr(container_status, "state", None)
            terminated = getattr(state, "terminated", None)
            waiting = getattr(state, "waiting", None)
            if terminated is not None:
                status_details.append(
                    f"container={container_status.name} terminated="
                    f"reason={terminated.reason or 'unknown'} "
                    f"exit_code={terminated.exit_code} signal={terminated.signal}"
                )
            elif waiting is not None:
                status_details.append(
                    f"container={container_status.name} waiting="
                    f"reason={waiting.reason or 'unknown'}"
                )
        logs.append(f"--- pod/{name} status: {'; '.join(status_details)} ---")
        try:
            output = core_api.read_namespaced_pod_log(
                name=name,
                namespace=namespace,
                tail_lines=100,
                _request_timeout=30,
            )
        except Exception as exc:
            output = f"Unable to read pod log: {exc}"
        logs.append(output)
    return "\n".join(logs) or "No pod logs were available."


def run_notebooks_as_k8s_job(
    *,
    bucket: str,
    notebook_keys: list[str],
    config: dict[str, Any],
    secret_names: list[str],
    inject_mock_input: bool = False,
    direct_model_secrets: dict[str, str] | None = None,
) -> None:
    """Execute S3-hosted notebooks sequentially in one ephemeral Job pod.

    The Job is enabled only when ``RHOAI_NOTEBOOK_RUNNER_IMAGE`` is set. The
    configured secrets are imported as environment variables, keeping S3, MaaS,
    and vector-store credentials out of the test process and Job command line.
    Direct model Secrets are mapped by role so their shared key names stay distinct.

    Private CAs are supported without disabling TLS verification: set
    ``RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP`` to a ConfigMap whose ``ca-bundle.crt``
    key holds the PEM bundle — it is mounted at the RHOAI workbench trust-store
    path (``/etc/pki/tls/custom-certs``) that the generated notebooks read for
    ``AWS_CA_BUNDLE``; the runner additionally points ``MAAS_CA_BUNDLE`` (the
    hook ai4rag's ``create_maas_client`` uses) at the file and exports a merged
    system+private bundle via ``SSL_CERT_FILE``/``REQUESTS_CA_BUNDLE``.
    Alternatively, PEM data in a ``MAAS_CA_BUNDLE`` key of an injected secret
    (e.g. the MaaS secret) is materialized to a file by the runner.
    """
    if not notebook_keys:
        raise ValueError("Notebook Job execution requires at least one notebook key")
    image = notebook_runner_image()
    if image is None:
        raise AssertionError(
            "Notebook execution was requested, but %s is not set"
            % RHOAI_NOTEBOOK_RUNNER_IMAGE_ENV
        )

    timeout = _notebook_job_timeout_seconds()
    namespace = str(config.get("rhoai_project") or "").strip()
    if not namespace:
        raise AssertionError("Notebook Job execution requires config.rhoai_project")

    core_api = make_k8s_core_api_from_config(config)
    if core_api is None:
        raise AssertionError(
            "Notebook Job execution requires a Kubernetes kubeconfig or RHOAI_TOKEN and RHOAI_KFP_URL"
        )

    from kubernetes import client as k8s_client

    job_name = f"notebook-test-{secrets.token_hex(5)}"
    cpu = (os.environ.get(RHOAI_NOTEBOOK_CPU_ENV) or _DEFAULT_NOTEBOOK_CPU).strip()
    memory = (os.environ.get(RHOAI_NOTEBOOK_MEMORY_ENV) or _DEFAULT_NOTEBOOK_MEMORY).strip()
    unique_secrets = list(dict.fromkeys(name for name in secret_names if name))
    pip_secret = (os.environ.get(RHOAI_NOTEBOOK_PIP_SECRET_ENV) or "").strip()
    if pip_secret:
        unique_secrets.append(pip_secret)
    docling_secret = (os.environ.get(RHOAI_NOTEBOOK_DOCLING_SECRET_ENV) or "").strip()
    if docling_secret:
        unique_secrets.append(docling_secret)
    unique_secrets = list(dict.fromkeys(unique_secrets))
    env_from = [
        k8s_client.V1EnvFromSource(
            secret_ref=k8s_client.V1SecretEnvSource(name=name, optional=False)
        )
        for name in unique_secrets
    ]
    artifact_bucket = (
        os.environ.get("RHOAI_TEST_ARTIFACTS_BUCKET") or bucket
    ).strip()
    container_env = [
        k8s_client.V1EnvVar(name="NOTEBOOK_S3_BUCKET", value=bucket),
        # Generated notebooks must read artifacts from the test artifact bucket,
        # not the input/training bucket stored in the S3 Secret.
        k8s_client.V1EnvVar(name="AWS_S3_BUCKET", value=artifact_bucket),
        k8s_client.V1EnvVar(name="NOTEBOOK_S3_KEYS", value=json.dumps(notebook_keys)),
        k8s_client.V1EnvVar(name="NOTEBOOK_RUNNER_IMAGE", value=image),
        k8s_client.V1EnvVar(
            name="S3_SSL_VERIFY",
            value=os.environ.get("S3_SSL_VERIFY", "true"),
        ),
        k8s_client.V1EnvVar(
            name="NOTEBOOK_INJECT_MOCK_INPUT",
            value="true" if inject_mock_input else "false",
        ),
        k8s_client.V1EnvVar(
            name="NOTEBOOK_KERNEL_NAME",
            value=os.environ.get("RHOAI_NOTEBOOK_KERNEL_NAME", "python3"),
        ),
    ]
    for role, secret_name in (direct_model_secrets or {}).items():
        for key in ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"):
            container_env.append(
                k8s_client.V1EnvVar(
                    name=f"{role.upper()}_{key}",
                    value_from=k8s_client.V1EnvVarSource(
                        secret_key_ref=k8s_client.V1SecretKeySelector(
                            name=secret_name, key=key, optional=key == "OPENAI_API_KEY"
                        )
                    ),
                )
            )
    pip_index_url = (os.environ.get(NOTEBOOK_PIP_INDEX_URL_ENV) or "").strip()
    if pip_index_url:
        container_env.append(
            k8s_client.V1EnvVar(name=NOTEBOOK_PIP_INDEX_URL_ENV, value=pip_index_url)
        )

    # The CA bundle is mounted at the RHOAI workbench trust-store path so the
    # generated notebooks pick it up (AWS_CA_BUNDLE) exactly as they would in a
    # workbench, while the runner program points MAAS_CA_BUNDLE at the file.
    ca_configmap = (os.environ.get(RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP_ENV) or "").strip()
    volumes = None
    volume_mounts = None
    if ca_configmap:
        ca_configmap_key = (
            (os.environ.get(RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP_KEY_ENV) or "").strip()
            or _DEFAULT_CA_BUNDLE_CONFIGMAP_KEY
        )
        volumes = [
            k8s_client.V1Volume(
                name="notebook-ca-bundle",
                config_map=k8s_client.V1ConfigMapVolumeSource(
                    name=ca_configmap,
                    items=[
                        k8s_client.V1KeyToPath(
                            key=ca_configmap_key, path=_DEFAULT_CA_BUNDLE_CONFIGMAP_KEY
                        )
                    ],
                ),
            )
        ]
        volume_mounts = [
            k8s_client.V1VolumeMount(
                name="notebook-ca-bundle",
                mount_path=_WORKBENCH_CA_BUNDLE_DIR,
                read_only=True,
            )
        ]

    container = k8s_client.V1Container(
        name="notebook-runner",
        image=image,
        image_pull_policy="IfNotPresent",
        resources=k8s_client.V1ResourceRequirements(
            requests={"cpu": cpu, "memory": memory},
            limits={"cpu": cpu, "memory": memory},
        ),
        command=["python", "-c", _NOTEBOOK_JOB_PROGRAM],
        env=container_env,
        env_from=env_from or None,
        volume_mounts=volume_mounts,
    )
    job = k8s_client.V1Job(
        metadata=k8s_client.V1ObjectMeta(
            name=job_name,
            labels={"app.kubernetes.io/component": "autox-notebook-test"},
        ),
        spec=k8s_client.V1JobSpec(
            backoff_limit=0,
            ttl_seconds_after_finished=300,
            template=k8s_client.V1PodTemplateSpec(
                metadata=k8s_client.V1ObjectMeta(
                    labels={"app.kubernetes.io/component": "autox-notebook-test"}
                ),
                spec=k8s_client.V1PodSpec(
                    restart_policy="Never",
                    containers=[container],
                    volumes=volumes,
                ),
            ),
        ),
    )
    batch_api = k8s_client.BatchV1Api(api_client=core_api.api_client)
    try:
        logger.info(
            "Starting notebook Job %s with image %s (cpu=%s, memory=%s)",
            job_name,
            image,
            cpu,
            memory,
        )
        batch_api.create_namespaced_job(namespace=namespace, body=job, _request_timeout=30)
    except Exception as exc:
        raise AssertionError(f"Failed to create notebook Job {job_name}: {exc}") from exc

    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            status = batch_api.read_namespaced_job_status(
                name=job_name, namespace=namespace, _request_timeout=30
            ).status
            if (status.succeeded or 0) >= 1:
                logger.info("Notebook Job %s completed", job_name)
                return
            if (status.failed or 0) >= 1:
                logs = _job_pod_logs(core_api, namespace, job_name)
                raise AssertionError(f"Notebook Job {job_name} failed:\n{logs}")
            time.sleep(_NOTEBOOK_JOB_POLL_SECONDS)
        logs = _job_pod_logs(core_api, namespace, job_name)
        raise AssertionError(f"Notebook Job {job_name} timed out after {timeout}s:\n{logs}")
    finally:
        try:
            batch_api.delete_namespaced_job(
                name=job_name,
                namespace=namespace,
                propagation_policy="Background",
                _request_timeout=30,
            )
        except Exception as exc:
            logger.warning("Failed to delete notebook Job %s: %s", job_name, exc)
