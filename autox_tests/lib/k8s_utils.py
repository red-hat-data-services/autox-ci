"""Kubernetes API utilities shared across AutoML and AutoRAG functional tests."""

from __future__ import annotations

import base64
import gzip
import json
import os
import re
from typing import Any

RHOAI_POD_LOG_TAIL_LINES_ENV = "RHOAI_POD_LOG_TAIL_LINES"
# Intentionally lower than the old 100-line default to keep CI log output concise.
# Override with RHOAI_POD_LOG_TAIL_LINES; set to 0 for full output.
_DEFAULT_POD_LOG_TAIL_LINES = 30

_CRASH_REASONS = frozenset({"CrashLoopBackOff", "Error", "OOMKilled"})
# Tekton PipelineRun wrapper tasks end with a random 5-char suffix.
_PIPELINE_RUN_WRAPPER_RE = re.compile(r"-[a-z0-9]{5}$", re.IGNORECASE)

# The kubernetes Python client only proxies when ``Configuration.proxy`` is set;
# it does not read these variables itself (unlike ``oc`` or boto3).
PROXY_ENV_VARS = ("HTTPS_PROXY", "https_proxy")
NO_PROXY_ENV_VARS = ("NO_PROXY", "no_proxy")
# Never proxy local or in-cluster API endpoints, even when NO_PROXY is unset.
_DEFAULT_NO_PROXY = ("localhost", "127.0.0.1", "::1", ".svc", ".cluster.local")

# The kubernetes client defaults to ``_request_timeout=None`` (OS TCP timeout,
# minutes on a dropped route) and urllib3 retries three times, so a single
# unreachable API host can stall session setup for ~25 minutes. Bound every
# request instead; override with the env vars when a slow cluster needs it.
K8S_CONNECT_TIMEOUT_ENV = "RHOAI_K8S_CONNECT_TIMEOUT"
K8S_READ_TIMEOUT_ENV = "RHOAI_K8S_READ_TIMEOUT"
_DEFAULT_K8S_CONNECT_TIMEOUT = 10.0
_DEFAULT_K8S_READ_TIMEOUT = 60.0


def _first_env(names: tuple[str, ...]) -> str:
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def _env_timeout(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def k8s_request_timeout() -> tuple[float, float]:
    """Return a bounded ``(connect, read)`` timeout for kubernetes API calls."""
    return (
        _env_timeout(K8S_CONNECT_TIMEOUT_ENV, _DEFAULT_K8S_CONNECT_TIMEOUT),
        _env_timeout(K8S_READ_TIMEOUT_ENV, _DEFAULT_K8S_READ_TIMEOUT),
    )


def normalize_proxy_url(value: str) -> str:
    """Return a proxy URL with an explicit scheme.

    ``HTTPS_PROXY=squid.corp.redhat.com:3128`` is common but urllib3 rejects a
    schemeless proxy URL, so default to ``http://`` (the scheme of the proxy
    itself, not of the target).
    """
    proxy = (value or "").strip()
    if proxy and "://" not in proxy:
        proxy = "http://" + proxy
    return proxy


def normalize_no_proxy(value: str) -> str:
    """Return NO_PROXY entries in the form ``requests`` matches.

    ``requests`` matches entries by suffix and does not understand a leading
    ``*``, so ``*.example.com`` is rewritten to ``.example.com``.
    """
    entries: list[str] = []
    for raw in (value or "").split(","):
        entry = raw.strip()
        if not entry:
            continue
        if entry.startswith("*."):
            entry = entry[1:]
        entries.append(entry)
    return ",".join(entries)


def effective_no_proxy(value: str | None = None) -> str:
    """Return normalized NO_PROXY entries plus local/in-cluster bypasses."""
    raw_value = _first_env(NO_PROXY_ENV_VARS) if value is None else value
    entries: list[str] = []
    for raw in normalize_no_proxy(raw_value).split(","):
        entry = raw.strip()
        if entry and entry not in entries:
            entries.append(entry)
    for host in _DEFAULT_NO_PROXY:
        if host not in entries:
            entries.append(host)
    return ",".join(entries)


def normalize_proxy_environment() -> bool:
    """Normalize proxy variables in ``os.environ`` so every HTTP stack agrees.

    ``requests``, boto3, and ``oc`` read the environment directly, while the
    kubernetes and KFP clients need explicit configuration. Rewriting the values
    in place makes scheme-less proxies and ``*.domain`` NO_PROXY entries behave
    consistently across all of them.
    """
    proxy_set = False
    for name in PROXY_ENV_VARS:
        value = os.environ.get(name)
        if value:
            os.environ[name] = normalize_proxy_url(value)
            proxy_set = True
    for name in NO_PROXY_ENV_VARS:
        value = os.environ.get(name)
        if value:
            os.environ[name] = effective_no_proxy(value)
    if proxy_set and not _first_env(NO_PROXY_ENV_VARS):
        os.environ["NO_PROXY"] = effective_no_proxy()
    return proxy_set


def proxy_for_url(url: str) -> str | None:
    """Return the proxy to use for ``url``, or None when it must connect directly."""
    proxy = normalize_proxy_url(_first_env(PROXY_ENV_VARS))
    if not proxy:
        return None

    # Match the bypass rules used by ``kubernetes.client.rest``.
    from requests.utils import should_bypass_proxies

    if should_bypass_proxies(url, no_proxy=effective_no_proxy()):
        return None
    return proxy


def apply_env_proxy(configuration: Any) -> bool:
    """Copy ``HTTPS_PROXY``/``NO_PROXY`` into a kubernetes ``Configuration``.

    Agents behind a corporate egress proxy (for example Jenkins pods with
    ``HTTPS_PROXY=http://squid...``) otherwise connect to the API directly and
    time out. Returns True when a proxy was applied.
    """
    proxy = normalize_proxy_url(_first_env(PROXY_ENV_VARS))
    if not proxy:
        return False
    configuration.proxy = proxy
    configuration.no_proxy = effective_no_proxy()
    return True


def configure_env_proxy() -> bool:
    """Apply env proxy settings to the default kubernetes ``Configuration``."""
    from kubernetes import client as k8s_client

    normalize_proxy_environment()
    configuration = k8s_client.Configuration.get_default_copy()
    if not apply_env_proxy(configuration):
        return False
    k8s_client.Configuration.set_default(configuration)
    return True


def pod_log_tail_lines() -> int | None:
    """Return tail line count for failed-pod logs (default 30).

    Override with ``RHOAI_POD_LOG_TAIL_LINES``. Set to ``0`` for full logs.
    """
    raw = (os.environ.get(RHOAI_POD_LOG_TAIL_LINES_ENV) or "").strip()
    if not raw:
        return _DEFAULT_POD_LOG_TAIL_LINES
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_POD_LOG_TAIL_LINES
    return value if value > 0 else None


def derive_k8s_api_url(kfp_url: str) -> str | None:
    """Derive OpenShift API server URL from a KFP route URL.

    Standard OCP: https://<route>.apps.<cluster-domain> -> https://api.<cluster-domain>:6443
    ROSA:         https://<route>.apps.rosa.<cluster-domain> -> https://api.<cluster-domain>:443

    Override entirely with K8S_API_URL env var, or just the port with K8S_API_PORT.

    Args:
        kfp_url: KFP route URL (e.g., https://ds-pipeline.apps.cluster.example.com)

    Returns:
        Kubernetes API URL or None if URL format is invalid.
    """
    override = os.environ.get("K8S_API_URL")
    if override:
        return override.strip().rstrip("/")

    from urllib.parse import urlparse

    hostname = urlparse(kfp_url).hostname or ""
    apps_idx = hostname.find(".apps.")
    if apps_idx < 0:
        return None
    base_domain = hostname[apps_idx + len(".apps.") :]
    is_rosa = base_domain.startswith("rosa.")
    if is_rosa:
        base_domain = base_domain[len("rosa.") :]
    default_port = 443 if is_rosa else 6443
    port = os.environ.get("K8S_API_PORT", str(default_port)).strip()
    return f"https://api.{base_domain}:{port}"


def make_k8s_core_api(token: str, kfp_url: str):
    """Create a Kubernetes CoreV1Api client authenticated with a bearer token.

    Args:
        token: Bearer token for authentication
        kfp_url: KFP route URL used to derive the k8s API URL

    Returns:
        kubernetes.client.CoreV1Api instance

    Raises:
        RuntimeError: If K8S API URL cannot be derived from KFP URL
    """
    from kubernetes import client as k8s_client

    api_url = derive_k8s_api_url(kfp_url)
    if not api_url:
        raise RuntimeError(f"Cannot derive K8S API URL from KFP URL: {kfp_url}")

    verify_ssl = os.environ.get("KFP_VERIFY_SSL", "true").strip().lower()
    verify_ssl = verify_ssl not in ("0", "false", "no")

    configuration = k8s_client.Configuration()
    configuration.host = api_url
    configuration.api_key = {"authorization": f"Bearer {token}"}
    configuration.verify_ssl = verify_ssl
    apply_env_proxy(configuration)
    if not verify_ssl:
        import urllib3

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    return k8s_client.CoreV1Api(api_client=k8s_client.ApiClient(configuration))


def add_kubeconfig_to_config(config: dict, kubeconfig_path: str | None) -> dict:
    """Add temp_kubeconfig_path to a functional test config dict.

    Args:
        config: Base functional config dict.
        kubeconfig_path: Path to kubeconfig file or None.

    Returns:
        New dict with temp_kubeconfig_path merged in (or original if path is None).
    """
    if kubeconfig_path is None:
        return config
    return {**config, "temp_kubeconfig_path": kubeconfig_path}


def load_k8s_config(kubeconfig_path: str | None) -> None:
    """Load kubernetes config from a file or fall back to in-cluster config."""
    from kubernetes import config

    try:
        if kubeconfig_path:
            config.load_kube_config(config_file=kubeconfig_path)
        else:
            config.load_kube_config()
    except Exception:
        config.load_incluster_config()
    configure_env_proxy()


def make_k8s_core_api_from_config(config: dict[str, Any]):
    """Build a CoreV1Api client from a functional test config dict.

    Prefers ``temp_kubeconfig_path``; falls back to bearer token + KFP URL.
    """
    temp_kubeconfig_path = config.get("temp_kubeconfig_path")
    if temp_kubeconfig_path is not None:
        from kubernetes import client as k8s_client
        from kubernetes import config as k8s_config

        # Load kubeconfig into an isolated Configuration (does not mutate global config)
        configuration = k8s_client.Configuration()
        k8s_config.load_kube_config(
            config_file=temp_kubeconfig_path, client_configuration=configuration
        )

        apply_env_proxy(configuration)

        verify_ssl = os.environ.get("KFP_VERIFY_SSL", "true").strip().lower()
        configuration.verify_ssl = verify_ssl not in ("0", "false", "no")

        if not configuration.verify_ssl:
            import urllib3

            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

        return k8s_client.CoreV1Api(api_client=k8s_client.ApiClient(configuration))

    token = config.get("rhoai_token")
    kfp_url = config.get("rhoai_kfp_url")
    if not token or not kfp_url:
        return None
    return make_k8s_core_api(token, kfp_url)


_RUN_ID_LABEL_KEYS = (
    "pipeline/runid",
    "pipeline/runId",
)


def _looks_like_pipeline_run_wrapper_task(task_name: str) -> bool:
    """Return True for Tekton PipelineRun wrapper tasks (not user components).

    Tekton PipelineRuns create wrapper tasks with predictable naming: the task name
    is the PipelineRun name itself. These tasks always end with a 5-char random suffix
    and typically contain the run ID or 'pipelinerun' in the name.

    NOTE: This is a heuristic fallback. Prefer label-based detection when possible
    (see _list_run_pods which queries tekton.dev/pipelineRun labels directly).
    """
    if not _PIPELINE_RUN_WRAPPER_RE.search(task_name):
        return False
    lowered = task_name.lower()
    # Match tasks explicitly containing 'pipelinerun' or 'pipeline-run'
    # Avoid matching user tasks that happen to contain 'pipeline' (e.g., 'data-pipeline-transform')
    # This may still have false positives/negatives; label queries are more reliable.
    return "pipelinerun" in lowered or "pipeline-run" in lowered


def _extract_pipeline_run_name(failed_task_names: list[str]) -> str | None:
    """Return the Tekton PipelineRun name from failed KFP task names, if present."""
    for name in failed_task_names:
        if _looks_like_pipeline_run_wrapper_task(name):
            return name
    return None


def _workflow_status_nodes(workflow: dict) -> dict:
    """Return an Argo workflow's status nodes, decompressing ``compressedNodes``.

    Argo moves large node maps into ``status.compressedNodes`` (gzip + base64 of
    the JSON node map) and empties ``status.nodes``.
    """
    status = workflow.get("status") or {}
    nodes = status.get("nodes")
    if nodes:
        return nodes
    compressed = status.get("compressedNodes")
    if not compressed:
        return {}
    try:
        decoded = gzip.decompress(base64.b64decode(compressed))
        parsed = json.loads(decoded)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _is_pipeline_noise_task(name: str, workflow_name: str | None) -> bool:
    """Return True for Argo/KFP scaffolding nodes that are not component tasks."""
    if workflow_name and name == workflow_name:
        return True
    if name in ("root", "executor"):
        return True
    if name.endswith("-driver"):
        return True
    return name.startswith("condition")


def _failed_task_names_from_workflow(workflow: dict) -> list[str]:
    """Return failed component task names from an Argo workflow.

    KFP wraps each component in a DAG node whose ``displayName`` is the task
    name; its failing child Pod is just named ``executor``. Collecting the
    failed DAG node display names (minus pipeline scaffolding such as ``root``,
    ``condition-*`` groups, and the top-level workflow DAG) yields the failing
    component stages.
    """
    workflow_name = (workflow.get("metadata") or {}).get("name")
    failed: list[str] = []
    for node in _workflow_status_nodes(workflow).values():
        if not isinstance(node, dict):
            continue
        phase = str(node.get("phase") or "").upper()
        if phase not in ("FAILED", "ERROR"):
            continue
        name = node.get("displayName") or node.get("name")
        if not name or _is_pipeline_noise_task(name, workflow_name):
            continue
        if name not in failed:
            failed.append(name)
    return failed


def get_failed_task_names_from_workflow_nodes(
    config: dict[str, Any], run_id: str, logger=None
) -> list[str]:
    """Return failed task names from Argo Workflow node states for a pipeline run.

    This is a fallback for when KFP's ``run_details.task_details`` has not been
    populated yet (or at all) by the persistence agent. Argo updates its own
    ``Workflow.status.nodes`` promptly, so it can report the failing leaf task
    even while the KFP API still shows stale task states.

    The workflow is located by the run-id label, falling back to the
    ``workflows.argoproj.io/workflow`` label on the run's pods.

    Returns an empty list when the kubernetes package or API is unavailable, or
    when no matching workflow is found.
    """
    namespace = config.get("rhoai_project")
    if not namespace:
        return []
    try:
        from kubernetes import client as k8s_client
    except ImportError:
        return []

    try:
        core = make_k8s_core_api_from_config(config)
    except Exception as exc:
        if logger:
            logger.debug("Could not build Kubernetes client for workflow lookup: %s", exc)
        return []
    if core is None:
        return []
    custom = k8s_client.CustomObjectsApi(api_client=core.api_client)

    workflows: list[dict] = []
    for run_label_key in _RUN_ID_LABEL_KEYS:
        try:
            resp = custom.list_namespaced_custom_object(
                group="argoproj.io",
                version="v1alpha1",
                namespace=namespace,
                plural="workflows",
                label_selector=f"{run_label_key}={run_id}",
                _request_timeout=30,
            )
        except Exception as exc:
            if logger:
                logger.debug(
                    "Argo workflow list failed for label %s=%r: %s",
                    run_label_key,
                    run_id,
                    exc,
                )
            continue
        items = resp.get("items") or []
        if items:
            workflows = items
            break

    if not workflows:
        # Fall back to resolving the workflow name from pod labels: Argo always
        # stamps ``workflows.argoproj.io/workflow`` on the pods it creates.
        workflow_names: list[str] = []
        for run_label_key in _RUN_ID_LABEL_KEYS:
            pods = _list_pods_for_selector(
                core, namespace, f"{run_label_key}={run_id}", logger
            )
            for pod in pods:
                name = (getattr(pod.metadata, "labels", None) or {}).get(
                    "workflows.argoproj.io/workflow"
                )
                if name and name not in workflow_names:
                    workflow_names.append(name)
            if workflow_names:
                break
        for workflow_name in workflow_names:
            try:
                workflow = custom.get_namespaced_custom_object(
                    group="argoproj.io",
                    version="v1alpha1",
                    namespace=namespace,
                    plural="workflows",
                    name=workflow_name,
                    _request_timeout=30,
                )
            except Exception as exc:
                if logger:
                    logger.debug(
                        "Argo workflow get failed for %r: %s", workflow_name, exc
                    )
                continue
            workflows.append(workflow)

    failed: list[str] = []
    for workflow in workflows:
        for name in _failed_task_names_from_workflow(workflow):
            if name not in failed:
                failed.append(name)
    return failed


def _list_pods_for_selector(v1, namespace: str, selector: str, logger=None):
    try:
        return v1.list_namespaced_pod(
            namespace=namespace,
            label_selector=selector,
            _request_timeout=30,
        ).items
    except Exception as e:
        if logger:
            logger.debug("Pod list failed for selector %r: %s", selector, e)
        return []


def _pod_phase_failed(pod) -> bool:
    """Return True if pod has failed or has containers with non-zero exit codes.

    Detects both explicit Failed/Unknown phase and containers that crashed
    (e.g., CrashLoopBackOff, OOMKilled) which may still show phase as Running.
    """
    if not pod.status:
        return False
    if pod.status.phase in ("Failed", "Unknown"):
        return True
    for cs in pod.status.container_statuses or []:
        if cs.state and cs.state.terminated and cs.state.terminated.exit_code != 0:
            return True
    return False


def _list_run_pods(
    v1, namespace: str, run_id: str, failed_task_names: list[str] | None = None, logger=None
):
    """Return failed pods belonging to a pipeline run.

    Strategy:
    1. Query by standard pipeline run ID labels (pipeline/runid, pipeline/runId)
    2. If failed tasks suggest a Tekton PipelineRun wrapper, also query tekton.dev/pipelineRun
    3. If still no pods found, try extracting PipelineRun name from ANY pod's labels
       and query again (handles cases where task names are unreliable)
    """
    failed_task_names = failed_task_names or []
    pipeline_run_name = _extract_pipeline_run_name(failed_task_names)
    seen: dict[str, object] = {}

    def _add(pods) -> None:
        for pod in pods:
            if _pod_phase_failed(pod):
                seen[pod.metadata.name] = pod

    # Strategy 1: Standard run ID labels
    for run_label_key in _RUN_ID_LABEL_KEYS:
        pods = _list_pods_for_selector(v1, namespace, f"{run_label_key}={run_id}", logger)
        if pods:
            _add(pods)

    # Strategy 2: Tekton PipelineRun label (if wrapper task name detected)
    if pipeline_run_name:
        _add(
            _list_pods_for_selector(
                v1, namespace, f"tekton.dev/pipelineRun={pipeline_run_name}", logger
            )
        )

    # Strategy 3: Fallback - extract PipelineRun name from pod labels (authoritative)
    if not seen:
        # Query all pods for this run (not just failed) to find PipelineRun name
        all_pods = []
        for key in _RUN_ID_LABEL_KEYS:
            all_pods = _list_pods_for_selector(v1, namespace, f"{key}={run_id}", logger)
            if all_pods:
                break
        for pod in all_pods:
            labels = pod.metadata.labels or {}
            pr_name = labels.get("tekton.dev/pipelineRun")
            if pr_name:
                # Found authoritative PipelineRun name, query for failed pods
                tekton_pods = _list_pods_for_selector(
                    v1, namespace, f"tekton.dev/pipelineRun={pr_name}", logger
                )
                _add(tekton_pods)
                break  # Only need to find one PipelineRun name

    return list(seen.values())


def _containers_to_log(pod) -> list[str]:
    """Return all container names in a pod."""
    if not pod.spec:
        return []
    return [c.name for c in (pod.spec.containers or [])]


def _pod_belongs_to_task(pod, task_name: str) -> bool:
    labels = pod.metadata.labels or {}
    tekton_task = labels.get("tekton.dev/pipelineTask")
    if tekton_task is not None:
        return tekton_task == task_name

    # Argo's node-name annotation identifies the component even when the pod
    # name uses the shared executor template. Retries append an attempt index.
    annotations = pod.metadata.annotations or {}
    node_name = annotations.get("workflows.argoproj.io/node-name", "")
    node_name = re.sub(r"\(\d+\)$", "", node_name)
    return node_name.endswith((f".{task_name}", f".{task_name}.executor"))


def append_failed_task_pod_logs(
    lines: list[str],
    run_id: str,
    config: dict[str, Any],
    failed_task_names: list[str] | None = None,
    *,
    tail_lines: int | None = -1,
    task_name: str | None = None,
    logger=None,
) -> list[str]:
    """Fetch logs from failed pods in a pipeline run and append them to *lines*.

    Return the raw log messages from pods associated with *task_name*, if given.
    The failed task names from KFP are used for run discovery.

    Raises:
        Exception: Kubernetes API errors are propagated to caller for logging.
    """
    if tail_lines == -1:
        tail_lines = pod_log_tail_lines()

    namespace = config.get("rhoai_project")
    if not namespace:
        lines.append("\n[Missing rhoai_project (namespace); skipping pod log fetch]")
        return []

    lines.append(f"\n[Querying pod logs in namespace: {namespace}]")

    v1 = make_k8s_core_api_from_config(config)
    if v1 is None:
        lines.append(
            "\n[Missing temp_kubeconfig_path or (rhoai_token + rhoai_kfp_url); "
            "skipping pod log fetch]"
        )
        return []

    run_pods = _list_run_pods(v1, namespace, run_id, failed_task_names or [], logger)
    if not run_pods:
        pipeline_run_name = _extract_pipeline_run_name(failed_task_names or [])
        hint = f"selectors tried: pipeline/runid={run_id!r}" + (
            f", tekton.dev/pipelineRun={pipeline_run_name!r}"
            if pipeline_run_name
            else ""
        )
        lines.append(f"\n[No failed pods found for run {run_id!r}; {hint}]")
        return []

    tail_desc = f"last {tail_lines} lines" if tail_lines else "full log"
    lines.append("\n\nPOD LOGS FOR FAILED PODS:")
    lines.append("-" * 80)
    lines.append(f"Failed pods: {len(run_pods)} ({tail_desc} per container)")

    task_logs: list[str] = []
    for pod in run_pods:
        raw_logs = task_logs if task_name and _pod_belongs_to_task(pod, task_name) else None
        lines.extend(_fetch_pod_log_lines(v1, namespace, pod, tail_lines=tail_lines, raw_logs=raw_logs))
    return task_logs


def append_failed_task_pod_logs_safe(
    lines: list[str],
    run_id: str,
    config: dict[str, Any],
    failed_task_names: list[str] | None = None,
    *,
    tail_lines: int | None = -1,
    task_name: str | None = None,
    logger=None,
) -> list[str]:
    """Safe wrapper for append_failed_task_pod_logs with kubernetes availability check.

    Handles kubernetes package availability and exception logging internally.

    Args:
        lines: List to append log output to
        run_id: Pipeline run ID
        config: Functional config dict
        failed_task_names: List of failed task names from KFP API
        tail_lines: Number of log lines to fetch (-1 uses env default)
        task_name: Task whose raw pod logs should be returned
        logger: Optional logger for exception logging

    Returns:
        Raw logs from the named task's pods, or an empty list if unavailable.
    """
    try:
        import kubernetes  # noqa: F401
    except ImportError:
        lines.append(
            "\n[kubernetes package not available for pod log fetch. "
            "Install with: pip install kubernetes]"
        )
        return []

    try:
        return append_failed_task_pod_logs(
            lines,
            run_id,
            config,
            failed_task_names,
            tail_lines=tail_lines,
            task_name=task_name,
            logger=logger,
        )
    except Exception as e:
        lines.append(f"\n[Could not fetch pod logs: {e}]")
        if logger:
            logger.exception("Failed to fetch pod logs for run %s", run_id)
        return []


def fetch_logs_from_pods(
    v1, namespace: str, pods: list, tail_lines: int | None = None
) -> str:
    """Fetch logs from a list of pod objects and return a formatted string.

    Args:
        v1: Kubernetes CoreV1Api client instance
        namespace: Kubernetes namespace
        pods: List of pod objects (V1Pod instances)
        tail_lines: Number of log lines to fetch per container

    Returns:
        Formatted string with pod logs
    """
    if not pods:
        return "[No pods to fetch logs from]"
    lines = []
    for pod in pods:
        lines.extend(_fetch_pod_log_lines(v1, namespace, pod, tail_lines=tail_lines))
    return "\n".join(lines)


def _fetch_pod_log_lines(
    v1, namespace: str, pod, *, tail_lines: int | None, raw_logs: list[str] | None = None
) -> list[str]:
    """Format a pod's logs and append successful log reads to *raw_logs*, if given."""
    pod_name = pod.metadata.name
    phase = pod.status.phase if pod.status else "unknown"
    lines = [f"\n--- Pod: {pod_name} (phase: {phase}) ---"]
    containers = _containers_to_log(pod)
    if not containers:
        lines.append("[no containers]")
        return lines

    container_statuses = (
        {cs.name: cs for cs in (pod.status.container_statuses or [])}
        if pod.status
        else {}
    )
    for container_name in containers:
        cs = container_statuses.get(container_name)
        waiting_reason = ""
        if cs and cs.state and cs.state.waiting:
            waiting_reason = cs.state.waiting.reason or ""
        is_crashed = waiting_reason in _CRASH_REASONS
        log_kwargs: dict[str, Any] = {
            "name": pod_name,
            "namespace": namespace,
            "container": container_name,
            "_request_timeout": 60,
        }
        if tail_lines:
            log_kwargs["tail_lines"] = tail_lines
        try:
            log = v1.read_namespaced_pod_log(**log_kwargs)
            lines.append(f"[container: {container_name}]")
            lines.append(log if log else "(empty)")
            if log and raw_logs is not None:
                raw_logs.append(log)
        except Exception as e:
            lines.append(
                f"[container: {container_name}] error fetching current logs: {e}"
            )
        if is_crashed:
            try:
                prev_kwargs = {**log_kwargs, "previous": True}
                prev_log = v1.read_namespaced_pod_log(**prev_kwargs)
                lines.append(f"[container: {container_name} — previous run]")
                lines.append(prev_log if prev_log else "(empty)")
                if prev_log and raw_logs is not None:
                    raw_logs.append(prev_log)
            except Exception:
                pass
    return lines


def fetch_logs_by_selector(
    v1, namespace: str, label_selector: str, tail_lines: int | None = None
) -> str:
    """Fetch logs from pods matching a label selector and return a formatted string.

    For containers in CrashLoopBackOff or Error state, also fetches the previous
    terminated container's logs so crash output is visible even after a restart.

    Args:
        v1: Kubernetes CoreV1Api client instance
        namespace: Kubernetes namespace to search for pods
        label_selector: Label selector to filter pods (e.g., "pipeline/runid=xyz")
        tail_lines: Number of log lines to fetch per container

    Returns:
        Formatted string with pod logs or error message
    """
    try:
        pod_list = v1.list_namespaced_pod(
            namespace=namespace, label_selector=label_selector, _request_timeout=30
        )
        if not pod_list.items:
            return f"[No pods found with label selector {label_selector!r} in namespace {namespace!r}]"
        pod_logs = fetch_logs_from_pods(v1, namespace, pod_list.items, tail_lines=tail_lines)
        return f"Pod logs for {label_selector!r} ({len(pod_list.items)} pod(s)):\n{pod_logs}"
    except Exception as e:
        return f"[Could not fetch pod logs for {label_selector!r}: {e}]"
