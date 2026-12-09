"""KFP pipeline run state helpers shared across test suites."""

import logging
import time
from typing import Any

from autox_tests.lib.k8s_utils import get_failed_task_names_from_workflow_nodes
from autox_tests.lib.settings import parse_timeout_seconds_from_env

_logger = logging.getLogger(__name__)

_TERMINAL_STATES = frozenset({"SUCCEEDED", "SKIPPED", "CANCELLED"})
_FAILED_STATES = frozenset({"FAILED", "ERROR", "SYSTEM_ERROR"})

FAILED_TASKS_POLL_TIMEOUT_ENV = "AUTOX_FAILED_TASKS_POLL_TIMEOUT"
_DEFAULT_FAILED_TASKS_POLL_TIMEOUT = 120
_FAILED_TASKS_POLL_INTERVAL = 5.0

_NOISE_TASK_NAMES = frozenset({"root", "executor"})
# KFP compiles conditional branches into DAG nodes named ``condition-*``; they fail
# whenever a child does and their state can persist ahead of the failing leaf task.
_CONDITION_TASK_PREFIX = "condition"


def _normalize_state(state) -> str | None:
    """Normalize a state value (str or enum) to an uppercase string like 'SUCCEEDED'."""
    if state is None:
        return None
    return str(getattr(state, "name", state)).upper()


def _get_run_state(detail) -> str | None:
    """Extract the run state string from a KFP run detail object."""
    run = getattr(detail, "run", detail)
    state = getattr(run, "state", None)
    if state is None and hasattr(run, "status"):
        state = getattr(run.status, "state", None)
    return _normalize_state(state)


def _run_succeeded(detail) -> bool:
    """Return True if the run finished with SUCCEEDED state."""
    return _get_run_state(detail) == "SUCCEEDED"


def _run_failed(detail) -> bool:
    """Return True if the run finished with FAILED state (not timeout or still running)."""
    return _get_run_state(detail) == "FAILED"


def _failed_tasks_poll_timeout() -> float:
    """Return the maximum time to wait for task states to propagate (seconds)."""
    return float(
        parse_timeout_seconds_from_env(
            FAILED_TASKS_POLL_TIMEOUT_ENV, _DEFAULT_FAILED_TASKS_POLL_TIMEOUT
        )
    )


def _collect_failed_tasks(run_obj) -> dict[str, Any]:
    """Return failed KFP task details keyed by display name."""
    rd = getattr(run_obj, "run_details", None)
    task_list = getattr(rd, "task_details", None) if rd else None

    failed: dict[str, Any] = {}
    if not task_list:
        return failed

    for task in task_list:
        name = getattr(task, "display_name", None) or getattr(task, "task_id", "?")
        state_str = _normalize_state(getattr(task, "state", None)) or ""
        if name in _NOISE_TASK_NAMES or name.endswith("-driver"):
            continue
        if state_str in _FAILED_STATES:
            failed[name] = task
    return failed


def _is_condition_dag_node(name: str) -> bool:
    """Return True for compiled conditional-branch DAG nodes (not real tasks)."""
    return name == _CONDITION_TASK_PREFIX or name.startswith(
        f"{_CONDITION_TASK_PREFIX}-"
    )


def _get_failed_task_names(client, run_id: str, config: dict | None = None) -> list[str]:
    """Return display names of failed tasks from KFP or the Argo workflow."""
    return list(_get_failed_tasks(client, run_id, config))


def _get_failed_tasks(
    client, run_id: str, config: dict | None = None, *, expected_task: str | None = None
) -> dict[str, Any]:
    """Return failed task details keyed by name, using None for Argo-only tasks.

    The result includes conditional DAG nodes from KFP, which fail whenever a
    child does. They are noise in the assertion message but cannot be filtered on
    ``child_tasks``: a leaf container task reports its driver and container-impl pods there
    too, so that check drops every task.

    For Tekton-backed managed pipelines the KFP launcher sets the run/DAG state directly,
    while the persistence agent writes per-task states into ``run_details.task_details``
    later. A run can therefore already be FAILED while ``task_details`` still shows the
    failing task as RUNNING or omits it entirely. Rather than give up after a short fixed
    window, poll until at least one failed *leaf* task state has propagated (a
    ``condition-*`` DAG node flipping to FAILED is not enough) or until the deadline
    (``AUTOX_FAILED_TASKS_POLL_TIMEOUT`` seconds, default 120) expires. When an
    expected task is given, wait for that task even if other failures have propagated.

    When ``config`` is supplied, Argo Workflow node states are also consulted on each
    poll. Argo updates ``Workflow.status.nodes`` independently of the KFP persistence
    agent, so this recovers the failing task even when ``task_details`` is never
    populated (observed with a degraded KFP API / persistence agent). It is also
    consulted when ``get_run`` itself raises, so a persistently failing KFP read
    does not hide a failing task recorded in the workflow.
    """
    timeout = _failed_tasks_poll_timeout()
    deadline = time.monotonic() + timeout
    attempt = 0
    last_exc: Exception | None = None
    failed: dict[str, Any] = {}
    run_state = ""

    while True:
        attempt += 1
        try:
            run_detail = client.get_run(run_id)
            run_obj = getattr(run_detail, "run", run_detail)
            run_state = _normalize_state(getattr(run_obj, "state", None)) or ""
            failed = _collect_failed_tasks(run_obj)
        except Exception as exc:
            last_exc = exc
            failed = {}
            _logger.warning(
                "Could not get failed task names for run %s (attempt %d): %s",
                run_id,
                attempt,
                exc,
            )
        else:
            last_exc = None
            task_reported = (
                expected_task in failed
                if expected_task is not None
                else any(not _is_condition_dag_node(name) for name in failed)
            )
            if task_reported or run_state in _TERMINAL_STATES:
                return failed

        # Consult Argo both after a successful read that still lacks a failed
        # leaf task and after a KFP read error: Argo advances its own
        # Workflow.status independently of the KFP API/persistence agent, so it
        # can surface the failing task even when get_run() keeps raising.
        if config is not None:
            workflow_failed = get_failed_task_names_from_workflow_nodes(
                config, run_id, logger=_logger
            )
            if workflow_failed and (expected_task is None or expected_task in workflow_failed):
                return dict.fromkeys(workflow_failed)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break

        sleep_for = min(_FAILED_TASKS_POLL_INTERVAL, remaining)
        _logger.debug(
            "No matching failed tasks for run %s yet (attempt %d, run_state=%s) — "
            "polling again in %.0fs (%.0fs of %.0fs budget elapsed)",
            run_id,
            attempt,
            run_state,
            sleep_for,
            timeout - remaining,
            timeout,
        )
        time.sleep(sleep_for)

    if last_exc is not None:
        _logger.warning(
            "Gave up polling failed task names for run %s after %.0fs, last error: %s",
            run_id,
            timeout,
            last_exc,
        )
    else:
        _logger.warning(
            "No matching failed task states propagated for run %s within %.0fs", run_id, timeout
        )
    return failed
