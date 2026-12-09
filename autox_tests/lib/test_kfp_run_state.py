"""Unit tests for the KFP pipeline run state helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from autox_tests.lib import kfp_run_state

pytestmark = pytest.mark.config


class _FakeClock:
    """Monotonic clock whose ``sleep`` advances time without actually sleeping."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _task(name: str, state: str) -> SimpleNamespace:
    return SimpleNamespace(display_name=name, state=state)


def _detail(state: str, tasks: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(
        run=SimpleNamespace(
            state=state,
            run_details=SimpleNamespace(task_details=tasks),
        )
    )


class _ScriptedClient:
    """Return scripted run details, repeating the last one when exhausted."""

    def __init__(self, details: list[SimpleNamespace]) -> None:
        self._details = details
        self.calls = 0

    def get_run(self, run_id: str) -> SimpleNamespace:
        detail = self._details[min(self.calls, len(self._details) - 1)]
        self.calls += 1
        return detail


def _install_clock(monkeypatch) -> _FakeClock:
    clock = _FakeClock()
    monkeypatch.setattr(kfp_run_state, "time", clock)
    return clock


def test_polls_until_failed_task_propagates(monkeypatch):
    clock = _install_clock(monkeypatch)
    stale = _detail(
        "FAILED",
        [_task("condition-4", "RUNNING"), _task("condition-branches-1", "RUNNING")],
    )
    # Condition DAG nodes can flip to FAILED before the failing leaf task is persisted.
    condition_only = _detail(
        "FAILED",
        [
            _task("condition-branches-1", "FAILED"),
            _task("condition-4", "FAILED"),
        ],
    )
    propagated = _detail(
        "FAILED",
        [
            _task("root", "FAILED"),
            _task("condition-branches-1", "FAILED"),
            _task("condition-4", "FAILED"),
            _task("autogluon-models-training-3", "FAILED"),
            _task("autogluon-models-training-3-driver", "FAILED"),
        ],
    )
    client = _ScriptedClient([stale, condition_only, condition_only, propagated])

    result = kfp_run_state._get_failed_task_names(client, "run-1")

    assert result == [
        "condition-branches-1",
        "condition-4",
        "autogluon-models-training-3",
    ]
    assert client.calls == 4
    assert clock.now == pytest.approx(15.0)


def test_gives_up_at_default_deadline(monkeypatch):
    clock = _install_clock(monkeypatch)
    client = _ScriptedClient([_detail("FAILED", [_task("condition-4", "RUNNING")])])

    result = kfp_run_state._get_failed_task_names(client, "run-2")

    assert result == []
    assert clock.now == pytest.approx(120.0)
    assert client.calls == 25


def test_waits_for_expected_failed_task_details(monkeypatch):
    clock = _install_clock(monkeypatch)
    expected = "validate-optimization-models"
    unrelated = "documents-discovery"
    validator = _task(expected, "FAILED")
    validator.error = SimpleNamespace(message="invalid model selection")
    client = _ScriptedClient([
        _detail("FAILED", [_task(unrelated, "FAILED")]),
        _detail("FAILED", [validator]),
    ])
    monkeypatch.setattr(
        kfp_run_state, "get_failed_task_names_from_workflow_nodes",
        lambda config, run_id, logger: [unrelated],
    )

    result = kfp_run_state._get_failed_tasks(
        client, "run-expected", config={"rhoai_project": "ns"}, expected_task=expected
    )

    assert result == {expected: validator}
    assert client.calls == 2
    assert clock.now == pytest.approx(5.0)


def test_honours_poll_timeout_env(monkeypatch):
    clock = _install_clock(monkeypatch)
    monkeypatch.setenv(kfp_run_state.FAILED_TASKS_POLL_TIMEOUT_ENV, "10")
    client = _ScriptedClient([_detail("FAILED", [])])

    result = kfp_run_state._get_failed_task_names(client, "run-3")

    assert result == []
    assert clock.now == pytest.approx(10.0)


def test_returns_condition_nodes_as_last_resort(monkeypatch):
    clock = _install_clock(monkeypatch)
    condition_only = _detail("FAILED", [_task("condition-4", "FAILED")])
    client = _ScriptedClient([condition_only])

    result = kfp_run_state._get_failed_task_names(client, "run-6")

    assert result == ["condition-4"]
    assert clock.now == pytest.approx(120.0)


def test_falls_back_to_workflow_nodes(monkeypatch):
    clock = _install_clock(monkeypatch)
    calls: list[tuple] = []

    def _argo(config, run_id, logger=None):
        calls.append((config, run_id))
        return ["autogluon-models-training-3"]

    monkeypatch.setattr(
        kfp_run_state, "get_failed_task_names_from_workflow_nodes", _argo
    )
    client = _ScriptedClient([_detail("FAILED", [_task("condition-4", "RUNNING")])])

    result = kfp_run_state._get_failed_task_names(
        client, "run-7", config={"rhoai_project": "ns"}
    )

    assert result == ["autogluon-models-training-3"]
    assert calls == [({"rhoai_project": "ns"}, "run-7")]
    assert client.calls == 1
    assert clock.now == 0.0


def test_prefers_task_details_over_workflow_nodes(monkeypatch):
    _install_clock(monkeypatch)
    calls: list[str] = []

    def _argo(config, run_id, logger=None):
        calls.append(run_id)
        return ["some-other-task"]

    monkeypatch.setattr(
        kfp_run_state, "get_failed_task_names_from_workflow_nodes", _argo
    )
    client = _ScriptedClient(
        [_detail("FAILED", [_task("autogluon-models-training-3", "FAILED")])]
    )

    result = kfp_run_state._get_failed_task_names(
        client, "run-8", config={"rhoai_project": "ns"}
    )

    assert result == ["autogluon-models-training-3"]
    assert calls == []


def test_does_not_query_workflow_nodes_without_config(monkeypatch):
    _install_clock(monkeypatch)

    def _argo(config, run_id, logger=None):
        raise AssertionError("workflow fallback must not run without config")

    monkeypatch.setattr(
        kfp_run_state, "get_failed_task_names_from_workflow_nodes", _argo
    )
    client = _ScriptedClient([_detail("FAILED", [_task("condition-4", "FAILED")])])

    assert kfp_run_state._get_failed_task_names(client, "run-9") == ["condition-4"]


def test_succeeded_run_returns_immediately(monkeypatch):
    clock = _install_clock(monkeypatch)
    client = _ScriptedClient([_detail("SUCCEEDED", [])])

    assert kfp_run_state._get_failed_task_names(client, "run-4") == []
    assert client.calls == 1
    assert clock.now == 0.0


def test_retries_after_transient_error(monkeypatch):
    clock = _install_clock(monkeypatch)

    class _FlakyClient:
        def __init__(self) -> None:
            self.calls = 0

        def get_run(self, run_id: str) -> SimpleNamespace:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("connection reset")
            return _detail(
                "FAILED", [_task("autogluon-models-training-3", "FAILED")]
            )

    client = _FlakyClient()

    assert kfp_run_state._get_failed_task_names(client, "run-5") == [
        "autogluon-models-training-3"
    ]
    assert client.calls == 2
    assert clock.now == pytest.approx(5.0)


def test_falls_back_to_workflow_nodes_after_repeated_get_run_errors(monkeypatch):
    clock = _install_clock(monkeypatch)

    def _argo(config, run_id, logger=None):
        return ["autogluon-models-training-3"]

    monkeypatch.setattr(
        kfp_run_state, "get_failed_task_names_from_workflow_nodes", _argo
    )

    class _AlwaysRaises:
        def __init__(self) -> None:
            self.calls = 0

        def get_run(self, run_id: str) -> SimpleNamespace:
            self.calls += 1
            raise RuntimeError("kfp api unavailable")

    client = _AlwaysRaises()

    result = kfp_run_state._get_failed_task_names(
        client, "run-err", config={"rhoai_project": "ns"}
    )

    assert result == ["autogluon-models-training-3"]
    assert client.calls == 1
    assert clock.now == 0.0
