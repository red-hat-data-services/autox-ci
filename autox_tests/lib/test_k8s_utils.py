"""Unit tests for Kubernetes helpers used by pipeline failure diagnostics."""

from __future__ import annotations

import base64
import gzip
import json

import pytest

from autox_tests.lib import k8s_utils

pytestmark = pytest.mark.config


def _workflow(nodes: dict, name: str = "wf") -> dict:
    return {"metadata": {"name": name}, "status": {"nodes": nodes}}


def _node(node_type: str, phase: str, display_name: str, name: str | None = None) -> dict:
    return {
        "type": node_type,
        "phase": phase,
        "displayName": display_name,
        "name": name or display_name,
    }


def test_failed_task_names_ignore_pipeline_scaffolding():
    workflow = _workflow(
        {
            "1": _node("DAG", "Failed", "wf", name="wf"),
            "2": _node("DAG", "Failed", "root", name="wf.root"),
            "3": _node(
                "DAG",
                "Failed",
                "condition-branches-1",
                name="wf.root.condition-branches-1",
            ),
            "4": _node(
                "DAG",
                "Failed",
                "condition-4",
                name="wf.root.condition-branches-1.condition-4",
            ),
            "5": _node(
                "DAG",
                "Failed",
                "autogluon-models-training-3",
                name="wf.root.condition-4.autogluon-models-training-3",
            ),
            "6": _node(
                "DAG",
                "Succeeded",
                "automl-data-loader-3",
                name="wf.root.condition-4.automl-data-loader-3",
            ),
            "7": _node(
                "Pod",
                "Failed",
                "executor",
                name="wf.root.condition-4.autogluon-models-training-3.executor",
            ),
            "8": _node("Skipped", "Skipped", "condition-3", name="wf.root.condition-3"),
        }
    )

    assert k8s_utils._failed_task_names_from_workflow(workflow) == [
        "autogluon-models-training-3"
    ]


def test_failed_task_names_decode_compressed_nodes():
    nodes = {
        "1": _node("DAG", "Failed", "wf", name="wf"),
        "2": _node("DAG", "Failed", "timeseries-models-training-2", name="wf.root.ts-2"),
        "3": _node("Pod", "Failed", "executor", name="wf.root.ts-2.executor"),
    }
    compressed = base64.b64encode(gzip.compress(json.dumps(nodes).encode())).decode()
    workflow = {"metadata": {"name": "wf"}, "status": {"compressedNodes": compressed}}

    assert k8s_utils._failed_task_names_from_workflow(workflow) == [
        "timeseries-models-training-2"
    ]


def test_failed_task_names_empty_when_no_status():
    assert k8s_utils._failed_task_names_from_workflow({}) == []


def test_failed_task_names_ignores_invalid_compressed_nodes():
    workflow = {"status": {"compressedNodes": "not-valid"}}
    assert k8s_utils._failed_task_names_from_workflow(workflow) == []
