"""Unit tests for Kubernetes helpers used by pipeline failure diagnostics."""

from __future__ import annotations

import pytest

from autox_tests.lib import k8s_utils

pytestmark = pytest.mark.config


def _workflow(nodes: dict) -> dict:
    return {"status": {"nodes": nodes}}


def test_failed_leaf_nodes_only_returns_failed_pods():
    workflow = _workflow(
        {
            "1": {
                "type": "DAG",
                "phase": "Failed",
                "displayName": "root",
                "children": ["2"],
            },
            "2": {
                "type": "Pod",
                "phase": "Failed",
                "displayName": "autogluon-models-training-3",
            },
            "3": {
                "type": "Pod",
                "phase": "Succeeded",
                "displayName": "automl-data-loader-3",
            },
            "4": {"type": "Pod", "phase": "Running", "displayName": "condition-4"},
            "5": {
                "type": "Pod",
                "phase": "Error",
                "displayName": "autogluon-models-training-7",
            },
        }
    )

    assert k8s_utils._failed_leaf_nodes_from_workflow(workflow) == [
        "autogluon-models-training-3",
        "autogluon-models-training-7",
    ]


def test_failed_leaf_nodes_skips_aggregate_nodes_without_type():
    workflow = _workflow(
        {
            "1": {
                "phase": "Failed",
                "displayName": "condition-branches-1",
                "children": ["2"],
            },
            "2": {"phase": "Failed", "displayName": "autogluon-models-training-3"},
        }
    )

    assert k8s_utils._failed_leaf_nodes_from_workflow(workflow) == [
        "autogluon-models-training-3"
    ]


def test_failed_leaf_nodes_empty_when_no_status():
    assert k8s_utils._failed_leaf_nodes_from_workflow({}) == []
