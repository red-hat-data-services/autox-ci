"""Local unit tests for AutoRAG utility helpers."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autox_tests.autorag.configs.configs import (
    get_indexing_configs_for_run,
    get_test_configs_for_run,
)
from autox_tests.autorag import utils
from autox_tests.autorag.utils import get_uploaded_document_names, upload_test_datasets
from autox_tests.lib import k8s_utils, kfp_run_state


pytestmark = pytest.mark.config

_VALIDATION_TASK = "validate-optimization-models"
_VALIDATION_ERROR = "embedding_models must be empty for direct models."


def _failed_kfp_run(*task_errors):
    return SimpleNamespace(
        state="FAILED",
        run_details=SimpleNamespace(task_details=[
            SimpleNamespace(display_name=name, state="FAILED", error=SimpleNamespace(message=message))
            for name, message in task_errors
        ]),
    )


@pytest.mark.parametrize("source", ["task-error", "failed-pod-logs", "workflow-node"])
def test_direct_candidate_rejection_accepts_validation_message(monkeypatch, source) -> None:
    task_error, pod_logs = (_VALIDATION_ERROR, "") if source == "task-error" else ("exit 1", _VALIDATION_ERROR)
    run = _failed_kfp_run((_VALIDATION_TASK, task_error))
    if source == "workflow-node":
        run = _failed_kfp_run()
        monkeypatch.setattr(
            kfp_run_state, "get_failed_task_names_from_workflow_nodes",
            lambda config, run_id, logger: [_VALIDATION_TASK],
        )
    client = SimpleNamespace(get_run=lambda _: run)
    monkeypatch.setattr(utils, "append_failed_task_pod_logs_safe", lambda *args, **kwargs: [pod_logs])

    utils._assert_expected_task_failure(
        client, "run-id", {}, task_name=_VALIDATION_TASK, error_message=_VALIDATION_ERROR
    )


@pytest.mark.parametrize("validator_failed", [False, True])
def test_direct_candidate_rejection_rejects_unrelated_failures(monkeypatch, validator_failed) -> None:
    tasks = [("documents-discovery", _VALIDATION_ERROR)]
    if validator_failed:
        tasks.append((_VALIDATION_TASK, "Image pull failed"))
    client = SimpleNamespace(get_run=lambda _: _failed_kfp_run(*tasks))
    monkeypatch.setattr(kfp_run_state, "_failed_tasks_poll_timeout", lambda: 0.0)
    monkeypatch.setattr(utils, "append_failed_task_pod_logs_safe", lambda *args, **kwargs: [])

    expected = "expected 'embedding_models" if validator_failed else f"expected {_VALIDATION_TASK} to fail"
    with pytest.raises(AssertionError, match=expected):
        utils._assert_expected_task_failure(
            client, "run-id", {}, task_name=_VALIDATION_TASK, error_message=_VALIDATION_ERROR
        )


@pytest.mark.parametrize("backend", ["tekton", "argo"])
@pytest.mark.parametrize("message_source", ["named-pod", "other-pod", "log-api-error"])
def test_direct_candidate_rejection_matches_only_named_pod_logs(monkeypatch, backend, message_source) -> None:
    other_task = f"{_VALIDATION_TASK}-other"

    def failed_pod(name, task):
        labels = {"tekton.dev/pipelineTask": task} if backend == "tekton" else {}
        annotations = {"workflows.argoproj.io/node-name": f"wf.root.{task}.executor(1)"} if backend == "argo" else {}
        return SimpleNamespace(
            metadata=SimpleNamespace(name=name, labels=labels, annotations=annotations),
            status=SimpleNamespace(phase="Failed", container_statuses=[]),
            spec=SimpleNamespace(containers=[SimpleNamespace(name="main")]),
        )

    pods = [failed_pod("executor-a", _VALIDATION_TASK), failed_pod("executor-b", other_task)]

    def read_log(name, **kwargs):
        if name == "executor-b" or message_source == "named-pod":
            return _VALIDATION_ERROR
        if message_source == "log-api-error":
            raise RuntimeError(_VALIDATION_ERROR)
        return "Validator exited without reporting a validation error"

    core = SimpleNamespace(
        list_namespaced_pod=lambda *, label_selector, **kwargs: SimpleNamespace(
            items=pods if label_selector == "pipeline/runid=run-id" else []
        ),
        read_namespaced_pod_log=read_log,
    )
    monkeypatch.setattr(k8s_utils, "make_k8s_core_api_from_config", lambda _: core)
    client = SimpleNamespace(get_run=lambda _: _failed_kfp_run((_VALIDATION_TASK, ""), (other_task, "")))
    config = {"rhoai_project": "project"}

    if message_source == "named-pod":
        utils._assert_expected_task_failure(
            client, "run-id", config, task_name=_VALIDATION_TASK, error_message=_VALIDATION_ERROR
        )
    else:
        with pytest.raises(AssertionError, match=f"from {_VALIDATION_TASK}") as failure:
            utils._assert_expected_task_failure(
                client, "run-id", config, task_name=_VALIDATION_TASK, error_message=_VALIDATION_ERROR
            )
        assert f"--- Pod: executor-b (phase: Failed) ---\n[container: main]\n{_VALIDATION_ERROR}" in str(failure.value)


@pytest.mark.parametrize(("inference_pattern", "generation_secret", "indexing_overrides", "expected_error"), [
    ("Pattern2", "generate", {}, "one pattern directory"),
    ("Pattern1", "embed", {}, "direct generation binding"),
    ("Pattern1", "generate", {"embedding_model_secret_name": "other"}, "indexing blueprint.*use Secret"),
    ("Pattern1", "generate", {"embedding_model_base_url": "https://embed.example.invalid/v1"}, "obsolete inputs"),
    ("Pattern1", "generate", {"generation_model_base_url": "https://generate.example.invalid/v1"}, "obsolete inputs"),
    ("Pattern1", "generate", {"maas_secret_name": "maas"}, "maas_secret_name to be absent or empty"),
    ("Pattern1", "generate", {"maas_secret_name": ""}, None),
    ("Pattern1", "generate", {}, None),
])
def test_validates_direct_bindings_and_indexing_blueprint(
    inference_pattern, generation_secret, indexing_overrides, expected_error,
) -> None:
    pattern = {
        "settings": {
            "embedding": {"binding": {"type": "direct", "secret_name": "embed"}},
            "generation": {"binding": {"type": "direct", "secret_name": generation_secret}},
        },
        "indexing": {"pipeline_spec": {"parameters": {"embedding_model_secret_name": "embed", **indexing_overrides}}},
    }

    def get_object(*, Bucket, Key):
        assert (Bucket, Key) == ("artifacts", "patterns/Pattern1/pattern.json")
        return {"Body": io.BytesIO(json.dumps(pattern).encode())}

    args = (
        SimpleNamespace(get_object=get_object), "artifacts",
        "patterns/Pattern1/indexing.ipynb", f"patterns/{inference_pattern}/inference.ipynb",
        {"embedding": "embed", "generation": "generate"},
    )
    if expected_error:
        with pytest.raises(AssertionError, match=expected_error):
            utils._validate_direct_model_pattern(*args)
    else:
        utils._validate_direct_model_pattern(*args)


class _RecordingS3:
    """Minimal S3 stand-in that records uploads instead of calling the API."""

    def __init__(self) -> None:
        self.uploaded: list[tuple[str, str]] = []

    def upload_file(self, filename, bucket, key, ExtraArgs=None) -> None:
        self.uploaded.append((bucket, key))


def test_get_uploaded_document_names_uses_empty_prefix_for_whole_bucket(monkeypatch) -> None:
    """An empty input_data_keys list makes the pipeline scan the complete bucket."""
    seen = {}

    def fake_list_s3_objects(s3_client, bucket, prefix):
        seen.update(s3_client=s3_client, bucket=bucket, prefix=prefix)
        return [
            {"Key": "documents/a.md"},
            {"Key": "documents/b.txt"},
            {"Key": "documents/"},
        ]

    monkeypatch.setattr(
        "autox_tests.lib.s3_data.list_s3_objects", fake_list_s3_objects
    )

    assert get_uploaded_document_names("client", "input-bucket", []) == {"a.md", "b.txt"}
    assert seen == {"s3_client": "client", "bucket": "input-bucket", "prefix": ""}


def test_get_uploaded_document_names_unions_all_input_prefixes(monkeypatch) -> None:
    """Multiple configured prefixes must match ai4rag's union-based discovery."""
    seen_prefixes = []

    def fake_list_s3_objects(_s3_client, _bucket, prefix):
        seen_prefixes.append(prefix)
        return [{"Key": f"{prefix}document.md"}]

    monkeypatch.setattr(
        "autox_tests.lib.s3_data.list_s3_objects", fake_list_s3_objects
    )

    assert get_uploaded_document_names("client", "input-bucket", ["set-a", "set-b/"]) == {
        "document.md"
    }
    assert seen_prefixes == ["set-a/", "set-b/"]


def test_too_many_input_prefixes_scenario_has_eleven_entries() -> None:
    """The negative scenario must exceed ai4rag's supported ten-prefix limit."""
    config = next(c for c in get_test_configs_for_run("negative") if c.id == "TC-F-4")

    assert len(config.input_data_keys or []) == 11


def test_upload_test_datasets_matches_exact_parent_and_leaf(tmp_path) -> None:
    """Each key is provisioned from the same-named dataset under the same parent."""
    for name in ("audio", "rh_summit_2026"):
        (tmp_path / name / "documents").mkdir(parents=True)
        (tmp_path / name / "documents" / "doc.md").write_text(name)

    s3 = _RecordingS3()
    uploaded = upload_test_datasets(
        s3,
        "inputs",
        [
            "datasets/rag/audio/documents",
            "datasets/rag/rh_summit_2026/documents",
        ],
        tmp_path,
    )

    assert uploaded == [
        "datasets/rag/audio/documents/doc.md",
        "datasets/rag/rh_summit_2026/documents/doc.md",
    ]
    assert s3.uploaded == [
        ("inputs", "datasets/rag/audio/documents/doc.md"),
        ("inputs", "datasets/rag/rh_summit_2026/documents/doc.md"),
    ]


def test_upload_test_datasets_skips_declared_absent_prefix(tmp_path) -> None:
    """A declared-absent key must never be provisioned, even with a same-named dataset."""
    (tmp_path / "audio" / "documents").mkdir(parents=True)
    (tmp_path / "audio" / "documents" / "story.mp3").write_text("audio")

    s3 = _RecordingS3()
    uploaded = upload_test_datasets(
        s3,
        "inputs",
        ["non/existing/path/to/documents", "datasets/rag/audio/documents"],
        tmp_path,
        s3_upload_absent_keys={"non/existing/path/to/documents"},
    )

    assert uploaded == ["datasets/rag/audio/documents/story.mp3"]
    assert s3.uploaded == [("inputs", "datasets/rag/audio/documents/story.mp3")]


def test_upload_test_datasets_skips_declared_absent_file(tmp_path) -> None:
    """The file (extension) branch must also honour declared-absent keys."""
    (tmp_path / "rh_summit_2026").mkdir()
    (tmp_path / "rh_summit_2026" / "benchmark_data.json").write_text("{}")

    s3 = _RecordingS3()
    uploaded = upload_test_datasets(
        s3,
        "test",
        [
            "datasets/rag/rh_summit_2026/benchmark_data.json",
            "non/existing/benchmark_data.json",
        ],
        tmp_path,
        s3_upload_absent_keys={"non/existing/benchmark_data.json"},
    )

    assert uploaded == ["datasets/rag/rh_summit_2026/benchmark_data.json"]
    assert s3.uploaded == [("test", "datasets/rag/rh_summit_2026/benchmark_data.json")]


def test_upload_test_datasets_raises_for_undeclared_unmatched_key(tmp_path) -> None:
    """An unexpected gap must fail loudly instead of silently provisioning nothing."""
    (tmp_path / "audio" / "documents").mkdir(parents=True)

    with pytest.raises(RuntimeError, match="s3_upload_absent_keys"):
        upload_test_datasets(
            _RecordingS3(),
            "inputs",
            ["datasets/rag/audio/documents", "non/existing/path/to/documents"],
            tmp_path,
        )


def test_upload_test_datasets_does_not_fuzzy_match_parent(tmp_path) -> None:
    """An unlisted, partially-similar parent must not be matched heuristically."""
    (tmp_path / "rh_summit_2026" / "documents").mkdir(parents=True)
    (tmp_path / "rh_summit_2026" / "documents" / "notes.md").write_text("text")

    with pytest.raises(RuntimeError, match="s3_upload_absent_keys"):
        upload_test_datasets(
            _RecordingS3(),
            "inputs",
            ["datasets/rag/rh_summit_2030/documents"],
            tmp_path,
        )


def test_mixed_scenario_uploads_real_key_and_skips_absent_ones(tmp_path) -> None:
    """TC-F-4 mixes one real dataset with ten intentionally-absent prefixes."""
    config = next(c for c in get_test_configs_for_run("negative") if c.id == "TC-F-4")
    (tmp_path / "rh_summit_2026" / "documents").mkdir(parents=True)
    (tmp_path / "rh_summit_2026" / "documents" / "notes.md").write_text("text")

    s3 = _RecordingS3()
    uploaded = upload_test_datasets(
        s3,
        "inputs",
        config.input_data_keys or [],
        tmp_path,
        s3_upload_absent_keys=set(config.s3_upload_absent_keys or []),
    )

    assert uploaded == ["datasets/rag/rh_summit_2026/documents/notes.md"]
    assert s3.uploaded == [("inputs", "datasets/rag/rh_summit_2026/documents/notes.md")]


def test_negative_indexing_scenario_prefix_is_not_uploaded() -> None:
    """IDX-F-2 expects documents-discovery to fail on a prefix that has no objects."""
    config = next(
        c for c in get_indexing_configs_for_run("negative") if c.id == "IDX-F-2"
    )
    s3 = _RecordingS3()

    uploaded = upload_test_datasets(
        s3,
        "inputs",
        config.input_data_keys or [],
        Path(__file__).parent / "data",
        s3_upload_absent_keys=set(config.s3_upload_absent_keys or []),
    )

    assert uploaded == []
    assert s3.uploaded == []


@pytest.mark.parametrize("getter", [get_test_configs_for_run, get_indexing_configs_for_run])
def test_s3_upload_absent_keys_are_subset_of_input_data_keys(getter) -> None:
    """Every declared-absent key must also be configured as an input key."""
    for pass_type in ("positive", "negative"):
        for config in getter(pass_type):
            absent = set(config.s3_upload_absent_keys or [])
            assert absent <= set(config.input_data_keys or []), config.id
