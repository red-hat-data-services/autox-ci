"""Shared utilities for AutoRAG functional tests."""

import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

from autox_tests.lib.k8s_utils import append_failed_task_pod_logs_safe
from autox_tests.lib.kfp_run_state import _get_failed_task_names, _get_failed_tasks, _normalize_state  # noqa: F401
from autox_tests.lib.notebooks import run_notebooks_as_k8s_job
from autox_tests.lib.s3_data import read_s3_json, upload_file_to_s3

logger = logging.getLogger(__name__)


def _make_docrag_run_name():
    """Return a run name: docrag-func-<6 hex chars>-<YYYYMMDD-HHMMSS>."""
    hex_part = secrets.token_hex(3)
    time_part = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"autorag-func-test-{hex_part}-{time_part}"


def _run_pipeline_and_wait(client, pipeline_target, arguments, timeout):
    """Submit pipeline run and wait for completion; return run_id and run detail."""
    from autox_tests.lib.managed_pipelines import submit_pipeline_run_and_wait

    run_name = _make_docrag_run_name()
    return submit_pipeline_run_and_wait(
        client,
        pipeline_target,
        arguments,
        run_name=run_name,
        timeout=timeout,
    )



def _collect_failure_details(client, run_id, config=None):
    """Collect failure details from a failed pipeline run via the Kubernetes API.

    Uses the Kubernetes client to find failed pods in the run and fetches their logs. Task-level
    metadata is still pulled from the KFP v2 API for context.

    Args:
        client: KFP client instance (used for run-level / task-level metadata).
        run_id: The pipeline run ID.
        config: Functional config dict with ``rhoai_token``, ``rhoai_kfp_url``,
            and ``rhoai_project`` keys used for Kubernetes authentication.

    Returns:
        Formatted string with failure details and pod logs.
    """
    lines = [f"\n{'=' * 80}", f"FAILURE DETAILS FOR RUN: {run_id}", "=" * 80]
    failed_task_names: list[str] = []

    # --- Run-level and task-level details from KFP v2 API ---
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
            _INTERNAL_SUFFIXES = ("-driver",)
            _INTERNAL_NAMES = ("root", "executor")

            for task in task_list:
                name = getattr(task, "display_name", None) or getattr(task, "task_id", "?")
                state = getattr(task, "state", None)
                state_str = _normalize_state(state) or "NOT_STARTED"

                if name in _INTERNAL_NAMES or any(name.endswith(s) for s in _INTERNAL_SUFFIXES):
                    continue

                if state_str in ("FAILED", "ERROR", "SYSTEM_ERROR"):
                    lines.append(f"\nFAILED TASK: {name}")
                    lines.append(f"  State: {state_str}")

                    task_error = getattr(task, "error", None)
                    if task_error:
                        error_msg = getattr(task_error, "message", str(task_error))
                        lines.append(f"  Error: {error_msg}")

                    failed_task_names.append(name)

                    start = getattr(task, "start_time", None)
                    end = getattr(task, "end_time", None)
                    if start and end:
                        lines.append(f"  Duration: {start} -> {end}")
                else:
                    lines.append(f"  TASK: {name} — {state_str}")
        else:
            lines.append("\n[No task_details in run response]")
    except Exception as e:
        lines.append(f"\n[Could not fetch run details from KFP API: {e}]")

    if config:
        append_failed_task_pod_logs_safe(
            lines,
            run_id,
            config,
            failed_task_names,
            logger=logger,
        )

    lines.append("=" * 80)
    return "\n".join(lines)


def _assert_expected_task_failure(client, run_id, config, *, task_name, error_message):
    """Require the named task to fail and verify its validation message."""
    failed_tasks = _get_failed_tasks(client, run_id, config=config, expected_task=task_name)
    assert task_name in failed_tasks, (
        f"Run {run_id} expected {task_name} to fail. Failed tasks: {list(failed_tasks)}"
    )
    error = getattr(failed_tasks[task_name], "error", None)
    task_error = (getattr(error, "message", None) or str(error)) if error else ""
    if not error_message or error_message in task_error:
        logger.info("Run %s failed in %s: %s", run_id, task_name, task_error)
        return

    lines: list[str] = []
    task_logs = append_failed_task_pod_logs_safe(
        lines, run_id, config, list(failed_tasks), task_name=task_name, logger=logger
    )
    pod_diagnostics = "\n".join(lines)
    logger.info("%s", pod_diagnostics)
    assert any(error_message in log for log in task_logs), (
        f"Run {run_id} expected {error_message!r} from {task_name}. "
        f"KFP task error: {task_error or '(none)'}\n{pod_diagnostics}"
    )


def _validate_artifacts_in_s3(s3_client, bucket, prefix):
    """List and categorize S3 artifacts under prefix.

    Returns:
        Dict with keys: "pattern_keys", "indexing_notebook_keys", "inference_notebook_keys",
        "evaluation_results_keys", "leaderboard_keys", "responses_body_keys", "all_keys".

    Raises:
        AssertionError: If S3 listing fails.
    """
    result = {
        "pattern_keys": [],
        "indexing_notebook_keys": [],
        "inference_notebook_keys": [],
        "evaluation_results_keys": [],
        "leaderboard_keys": [],
        "responses_body_keys": [],
        "all_keys": [],
    }
    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents") or []:
                key = obj["Key"]
                result["all_keys"].append(key)
                lower_key = key.lower()
                if key.endswith("pattern.json") or "rag_patterns" in lower_key:
                    result["pattern_keys"].append(key)
                if key.endswith(".ipynb") and "indexing" in lower_key:
                    result["indexing_notebook_keys"].append(key)
                if key.endswith(".ipynb") and "inference" in lower_key:
                    result["inference_notebook_keys"].append(key)
                if "evaluation_results.json" in key:
                    result["evaluation_results_keys"].append(key)
                if "leaderboard" in lower_key or key.endswith(".html") or key.endswith("/leaderboard_html"):
                    result["leaderboard_keys"].append(key)
                if "v1_responses_body.json" in key:
                    result["responses_body_keys"].append(key)
    except Exception as e:
        raise AssertionError(f"Failed to list S3 artifacts under s3://{bucket}/{prefix}: {e}") from e
    return result


def _plural(kind: str) -> str:
    """Return the plural form of a candidate kind for log messages."""
    return "directories" if kind == "directory" else f"{kind}s"


def _match_by_parent(candidates: list[Path], parent: str) -> list[Path]:
    """Return candidates whose parent directory name equals *parent*, sorted."""
    return sorted(candidate for candidate in candidates if candidate.parent.name == parent)


def _select_local_candidate(s3_key: str, candidates: list[Path], kind: str) -> Path | None:
    """Return the local dataset that *s3_key* points at, or ``None`` if none matches.

    A key is provisioned only from a local file or directory whose basename equals the
    key's basename *and* whose parent directory name equals the key's parent component.
    Exact matching keeps provisioning deterministic: the previous "longest common
    prefix" heuristic could both pick the wrong same-named dataset and fabricate data
    for an intentionally absent negative-test prefix such as
    ``non/existing/path/to/documents``.

    Local directory names must mirror the bucket key components -- for example the key
    ``datasets/rag/rh_summit_2026/documents`` maps onto the local
    ``data/rh_summit_2026/documents``.

    Parameters
    ----------
    s3_key : str
        Object key (file) or prefix (directory) being provisioned.
    candidates : list[Path]
        Local files or directories whose basename matches the key's basename.
    kind : str
        Human-readable candidate kind for log messages (``file`` or ``directory``).

    Returns
    -------
    Path | None
        The chosen local path, or ``None`` when no candidate matches exactly.
    """
    if not candidates:
        logger.debug("No local %s for key %r", kind, s3_key)
        return None

    key_path = Path(s3_key)
    parent_hint = key_path.parent.name

    if not parent_hint:
        if len(candidates) == 1:
            return candidates[0]
        logger.warning(
            "Key %r has no parent component and %d local %s are named %r — "
            "cannot choose deterministically",
            s3_key,
            len(candidates),
            _plural(kind),
            key_path.name,
        )
        return None

    matches = _match_by_parent(candidates, parent_hint)
    if not matches:
        logger.debug(
            "No local %s for key %r has parent %r (candidates: %s)",
            kind,
            s3_key,
            parent_hint,
            ", ".join(str(candidate) for candidate in candidates),
        )
        return None
    if len(matches) > 1:
        logger.warning(
            "Multiple local %s named %r under a parent named %r; picking %s",
            _plural(kind),
            key_path.name,
            parent_hint,
            matches[0],
        )
    return matches[0]


def upload_test_datasets(
    s3_client,
    bucket: str,
    s3_keys: list[str],
    local_data_dir: Path,
    *,
    uploaded_keys: list[str] | None = None,
    s3_upload_absent_keys: set[str] | None = None,
) -> list[str]:
    """Upload local files or directories to S3 for each key in s3_keys.

    Keys with a file extension are matched by filename (basename). Keys without an
    extension are treated as S3 directory prefixes: the matching local directory is found
    by its name, and all files within it are uploaded under that prefix.

    Matching is exact: a key resolves to a local file or directory only when both the
    basename and the parent directory name match the key's trailing components. This
    keeps provisioning deterministic and stops same-named datasets from being uploaded
    to a prefix they do not belong to.

    Keys that intentionally must not exist in the bucket (negative scenarios such as
    ``non/existing/path/to/documents``) must be declared through
    ``s3_upload_absent_keys`` and are skipped during upload. Any other key without a
    local match is an error: silently skipping it would hide a renamed/moved dataset
    behind a confusing downstream pipeline failure.

    Returns the list of S3 keys that were actually uploaded. When supplied,
    ``uploaded_keys`` records successful uploads even if a later upload fails,
    so the caller can clean up partial setup.

    Raises:
        FileNotFoundError: When ``local_data_dir`` does not exist.
        RuntimeError: When a key matches no local dataset and is not declared absent.
    """
    if not local_data_dir.is_dir():
        raise FileNotFoundError(
            f"Local dataset directory does not exist: {local_data_dir}"
        )

    local_files: dict[str, list[Path]] = {}
    local_dirs: dict[str, list[Path]] = {}
    for entry in local_data_dir.rglob("*"):
        if entry.is_file():
            local_files.setdefault(entry.name, []).append(entry)
        elif entry.is_dir():
            local_dirs.setdefault(entry.name, []).append(entry)

    declared_absent = set(s3_upload_absent_keys or ())
    resolved: list[tuple[str, Path, bool]] = []
    unmatched: list[str] = []

    for s3_key in sorted(set(s3_keys)):
        if s3_key in declared_absent:
            logger.debug("Key %r is declared absent — skipping upload", s3_key)
            continue
        key_path = Path(s3_key)
        leaf = key_path.name
        if key_path.suffix:
            local_path = _select_local_candidate(
                s3_key, sorted(local_files.get(leaf, [])), "file"
            )
            if local_path is None:
                unmatched.append(s3_key)
                continue
            resolved.append((s3_key, local_path, True))
        else:
            local_dir = _select_local_candidate(
                s3_key, sorted(local_dirs.get(leaf, [])), "directory"
            )
            if local_dir is None:
                unmatched.append(s3_key)
                continue
            resolved.append((s3_key, local_dir, False))

    if unmatched:
        raise RuntimeError(
            "No local dataset matches these keys under "
            f"{local_data_dir}, and they are not declared in 's3_upload_absent_keys': {unmatched}"
        )

    if uploaded_keys is None:
        uploaded_keys = []
    failed_uploads: list[str] = []

    for s3_key, local_path, is_file in resolved:
        if is_file:
            try:
                logger.info("Uploading %s → s3://%s/%s", local_path, bucket, s3_key)
                upload_file_to_s3(s3_client, bucket=bucket, key=s3_key, local_path=local_path)
                uploaded_keys.append(s3_key)
            except Exception as exc:
                logger.error(
                    "Failed to upload %s → s3://%s/%s: %s", local_path, bucket, s3_key, exc
                )
                failed_uploads.append(s3_key)
            continue
        for f in sorted(local_path.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(local_path)
            file_s3_key = f"{s3_key}/{rel}"
            try:
                logger.info("Uploading %s → s3://%s/%s", f, bucket, file_s3_key)
                upload_file_to_s3(s3_client, bucket=bucket, key=file_s3_key, local_path=f)
                uploaded_keys.append(file_s3_key)
            except Exception as exc:
                logger.error(
                    "Failed to upload %s → s3://%s/%s: %s", f, bucket, file_s3_key, exc
                )
                failed_uploads.append(file_s3_key)

    logger.info(
        "Dataset upload complete: %d file(s) uploaded to s3://%s",
        len(uploaded_keys),
        bucket,
    )
    if failed_uploads:
        raise RuntimeError(
            f"Failed to upload {len(failed_uploads)} dataset file(s) to s3://{bucket}: {failed_uploads}"
        )
    return uploaded_keys


def _pick_best_pattern_notebooks(s3_client, bucket, artifacts):
    """Return (indexing_key, inference_key) for the best pattern per the leaderboard.

    Downloads the leaderboard HTML artifact and parses the best pattern name from
    the ``<div class="best-model-footer">Best pattern: <strong>NAME</strong></div>``
    footer written by ai4rag's ``build_leaderboard_html()``. Notebooks are always
    named ``indexing.ipynb`` / ``inference.ipynb`` under ``rag_patterns/{pattern_name}/``,
    so the best-pattern name is matched against the S3 key suffix.

    Falls back to the first available indexing/inference key pair when the leaderboard
    is absent or unparseable.

    Args:
        s3_client: Boto3 S3 client.
        bucket: S3 bucket name.
        artifacts: Dict returned by ``_validate_artifacts_in_s3``.

    Returns:
        Tuple of (indexing_notebook_key, inference_notebook_key).

    Raises:
        ValueError: If no indexing or inference notebooks are present.
    """
    import re

    indexing_keys = artifacts["indexing_notebook_keys"]
    inference_keys = artifacts["inference_notebook_keys"]
    leaderboard_keys = artifacts["leaderboard_keys"]

    if not indexing_keys:
        raise ValueError("No indexing notebooks found in artifacts")
    if not inference_keys:
        raise ValueError("No inference notebooks found in artifacts")

    best_pattern_name = None
    if leaderboard_keys:
        try:
            response = s3_client.get_object(Bucket=bucket, Key=leaderboard_keys[0])
            html = response["Body"].read().decode("utf-8")
            match = re.search(r'Best pattern: <strong>([^<]+)</strong>', html)
            if match:
                best_pattern_name = match.group(1)
                logger.info("Best pattern from leaderboard: %s", best_pattern_name)
        except Exception as e:
            logger.warning("Could not parse leaderboard HTML: %s", e)

    if best_pattern_name:
        # Notebooks live at rag_patterns/{pattern_name}/indexing.ipynb (inference.ipynb)
        pattern_prefix = f"{best_pattern_name}/"
        indexing_match = next((k for k in indexing_keys if f"/{pattern_prefix}" in k), None)
        inference_match = next((k for k in inference_keys if f"/{pattern_prefix}" in k), None)
        if indexing_match and inference_match:
            return indexing_match, inference_match
        logger.warning(
            "Best pattern %r not matched in notebook keys — falling back to first available",
            best_pattern_name,
        )

    return indexing_keys[0], inference_keys[0]


def _download_and_execute_notebooks(
    s3_client,
    bucket,
    notebook_keys,
    *,
    config,
    db_secret_name: str,
    direct_model_secrets: dict[str, str] | None = None,
):
    """Execute generated notebooks sequentially in one Kubernetes Job pod.

    Args:
        s3_client: Boto3 S3 client.
        bucket: S3 bucket name.
        notebook_keys: List of S3 keys pointing to .ipynb files.
        config: Functional-test configuration used to inject S3 and MaaS secrets.
        db_secret_name: Scenario-selected database secret injected into the Job.
        direct_model_secrets: Secret names keyed by model role for direct endpoints.

    Raises:
        AssertionError: If any notebook fails execution.
    """
    del s3_client  # The Job downloads notebooks with its injected S3 secret.
    run_notebooks_as_k8s_job(
        bucket=bucket,
        notebook_keys=notebook_keys,
        config=config,
        secret_names=[
            str(config.get("s3_secret_name") or config.get("input_data_secret_name") or ""),
            "" if direct_model_secrets else str(config.get("maas_secret_name") or ""),
            db_secret_name,
        ],
        inject_mock_input=True,
        direct_model_secrets=direct_model_secrets,
    )


def _validate_direct_model_pattern(s3_client, bucket, indexing_key, inference_key, model_secrets):
    """Check the model bindings and indexing blueprint for the selected notebooks."""
    directory = indexing_key.removesuffix("/indexing.ipynb")
    assert indexing_key == f"{directory}/indexing.ipynb" and inference_key == f"{directory}/inference.ipynb", (
        f"Expected both notebooks in one pattern directory, got {indexing_key!r} and {inference_key!r}"
    )

    pattern_key = f"{directory}/pattern.json"
    pattern = read_s3_json(s3_client, bucket, pattern_key)
    assert isinstance(pattern, dict), f"Could not read pattern.json from s3://{bucket}/{pattern_key}"
    for role, secret_name in model_secrets.items():
        binding = pattern.get("settings", {}).get(role, {}).get("binding") or {}
        assert binding.get("type") == "direct" and binding.get("secret_name") == secret_name, (
            f"Expected a direct {role} binding to Secret {secret_name!r} in {pattern_key}. "
            f"Found type={binding.get('type')!r}, secret_name={binding.get('secret_name')!r}"
        )

    parameters = pattern.get("indexing", {}).get("pipeline_spec", {}).get("parameters", {})
    assert parameters.get("embedding_model_secret_name") == model_secrets["embedding"], (
        f"Expected the indexing blueprint in {pattern_key} to use Secret {model_secrets['embedding']!r}"
    )
    assert parameters.get("maas_secret_name", "") == "", (
        f"Expected maas_secret_name to be absent or empty in the direct indexing blueprint in {pattern_key}"
    )
    removed_inputs = {"embedding_model_base_url", "generation_model_base_url"} & parameters.keys()
    assert not removed_inputs, (
        f"The indexing blueprint in {pattern_key} contains obsolete inputs {sorted(removed_inputs)}"
    )


def _normalize_input_data_keys(input_data_keys: list[str] | None) -> list[str]:
    """Normalize input prefixes using ai4rag's documents-discovery semantics."""
    normalized: list[str] = []
    for key in input_data_keys or []:
        cleaned = (key or "").strip().lstrip("/")
        if cleaned not in normalized:
            normalized.append(cleaned)

    # The root prefix subsumes every other prefix, and an empty list means root.
    return [""] if not normalized or "" in normalized else normalized


def get_uploaded_document_names(
    s3_client, bucket: str, input_data_keys: list[str] | None
) -> set[str]:
    """Return filenames of documents uploaded under the pipeline's input prefixes.

    This is the authoritative "uploaded input set" the pipeline was asked to ingest — read
    from S3 rather than from the repo's local data directory, since the two can drift and
    only the bucket reflects what the pipeline actually saw.

    Args:
        s3_client: Boto3 S3 client.
        bucket: Bucket holding the input documents.
        input_data_keys: S3 prefixes of the input documents (e.g.
            ``['datasets/rag/mixed_formats/documents']``). The union of all
            entries is listed. An empty or unset list lists the whole bucket.

    Returns:
        Set of document filenames, e.g. {'doc.md', 'doc.txt'}.
    """
    from autox_tests.lib.s3_data import list_s3_objects

    names = set()
    for input_data_key in _normalize_input_data_keys(input_data_keys):
        # S3's whole-bucket prefix is "", not "/". Adding a slash here would
        # incorrectly exclude every ordinary object key when the input is empty.
        prefix = input_data_key.rstrip("/")
        if prefix:
            prefix += "/"
        names.update(
            obj["Key"].rsplit("/", 1)[-1]
            for obj in list_s3_objects(s3_client, bucket, prefix)
            if not obj["Key"].endswith("/")
        )
    return names


def get_extracted_document_names(s3_client, bucket: str, run_prefix: str) -> set[str]:
    """Return the filenames of documents the text-extraction task produced output for.

    The task writes one JSON per successfully extracted document to
    ``<run_prefix>/text-extraction/<id>/extracted_text/<document filename>.json``, so the
    presence of that file is the ground truth for "this document was loaded".

    Args:
        s3_client: Boto3 S3 client.
        bucket: Bucket holding the pipeline artifacts.
        run_prefix: Artifact prefix for the run
            (e.g. 'documents-rag-optimization-pipeline/<run_id>').

    Returns:
        Set of document filenames that have extracted text.
    """
    from autox_tests.lib.s3_data import list_s3_objects

    names = set()
    for obj in list_s3_objects(s3_client, bucket, run_prefix):
        key = obj["Key"]
        if "/text-extraction/" not in key or "/extracted_text/" not in key:
            continue
        leaf = key.rsplit("/", 1)[-1]
        if not leaf.endswith(".json"):
            continue
        names.add(leaf[: -len(".json")])
    return names


def get_discovered_document_names(s3_client, bucket: str, run_prefix: str) -> set[str] | None:
    """Return the filenames listed in the documents-discovery descriptor, or None if absent.

    Used only to attribute a missing document to the stage that dropped it: a document
    absent from the descriptor never reached text extraction at all. A missing or
    malformed descriptor degrades the error message but never hides the failure.

    Args:
        s3_client: Boto3 S3 client.
        bucket: Bucket holding the pipeline artifacts.
        run_prefix: Artifact prefix for the run.

    Returns:
        Set of discovered document filenames, or None if the descriptor is unavailable.
    """
    from autox_tests.lib.s3_data import list_s3_objects, read_s3_json

    descriptor_key = next(
        (
            obj["Key"]
            for obj in list_s3_objects(s3_client, bucket, run_prefix)
            if obj["Key"].endswith("/documents_descriptor.json")
        ),
        None,
    )
    if descriptor_key is None:
        return None

    descriptor = read_s3_json(s3_client, bucket, descriptor_key)
    if not isinstance(descriptor, dict):
        return None

    documents = descriptor.get("documents")
    if not isinstance(documents, list):
        return None

    return {
        str(entry["key"]).rsplit("/", 1)[-1]
        for entry in documents
        if isinstance(entry, dict) and entry.get("key")
    }


def _format_missing_documents(missing: set[str], discovered: set[str] | None) -> str:
    """Render missing documents grouped by the pipeline stage that dropped them."""
    if discovered is None:
        return "\n".join(
            ["  Dropped before indexing (stage could not be determined):"]
            + [f"    - {name}" for name in sorted(missing)]
        )

    lines = []
    never_discovered = sorted(missing - discovered)
    if never_discovered:
        lines.append("  Dropped at documents-discovery (never reached text extraction):")
        lines += [f"    - {name}" for name in never_discovered]

    discovered_not_extracted = sorted(missing & discovered)
    if discovered_not_extracted:
        lines.append("  Reached text extraction but produced no extracted text:")
        lines += [f"    - {name}" for name in discovered_not_extracted]

    return "\n".join(lines)


def validate_extracted_documents(
    s3_client,
    input_bucket: str,
    input_data_keys: list[str] | None,
    artifact_bucket: str,
    run_prefix: str,
    test_scenario_config,
) -> None:
    """Fail the test if any uploaded document is missing after text extraction.

    Implements RHOAIENG-91789: a document whose format the running ai4rag cannot handle is
    skipped silently and the pipeline still reports SUCCEEDED. Comparing the uploaded input
    set against the text-extraction output turns that capability gap into a test failure
    naming the offending files and extensions.

    This check is deliberately fail-closed: every path that prevents the comparison from
    being made raises rather than returning, because a validation that silently opts out
    reproduces the very false-pass this function exists to catch.

    Args:
        s3_client: Boto3 S3 client (same endpoint serves both buckets).
        input_bucket: Bucket holding the uploaded input documents.
        input_data_keys: S3 prefixes of the input documents. Their union is
            used; an empty or unset list means the whole input bucket.
        artifact_bucket: Bucket holding the pipeline artifacts.
        run_prefix: Artifact prefix for the run.
        test_scenario_config: Test scenario configuration (used for the test id).

    Raises:
        AssertionError: If any uploaded document has no extracted text, or if the
            artifacts needed to make that determination are missing.
    """
    tid = test_scenario_config.id

    resolved_input_data_keys = _normalize_input_data_keys(input_data_keys)
    uploaded = get_uploaded_document_names(s3_client, input_bucket, resolved_input_data_keys)
    input_location = (
        f"s3://{input_bucket}"
        if resolved_input_data_keys == [""]
        else ", ".join(
            f"s3://{input_bucket}/{key.rstrip('/')}" for key in resolved_input_data_keys
        )
    )
    if not uploaded:
        raise AssertionError(
            f"[{tid}] No input documents found under {input_location} — cannot verify text extraction. "
            "Check input_data_keys and that the dataset is uploaded."
        )

    extracted = get_extracted_document_names(s3_client, artifact_bucket, run_prefix)
    if not extracted:
        raise AssertionError(
            f"[{tid}] No extracted_text artifacts found under "
            f"s3://{artifact_bucket}/{run_prefix} — text extraction produced nothing for any of "
            f"the {len(uploaded)} uploaded document(s)."
        )

    missing = uploaded - extracted
    if not missing:
        logger.info(
            "[%s] Text extraction validated: all %d uploaded document(s) were loaded (%s)",
            tid,
            len(uploaded),
            ", ".join(sorted({Path(n).suffix.lower() or "<none>" for n in uploaded})),
        )
        return

    discovered = get_discovered_document_names(s3_client, artifact_bucket, run_prefix)
    unsupported = sorted({Path(n).suffix.lower() or "<none>" for n in missing})

    raise AssertionError(
        f"[{tid}] {len(missing)} of {len(uploaded)} uploaded document(s) were not loaded "
        f"after text extraction — the running ai4rag build appears not to support "
        f"{', '.join(unsupported)}.\n"
        f"{_format_missing_documents(missing, discovered)}\n"
        f"  Uploaded input:  {input_location}\n"
        f"  Extracted text:  s3://{artifact_bucket}/{run_prefix}/text-extraction/*/extracted_text/"
    )
