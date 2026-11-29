# AutoRAG Functional Tests

Parametrized functional tests for the Documents RAG Optimization pipeline on Red Hat OpenShift AI (RHOAI). Each test scenario is declared in `configs/test_configs.json`, submitted to KFP, and validated against expected outcomes.

## Directory layout

```
autorag/
  conftest.py                 Fixtures: env config, KFP client, S3 client, pipeline YAML resolution
  test_pipeline_functional.py Pytest test class (parametrized over configs)
  utils.py                    Run submission, state checks, failure diagnostics, artifact + notebook validation
  configs/
    configs.py                AutoRAGTestConfig dataclass, config loading and tag filtering
    test_configs.json          Scenario definitions (positive / negative)
  data/                       Static benchmark datasets used by pipeline runs
```

## Prerequisites

- A RHOAI cluster with Data Science Pipelines enabled.
- An **S3 Data Connection** created in the dashboard for your namespace (see [Running tests (cluster setup)](../README.md#running-tests-cluster-setup) in the parent README). **DSPA is created automatically** when `RHOAI_KFP_URL` is unset.
- Environment variables for cluster API, bearer token, and pipeline parameters. See `autox_tests/.env.rag.example` for the full template.
- Do not leave duplicate empty `AWS_*` entries at the bottom of `.env.rag` — they overwrite the S3 Storage block when the file is sourced.

## Running tests

All tests are run via the repository-level `run_tests.sh` wrapper:

```bash
# 1. Copy and fill the env template (RHOAI_URL + AWS_* in S3 Storage; match your UI connection name)
cp autox_tests/.env.rag.example autox_tests/.env.rag

# 2. Run all AutoRAG functional tests
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag

# 3. Run only positive scenarios
./run_tests.sh --env-file autox_tests/.env.rag "autorag and positive"

# 4. Run only scenarios tagged "smoke"
./run_tests.sh --env-file autox_tests/.env.rag -t smoke "autorag and positive"

# 5. Dry-run to inspect the generated command
./run_tests.sh --env-file autox_tests/.env.rag --dry-run "autorag"
```

Tests are automatically skipped when required environment variables are missing.

Datasets required by the selected optimization and indexing scenarios are always uploaded from `data/` before the tests and deleted at session teardown, including after setup or test failures. Document inputs use `INPUT_DATA_BUCKET_NAME`; optimization benchmarks use `TEST_DATA_BUCKET_NAME`. Shared keys are uploaded once per bucket. A key resolves to a local file or directory only when both its basename and parent component match exactly (for example `datasets/rag/rh_summit_2026/documents` maps onto `data/rh_summit_2026/documents`). Keys that a negative scenario expects to be absent (for example `non/existing/path/to/documents`) are declared in the scenario's `s3_upload_absent_keys` upload-only allowlist and are never created in the bucket. Any other key without a local match fails setup instead of being silently skipped. `AUTORAG_FUNCTIONAL_TEST_KEEP_ARTIFACTS` only preserves generated pipeline artifacts.

## Test scenarios

Scenarios live in `configs/test_configs.json`. Each entry specifies:

| Field | Description |
|---|---|
| `id` | Short identifier shown in pytest output (e.g. `TC-P-1`) |
| `description` | Human-readable summary |
| `tags` | List of tags for runtime filtering via `-t` / `AUTORAG_FUNCTIONAL_TESTS_TAGS` |
| `expected_result` | `"pass"` or `"fail"` |
| `embedding_models` / `generation_models` | MaaS model IDs (JSON list, or `"env"` to read from `BENCHMARK_EMBEDDING_MODELS` / `BENCHMARK_GENERATION_MODELS`); required by the pipeline |
| `optimization_metric`, `optimization_max_rag_patterns`, `test_data_key` | Per-scenario parameter overrides |
| `input_data_keys` | JSON list of document-folder paths within the input bucket; the pipeline discovers their union. An empty list scans the whole bucket. |
| `db_secret_name` / `db_secret_name_env` | Optional dedicated Kubernetes database-secret name, or the environment variable that supplies it. Defaults to `VECTOR_DB_SECRET_NAME`. |

> The vector-store backend (Milvus / PGVector / Neo4j) is auto-detected by the pipeline from
> the selected database secret's key prefixes. Most scenarios use `VECTOR_DB_SECRET_NAME`;
> `TC-P-9` uses the dedicated secret supplied by `NEO4J_DB_SECRET_NAME`.

### Tag filtering

Pass tags via `--tags` / `-t` on the CLI or set `AUTORAG_FUNCTIONAL_TESTS_TAGS` in the environment. Only scenarios matching **all** specified tags are selected.

### OCR scenario (`ocr` tag)

`TC-P-8` covers OCR text extraction ([pipelines-components#243](https://github.com/opendatahub-io/pipelines-components/pull/243)) using image-only SlideVQA input. Without OCR the pipeline extracts no text; the scenario verifies that OCR produces extracted text for every uploaded document (RHOAIENG-91789).

```bash
./run_tests.sh --env-file autox_tests/.env.rag -t ocr "autorag and positive"
```

## Pass / fail criteria

**Expected-pass scenarios:**
1. Pipeline run finishes with state `SUCCEEDED`
2. At least 1 pattern artifact exists in S3
3. Indexing notebook, inference notebook, and `evaluation_results.json` exist in S3
4. When `run_notebook: true`, the best indexing and inference notebooks execute successfully in a Kubernetes Job; `RHOAI_NOTEBOOK_RUNNER_IMAGE` is required

**Expected-fail scenarios:**
1. Pipeline run finishes with state `FAILED` (not `SUCCEEDED`, not timeout)
2. Failure details are logged for observability

Negative scenarios use a capped timeout (600 s) since failures should surface quickly.

## Failure diagnostics

When a pipeline run fails, `utils._collect_failure_details()`:
1. Fetches run-level and task-level metadata from the KFP v2 API
2. Lists pods matching `pipeline/runid=<run_id>` via the Kubernetes API
3. Fetches the last 100 log lines from each container of each failed pod
4. Returns a formatted report appended to the test failure message

Kubernetes API URL is derived from the KFP route URL (OCP and ROSA patterns). Override with `K8S_API_URL` or `K8S_API_PORT` env vars.

## FanOutQA benchmark run

`test_fanoutqa_benchmark.py` runs one full AutoRAG optimization through the benchmark
orchestrator from `autox_benchmarks/` against the dataset kept in external S3
(`s3://ai-eng-rag/datasets/rag/fanoutqa/txt/10_gold/`). With four patterns and the
`balanced` preset it takes roughly an hour, so it is marked as `integration`.

```bash
# full benchmark run (session setup validates KFP/S3/manifest first)
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag "integration"

# skip it when you only want the parametrized pipeline scenarios
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag "not integration"
```

Benchmark and manifest settings live inline in the test module and are written to a
temporary directory at session start. Credentials come from the same test environment as
the rest of the suite (`RHOAI_*`, `INPUT_DATA_*`, `TEST_DATA_*`, `MAAS_SECRET_NAME`,
`VECTOR_DB_SECRET_NAME`, `AWS_*`).

Additional requirements specific to the benchmark run:

- model lists: the test maps the suite's `AUTORAG_EMBEDDING_MODELS` /
  `AUTORAG_GENERATION_MODELS` (or `FUNC_TEST_*`) to the `BENCHMARK_*` names read by
  the benchmark loader, so no extra variables are needed
- `RHOAI_PIPELINE_RUN_TIMEOUT` (otherwise the config default of `7200` s applies)

Tests skip when the AutoRAG connection variables are missing, and fail fast when the
environment is configured but the S3 objects or pipeline secrets are not usable.
