# AutoRAG Functional Tests

Parametrized functional tests for the Documents RAG Optimization pipeline on Red Hat OpenShift AI (RHOAI). Each test scenario is declared in `configs/optimisation_test_configs.json`, submitted to KFP, and validated against expected outcomes.

## Directory layout

```
autorag/
  conftest.py                 Fixtures: env config, KFP client, S3 client, pipeline YAML resolution
  test_pipeline_functional.py Pytest test class (parametrized over configs)
  utils.py                    Run submission, state checks, failure diagnostics, artifact + notebook validation
  configs/
    configs.py                AutoRAGTestConfig dataclass, config loading and tag filtering
    optimisation_test_configs.json  Optimization scenarios (positive / negative)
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

The optimization matrix uses these fields.

| Field | Description |
|---|---|
| `id` | Short identifier shown in pytest output (e.g. `TC-P-1`) |
| `description` | Human-readable summary |
| `tags` | List of tags for runtime filtering via `-t` / `AUTORAG_FUNCTIONAL_TESTS_TAGS` |
| `expected_result` | `"pass"` or `"fail"` |
| `use_direct_models` | Select the embedding and generation Secrets for direct OpenAI-compatible endpoints. Defaults to MaaS mode. |
| `embedding_models` / `generation_models` | Candidate model IDs for MaaS (JSON lists or `"env"` to read `AUTORAG_EMBEDDING_MODELS` / `AUTORAG_GENERATION_MODELS`). Omit both for a valid direct-model payload. |
| `optimization_metric`, `optimization_max_rag_patterns`, `test_data_key` | Per-scenario parameter overrides |
| `input_data_keys` | JSON list of document-folder paths within the input bucket; the pipeline discovers their union. An empty list scans the whole bucket. |
| `db_secret_name` / `db_secret_name_env` | Optional dedicated Kubernetes database-secret name, or the environment variable that supplies it. Defaults to `VECTOR_DB_SECRET_NAME`. |
| `expected_failing_task` / `expected_error` | Optional KFP task name and error message to verify on an expected failure. |

> The vector-store backend (Milvus / PGVector / Neo4j) is auto-detected by the pipeline from
> the selected database secret's key prefixes. Most scenarios use `VECTOR_DB_SECRET_NAME`;
> `TC-P-9` uses the dedicated secret supplied by `NEO4J_DB_SECRET_NAME`.

### Tag filtering

Pass tags via `--tags` / `-t` on the CLI or set `AUTORAG_FUNCTIONAL_TESTS_TAGS` in the environment. Only scenarios matching **all** specified tags are selected.

### Direct OpenAI-compatible models (`direct-openai` tag)

Create two Secrets in `RHOAI_PROJECT_NAME`, one for embedding and one for generation. Store the full API base URL, including any gateway path, in `OPENAI_BASE_URL` and the served model ID in `OPENAI_MODEL`. Add `OPENAI_API_KEY` if the endpoint requires authentication. Set `EMBEDDING_MODEL_SECRET_NAME` and `GENERATION_MODEL_SECRET_NAME` to the two Secret names in `.env.rag`. MaaS scenarios use `MAAS_SECRET_NAME`.

Set `VECTOR_DB_SECRET_NAME` to a configured Milvus or PGVector Secret. For `TC-P-10`, set `RHOAI_NOTEBOOK_RUNNER_IMAGE` to a notebook runner image and point `INPUT_DATA_BUCKET_NAME`, `TEST_DATA_BUCKET_NAME`, and `RHOAI_TEST_ARTIFACTS_BUCKET` at the same accessible bucket. The runner sets `AWS_S3_BUCKET` to the artifact bucket, and the generated indexing notebook uses that bucket for both the Summit documents and the benchmark. The harness can create the shared S3 connection Secret and leaves it in the namespace. If you already provisioned it, set `RHOAI_SKIP_S3_SECRET_SETUP=true` to bypass that step.

Use a build that includes the direct-model support and Secret-based indexing endpoints from pipelines-components PR #386. The compiled optimization spec has `embedding_model_secret_name` and `generation_model_secret_name` inputs and a `validate-optimization-models` task. [PR #386](https://github.com/opendatahub-io/pipelines-components/pull/386)

- **Managed pipeline.** Set `RHOAI_USE_MANAGED_PIPELINES=true` and `RHOAI_MANAGED_PIPELINE_AUTORAG` to the KFP display name of a registration whose latest version includes the change. The default display name is `documents-rag-optimization-pipeline`. For an automatically created DSPA, `RHOAI_DSPA_MANAGED_PIPELINES_IMAGE` can select the build that registers it.
- **Compiled package.** Set `RHOAI_USE_MANAGED_PIPELINES=false` and `AUTORAG_PIPELINE_PATH` to the compiled optimization YAML file or its URL. Use a package whose component image references point to builds that include the change.

```bash
# Both optimization scenarios
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag -t direct-openai "autorag and not indexing" -- -rs

# TC-P-10 only
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag -t direct-openai "autorag and positive and not indexing" -- -rs

# TC-F-5 only
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag -t direct-openai "autorag and negative and not indexing" -- -rs
```

| Scenario | Expected outcome |
|---|---|
| `TC-P-10` | KFP reports `SUCCEEDED` with a limit of four patterns and `unitxt:answer_correctness`. The selected `pattern.json` records both direct Secret bindings and uses the embedding Secret name in its indexing blueprint, with `maas_secret_name` absent or empty. One Kubernetes Job executes the matching indexing and inference notebooks in order, including the inference query. |
| `TC-F-5` | KFP accepts the submission with `embedding_models: ["unexpected-candidate"]` and the run reaches `FAILED`. The `validate-optimization-models` task fails and its task error or pod logs contain `embedding_models must be empty for direct models.` |

#### Standalone indexing (`IDX-P-4`)

Reuse `EMBEDDING_MODEL_SECRET_NAME` and the Milvus or PGVector Secret in `VECTOR_DB_SECRET_NAME`. Set `AUTORAG_INDEXING_DIRECT_EMBEDDING_MODEL_ID` to the embedding Secret's `OPENAI_MODEL` value. Use `AUTORAG_INDEXING_EMBEDDING_MODEL_ID` for MaaS indexing scenarios. Indexing reads the endpoint URL from the Secret and detects the model's vector width and context length.

Configure `INPUT_DATA_BUCKET_NAME` for the Summit documents and `RHOAI_TEST_ARTIFACTS_BUCKET` for the indexing report. Use a Documents Indexing pipeline build from PR #386 that supports automatic embedding capability detection. In managed mode, select it with `RHOAI_MANAGED_PIPELINE_AUTORAG_INDEXING`, which defaults to `documents-indexing-pipeline`. In package mode, set `RHOAI_USE_MANAGED_PIPELINES=false` and set `AUTORAG_INDEXING_PIPELINE_PATH` to its compiled YAML.

```bash
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag -t direct-openai "autorag and indexing and positive" -- -rs
```

The run must reach `SUCCEEDED` and publish an `indexing_report.json` with a vector collection, indexed documents and chunks, zero failures, and the submitted direct embedding binding and model settings.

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
