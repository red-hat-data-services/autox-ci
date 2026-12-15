# autox_tests — functional test suites

End-to-end tests that submit real pipeline runs to **OpenShift AI** (Data Science Pipelines / KFP v2) and validate results against a running cluster.

Two independent suites live here, each with its own env file, config JSON, and pytest entry point:

| Suite | Path | Env file |
|---|---|---|
| **AutoML** | `automl/` | `.env.ml` |
| **AutoRAG** | `autorag/` | `.env.rag` |

---

## Running tests (cluster setup)

### Lint

The repository's pre-commit configuration runs Ruff only on Python files in this package:

```bash
pre-commit install
pre-commit run ruff --all-files
```

### Before the first run

1. **S3 Data Connection (manual, once per namespace)** — In the RHOAI dashboard, create an S3 connection in your project (e.g. name `minio`). Set the same name in `autox_tests/.env.ml` as `RHOAI_TRAIN_S3_SECRET_NAME` (AutoML) or in `autox_tests/.env.rag` as `RHOAI_TEST_S3_SECRET_NAME` / `TEST_DATA_SECRET_NAME` (AutoRAG). Tests only ensure labels on that secret; they do not replace credentials from the UI by default.
2. **DSPA (automatic)** — You do **not** need `oc apply` for a pipeline server. Leave `RHOAI_KFP_URL` empty: pytest creates a `DataSciencePipelinesApplication` (`RHOAI_DSPA_NAME`, default `dspa`) with `managedPipelines`, waits for it to become Ready, and uses the `ds-pipeline` route. If a DSPA with that name already exists, tests reuse it (HTTP 409).

To use an existing pipeline server instead: set `RHOAI_KFP_URL` and `RHOAI_CREATE_DSPA=false`.

### Resolve the notebook runner image

The helper below reads the workbench image shipped by the installed RHOAI CSV and prints it for use as `RHOAI_NOTEBOOK_RUNNER_IMAGE`:

```bash
export RHOAI_NOTEBOOK_RUNNER_IMAGE="$(autox_tests/scripts/get_workbench_jupyter_image.sh)"
```

It requires `oc`, `jq`, and an authenticated `oc` session with cluster-admin privileges (or an equivalently scoped role that can read CSVs in `redhat-ods-operator`).

### Commands

```bash
# AutoML
cp autox_tests/.env.ml.example autox_tests/.env.ml   # edit cluster + S3 + buckets
./run_tests.sh --suite automl --env-file autox_tests/.env.ml -t smoke

# AutoRAG
cp autox_tests/.env.rag.example autox_tests/.env.rag
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag -t smoke
```

Suite runs select `-m "not config"`, so configuration and reporting unit tests
are excluded. Run them explicitly, for example
`./run_tests.sh --suite autorag --env-file autox_tests/.env.rag -- -m config`.

Container (same flow):

```bash
podman run --rm -it -v "$(pwd):/workspace:z" -w /workspace \
  --env-file autox_tests/.env.ml python:3.12 \
  bash -c 'pip install uv && ./run_tests.sh --suite automl --env-file autox_tests/.env.ml -t smoke'
```

### Pipeline source selection

Managed pipelines are the default. To upload a compiled YAML package instead, set `RHOAI_USE_MANAGED_PIPELINES=false` and provide the suite's pipeline-path variable. Files passed with `--env-file` override shell exports; when multiple files set a variable, the last file wins. Pytest then loads the suite's default `.env` file without overriding existing variables. An unset or empty `RHOAI_USE_MANAGED_PIPELINES` defaults to `true`.

For AutoML, package mode requires `AUTOML_TABULAR_PIPELINE_PATH` and/or `AUTOML_TIMESERIES_PIPELINE_PATH`. For AutoRAG, it requires `AUTORAG_PIPELINE_PATH` for optimization and `AUTORAG_INDEXING_PIPELINE_PATH` for indexing. All pipelines use `RHOAI_USE_MANAGED_PIPELINES` to select the mode, and only paths needed by the selected tests are required.

---

## Custom test configurations

When `autox-ci` is used as a submodule, downstream repos can supply their own test config JSON files to define different datasets, models, or scenario definitions. Override the built-in configs via environment variables or CLI flags:

| Env variable | CLI flag | Overrides |
|---|---|---|
| `AUTORAG_TEST_CONFIGS_PATH` | `--rag-configs` | `autorag/configs/optimisation_test_configs.json` |
| `AUTOML_TABULAR_TEST_CONFIGS_PATH` | `--tabular-configs` | `automl/configs/tabular_test_configs.json` |
| `AUTOML_TIMESERIES_TEST_CONFIGS_PATH` | `--timeseries-configs` | `automl/configs/timeseries_test_configs.json` |

Custom JSON files must follow the same schema as the built-in configs they replace. The dataclass fields in `configs/configs.py` define the expected keys.

---

## AutoML functional tests

End-to-end tests for the AutoGluon tabular and time series training pipelines. They validate pipeline runs and S3 artifacts; individual positive scenarios can optionally run a generated notebook or deploy a trained model through KServe.

### Directory layout

```
autox_tests/
├── .env.ml.example                     # env template — copy to .env.ml and fill in
└── automl/
    ├── conftest.py                     # pytest fixtures (KFP client, S3 client, kubeconfig, cleanup)
    ├── test_tabular_functional.py      # tabular positive + negative tests
    ├── test_timeseries_functional.py   # time series positive + negative tests
    ├── utils.py                        # shared helpers (KServe, S3, KFP, scoring)
    └── configs/
        ├── configs.py                  # dataclasses + config loaders
        ├── tabular_test_configs.json   # tabular test scenarios
        └── timeseries_test_configs.json
```

### Prerequisites

Python 3.11+ and `uv` (recommended) or `pip`. Install test dependencies (includes AutoGluon from the RHAI index):

```bash
uv sync
# or
pip install -e .
```

You also need a running OpenShift AI cluster with Data Science Pipelines and an S3-compatible object store reachable from the cluster.

### Environment setup

```bash
cp autox_tests/.env.ml.example autox_tests/.env.ml
# edit .env.ml with your cluster details
```

`autox_tests/.env.ml` is loaded automatically at pytest startup. Shell and CI variables take precedence.

#### Required

| Variable | Purpose |
|---|---|
| `RHOAI_KFP_URL` | Data Science Pipelines HTTP API URL |
| `RHOAI_TOKEN` | Bearer token for KFP and Kubernetes API |
| `RHOAI_PROJECT_NAME` | OpenShift namespace for pipeline runs |
| `RHOAI_TRAIN_DATA_BUCKET` | S3 bucket containing training datasets (passed to the pipeline as `train_data_bucket_name`) |
| `RHOAI_TRAIN_S3_SECRET_NAME` | Kubernetes secret name with S3 credentials (passed to the pipeline as `train_data_secret_name`; default: `s3-connection`) |

#### Corporate proxy

The kubernetes Python client and the KFP SDK do not read `HTTPS_PROXY`/`NO_PROXY` from the environment on their own, so they connect directly and time out on agents that require an egress proxy. At session start the harness normalizes the proxy variables process-wide and then copies them into the kubernetes and KFP client configurations.

- Prefer an explicit scheme: `HTTPS_PROXY=http://squid.corp.redhat.com:3128`. A scheme-less value such as `HTTPS_PROXY=squid.corp.redhat.com:3128` is accepted and rewritten to `http://...` before any client uses it.
- `NO_PROXY`/`no_proxy` entries such as `*.rhai-wx.com` are normalized to `.rhai-wx.com`, the suffix form understood by `requests`, boto3, and the kubernetes client.
- `localhost`, `127.0.0.1`, `::1`, `.svc`, and `.cluster.local` are always bypassed so in-cluster runs keep working.
- When `HTTPS_PROXY` is set and `NO_PROXY` is unset, the bypass defaults above are added automatically.
- Kubernetes API calls use a bounded `(connect, read)` timeout of 10 s / 60 s instead of the OS TCP timeout, so a blocked route fails in seconds rather than stalling session setup for ~25 minutes. Tune with `RHOAI_K8S_CONNECT_TIMEOUT` and `RHOAI_K8S_READ_TIMEOUT` (seconds).

#### S3 artifact validation

| Variable | Purpose |
|---|---|
| `AWS_S3_ENDPOINT` | S3 endpoint URL (e.g. MinIO) |
| `AWS_ACCESS_KEY_ID` | S3 access key |
| `AWS_SECRET_ACCESS_KEY` | S3 secret key |
| `AWS_DEFAULT_REGION` | S3 region (default: `us-east-1`) |
| `RHOAI_TEST_ARTIFACTS_BUCKET` | Bucket where pipeline outputs are written |

#### Pipeline package mode

| Variable | Purpose |
| -------- | ------- |
| `AUTOML_TABULAR_PIPELINE_PATH` | Local path or `https://` URL to the compiled tabular pipeline YAML |
| `AUTOML_TIMESERIES_PIPELINE_PATH` | Local path or `https://` URL to the compiled time series pipeline YAML |

#### Test filtering, timeouts, caching

| Variable | Default | Purpose |
|---|---|---|
| `AUTOML_FUNCTIONAL_TESTS_TAGS` | — | Comma-separated tags — only scenarios that have **all** requested tags run. Unset = run all. |
| `AUTOML_TABULAR_TEST_CONFIGS_PATH` | — | Path to custom tabular test configs JSON. Overrides built-in `tabular_test_configs.json`. |
| `AUTOML_TIMESERIES_TEST_CONFIGS_PATH` | — | Path to custom timeseries test configs JSON. Overrides built-in `timeseries_test_configs.json`. |
| `RHOAI_PIPELINE_RUN_TIMEOUT` | `3600` | Max seconds to wait for a pipeline run |
| `KFP_DISABLE_EXECUTION_CACHING_BY_DEFAULT` | `true` | Disable KFP step caching |
| `AUTOML_FUNCTIONAL_TEST_KEEP_ARTIFACTS` | `false` | Skip S3 artifact cleanup after the session |
| `KFP_API_RETRY_ATTEMPTS` | `5` | Total attempts for transient read-only KFP API requests |

#### Per-scenario optional checks

Positive entries in both AutoML JSON files support these fields; both default to `false`:

```json
"run_notebook": false,
"deploy": false
```

Set `run_notebook` to `true` to execute the selected model notebook in a Kubernetes Job. Set `deploy` to `true` to perform the KServe inference check described below. Negative scenarios do not use either field.

#### Notebook execution (Kubernetes Job)

`run_notebook: true` needs a runner image. The Job overrides the image's normal command, downloads the generated notebook from S3, and executes it with Papermill. The image must contain Python, `boto3`, `papermill`, the notebook's runtime dependencies, and the configured Jupyter kernel.

| Variable | Default | Purpose |
|---|---|---|
| `RHOAI_NOTEBOOK_RUNNER_IMAGE` | — | Image used for notebook Jobs. Required when `run_notebook: true`. |
| `RHOAI_NOTEBOOK_JOB_TIMEOUT` | `900` | Maximum seconds to wait for a notebook Job. |
| `RHOAI_NOTEBOOK_CPU` | `2` | CPU request and limit for the notebook Job container. |
| `RHOAI_NOTEBOOK_MEMORY` | `4Gi` | Memory request and limit for the notebook Job container. |
| `RHOAI_NOTEBOOK_KERNEL_NAME` | `python3` | Registered kernel used when a notebook has no kernelspec. |
| `RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP` | — | Optional ConfigMap with a CA bundle (default key `ca-bundle.crt`) trusted by the notebook Job; mounted at the RHOAI workbench trust-store path. Needed when notebook-reached endpoints use a private CA instead of disabling `S3_SSL_VERIFY`. |
| `RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP_KEY` | `ca-bundle.crt` | ConfigMap key holding the PEM bundle when it is not `ca-bundle.crt`. |
| `S3_SSL_VERIFY` | `true` | Verify S3 TLS in the test process and notebook Job. Set to `false` only for a trusted development endpoint with a self-signed certificate. |

The test service account needs namespace-scoped permissions to create, read, list, and delete `batch/jobs`; read/list Pods; read `pods/log`; and read the referenced Secrets. Cluster-admin access is not required; the standard namespace `edit` role is normally sufficient.

#### Model serving (optional)

Set a positive scenario's `deploy` field to `true` to deploy its top trained model via KServe and run inference. Deployment also requires `RHOAI_URL`.

| Variable | Default | Purpose |
|---|---|---|
| `RHOAI_URL` | — | OpenShift API URL (required for KServe deployment) |
| `RHOAI_SERVING_IMAGE` | — | Container image for the AutoGluon ServingRuntime |
| `RHOAI_SERVING_RUNTIME_NAME` | — | Existing ServingRuntime to reuse (skips creation) |
| `RHOAI_CREATE_SERVING_RUNTIME` | `false` | Create the ServingRuntime if missing (requires `RHOAI_SERVING_IMAGE`) |
| `RHOAI_INFERENCE_TIMEOUT` | `300` | Seconds to wait for InferenceService to become Ready |
| `RHOAI_KSERVE_STORAGE_KEY` | — | Existing Data Connection secret for KServe storage; a temporary one is created when unset |
| `RHOAI_HARDWARE_PROFILE_NAME` | `default-profile` | HardwareProfile CR name for the predictor pod |
| `RHOAI_HARDWARE_PROFILE_NAMESPACE` | `redhat-ods-applications` | Namespace of the HardwareProfile CR |
| `RHOAI_HARDWARE_PROFILE_RESOURCE_VERSION` | — | Override `resourceVersion` fetch (useful in air-gapped envs) |
| `RHOAI_PREDICTOR_CPU` | `2` | CPU request/limit for the predictor container |
| `RHOAI_PREDICTOR_MEMORY` | `4Gi` | Memory request/limit for the predictor container |
| `RHOAI_KSERVE_CA_BUNDLE_CONFIGMAP` | — | ConfigMap name for custom CA bundle (MinIO with self-signed TLS) |

Time series deployments automatically set `AUTOGLUON_TS_ID_COLUMN` / `AUTOGLUON_TS_TIMESTAMP_COLUMN` on the predictor container when the test config's column names differ from AutoGluon defaults (`item_id` / `timestamp`).

### Running the tests

```bash
# All AutoML functional tests
pytest autox_tests/automl/ -v

# Tabular only
pytest autox_tests/automl/test_tabular_functional.py -v

# Time series only
pytest autox_tests/automl/test_timeseries_functional.py -v

# Smoke scenarios only
AUTOML_FUNCTIONAL_TESTS_TAGS=smoke pytest autox_tests/automl/ -v

# Negative scenarios only
pytest autox_tests/automl/ -m negative -v

# Single scenario
pytest autox_tests/automl/ -k "TC-A-1_regression" -v

# User-provided test dataset scenarios (requires IR with test_data_bucket_name + test_data_file_key)
AUTOML_FUNCTIONAL_TESTS_TAGS=user_test_data pytest autox_tests/automl/ -v

# Parquet input scenarios
./run_tests.sh --suite automl --env-file autox_tests/.env.ml -t parquet
```

### Test scenarios

#### Tabular (`tabular_test_configs.json`)

| ID | Task | Dataset | Label column | top_n | Tags |
|---|---|---|---|---|---|
| TC-A-1_regression | regression | housing pricing | `price` | 1 | smoke |
| TC-A-2_binary_classification | binary | Titanic | `Survived` | 3 | smoke |
| TC-A-3_multiclass | multiclass | car rental | `Action` | 2 | — |
| TC-A-4_energy_regression | regression | UCI Energy Efficiency (Parquet, Zstd) | `Heating.Load` | 5 | parquet |
| TC-A-5_credit_default_binary | binary | UCI Credit Default (Parquet, Gzip) | `default.payment.next.month` | 3 | parquet |
| TC-A-6_wine_multiclass | multiclass | UCI Wine Quality (Parquet, Snappy) | `quality` | 1 | parquet |
| TC-A-7_user_provided_test_data | binary | German credit (biased) train + test | `Risk` | 1 | user_test_data |
| TC-A-8_user_test_data_parquet_train_csv_test | binary | German credit, uncompressed Parquet train and CSV test | `Risk` | 1 | parquet, user_test_data |
| TC-NA-1_invalid_task_type | — | — | — | — | negative, validation |
| TC-NA-2_invalid_top_n_zero | — | — | — | — | negative, validation |
| TC-NA-3_label_column_absent | — | — | — | — | negative, data |
| TC-NA-4_missing_s3_object | — | — | — | — | negative, storage |
| TC-NA-5_task_data_mismatch | — | — | — | — | negative, data |
| TC-NA-6_bad_credentials | — | — | — | — | negative, credentials |
| TC-NA-7_user_test_missing_object | — | — | — | — | negative, storage, user_test_data |
| TC-NA-8_user_test_schema_mismatch | — | — | — | — | negative, data, user_test_data |

#### Time series (`timeseries_test_configs.json`)

| ID | Frequency | Dataset | Tags |
|---|---|---|---|
| TC-B-1_timeseries_fruits_with_covariate | daily | fruits daily price (with covariate) | smoke, renamed_schema, covariate |
| TC-B-2_timeseries_m4_hourly | hourly | M4 hourly subset (Parquet, Zstd) | hourly, standard_schema, parquet |
| TC-B-3_user_provided_test_data | daily | Poland COVID-19 cases train + test | user_test_data |
| TC-B-5_user_test_data_csv_train_parquet_test | daily | Poland COVID-19 cases, CSV train and Parquet test (Snappy) | parquet, user_test_data |
| TC-NB-1_invalid_target | — | — | negative, data |
| TC-NB-2_invalid_prediction_length | — | — | negative, validation |
| TC-NB-3_missing_s3_object | — | — | negative, storage |
| TC-NB-4_bad_credentials | — | — | negative, credentials |
| TC-NB-5_invalid_top_n_zero | — | — | negative, validation |
| TC-NB-6_user_test_missing_object | — | — | negative, storage, user_test_data |
| TC-NB-7_user_test_series_too_short | — | — | negative, data, user_test_data |

### Test data sources

Training datasets used by the positive scenarios are uploaded from `automl/data/` to the S3 bucket defined by `RHOAI_TRAIN_DATA_BUCKET` before the session and deleted afterward. The files for the original scenarios ship in `automl/data/` for local reference; the three datasets added for RHAIENG-4179 pairwise coverage are described below.

#### User-provided test datasets

| Scenario | S3 key | Origin | Preparation |
|---|---|---|---|
| TC-A-7 | `functional-test/tabular/classification_binary/german_credit_data_biased_train.csv` / `german_credit_data_biased_test.csv` | German credit risk with a Sex-biased train/test split (1000 / 400 rows, label `Risk`) | Pre-split user test path. Both files are de-duplicated, so the test artifact has exactly 400 rows; a default 80/20 holdout of train would be 200. Down-sampled from 3500/1500 by stratifying on `Risk` x `Sex`, which keeps the label balance and the intended Sex bias while keeping the scenario short enough for CI. |
| TC-NA-8 | `functional-test/tabular/classification_binary/german_credit_data_biased_test_missing_features.csv` | Same credit-risk label column without training features | Fail-fast schema mismatch in the data loader. |
| TC-B-3 | `functional-test/timeseries/poland_daily_cases_03_03_2021.csv` / `poland_daily_cases_03_04-28_2021.csv` | Poland daily COVID-19 cases: train through 2021-03-03 (407 rows), test 2021-03-04–03-28 (25 rows) | Single-series (`id_column` empty; loader injects `__synthetic_item_id`). 25 test rows is longer than `prediction_length=7` and much smaller than a default ~80-row holdout. Artifact fingerprint is `2021-03-28` after timestamp cleansing. The scoring payload sends `__synthetic_item_id="item_0"` explicitly — the current autogluonserver KServe build rejects instances without the id column even when it was loader-injected; drop that field once a build that infers it ships. |
| TC-NB-7 | Same Poland COVID train/test split | Test series is 25 rows | Fail-fast with `prediction_length=25` (each series must be longer than `prediction_length`). |

These `user_test_data` scenarios require compiled AutoML pipeline IR that declares `test_data_bucket_name` and `test_data_file_key` ([pipelines-components#227](https://github.com/opendatahub-io/pipelines-components/pull/227)+). S3 credentials for the external test object come from `train_data_secret_name` (mounted as both `AWS_*` and `TEST_DATA_AWS_*`); there is no separate `test_data_secret_name` pipeline input. Existing scenarios omit the test-data arguments so they still run against older IR.

#### Tabular datasets

| Scenario | S3 key | Origin | Preparation |
|---|---|---|---|
| TC-A-4 | `functional-test/tabular/regression/energy_efficiency_regression_zstd.parquet` | [UCI Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency) — Tsanas & Xifara (2012) | Exported from the original `.xlsx`; columns renamed with dot notation: `X1`→`Relative.Compactness`, `Y1`→`Heating.Load`, etc. Target is `Heating.Load`; `Cooling.Load` is retained as a feature. Source file: `automl/data/regression/energy_efficiency_regression.xlsx`. |
| TC-A-5 | `functional-test/tabular/classification_binary/credit_default_binary_light_gzip.parquet` | [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — Yeh & Lien (2009) | Read with `header=1` to skip the secondary `X1…X24` header row present in the original XLS. Label column renamed from `default payment next month` (spaces) to `default.payment.next.month` (dots) to exercise the dot-style label path. Source file: `automl/data/regression/default of credit card clients.xls`. |
| TC-A-6 | `functional-test/tabular/classification_multiclass/wine_quality_multiclass_limited_classes_light_snappy.parquet` | [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) — Cortez et al. (2009) | Red (`winequality-red.csv`) and white (`winequality-white.csv`) files merged with `pd.concat`. Classes with fewer than 50 samples removed (`quality=3` with 30 rows, `quality=9` with 5 rows) to avoid NaN pseudo-labels during AutoGluon's stacking full-refit. Final dataset: 6,462 rows, classes 4–8. Source files: `automl/data/classification_multi/winequality-red.csv`, `automl/data/classification_multi/winequality-white.csv`. |

#### Parquet datasets

The `parquet` scenarios require AutoML pipelines with Parquet support
([pipelines-components#383](https://github.com/opendatahub-io/pipelines-components/pull/383)).
The fixtures in `automl/data/` cover Snappy, Gzip, Zstd, and uncompressed Parquet. The M4 fixture
stores a typed timestamp column. The mixed-format scenarios check the exported test set against the
user-provided input.

#### `inference_sample` format

Positive scenarios include an `inference_sample` sent as the `instances` payload to the KServe `/v1/models/<name>:predict` endpoint. The format differs by suite:

**Time series** — row-oriented list of plain-scalar dicts, sent verbatim:

```json
"inference_sample": [
  { "item_id": "H1", "timestamp": "1750-01-01 00:00:00", "target": 605.0 },
  { "item_id": "H1", "timestamp": "1750-01-01 01:00:00", "target": 586.0 }
]
```

**Tabular** — column-oriented: a single dict per sample where each value is a list; converted to per-row instances before scoring:

```json
"inference_sample": [
  {
    "area": [7420], "bedrooms": [4], "bathrooms": [2],
    "mainroad": ["yes"], "furnishingstatus": ["furnished"]
  }
]
```

When a scenario sets `deploy: true` and provides an `inference_sample`, the test scores the deployed model and asserts non-empty predictions are returned.

#### `expected_outcome` (negative scenarios)

Negative scenario entries include an `expected_outcome` field: a human-readable description of the expected failure mode (e.g. `"Fail fast with clear validation message"`). This field is informational only — it is not evaluated by the test runner. It exists to document design intent and aid debugging when a scenario passes unexpectedly.

#### `expected_error_pattern` (negative scenarios)

A regex matched (case-insensitively) against the run's failure details — task errors plus the logs of every failed pod. `expected_failing_task` alone only proves *something* broke in the right component; a missing S3 fixture, bad credentials or an OOM would all satisfy it. Pinning the message means the scenario passes only for the fault it injects:

```json
"expected_failing_task": ["timeseries-data-loader"],
"expected_error_pattern": "prediction_length must be greater than 0"
```

It also makes `expected_failing_task` cheap to keep loose: once the reason is pinned, listing both the loader and the training tasks tolerates validation moving between components across IR versions without ever accepting a wrong-reason failure.

The field is optional. The two `bad_credentials` scenarios leave it unset on purpose — the pod never starts when the secret is missing, so there are no logs to match; they carry an `expected_error_pattern_comment` recording why. When a pattern is set but no pod logs could be collected, the assertion message says so, since Kubernetes connectivity (not the pipeline) is then the likely cause.

#### `missing_object_keys` (negative scenarios)

S3 keys whose *absence* is the injected fault. Dataset setup uses only scenarios selected for execution after tag filters, pytest `-k`, `-m`, and test paths are applied. Before the first run is submitted, the session fixture uploads their required training and user-test files once per S3 key and then verifies with `head_object` that every required key exists and every `missing_object_keys` entry does not. Intentionally absent keys are never uploaded. For example, `-k "TC-A-2"` uploads only `titanic.csv` with the default configs. A fixture that never reached the bucket fails at setup with a clear message instead of surfacing twenty minutes later as a `NoSuchKey` that reads like a product bug. Uploads fail when a required key has no matching local CSV or Parquet file. Uploaded datasets are deleted at session teardown, including after setup or test failures. Dataset cleanup is unconditional; `AUTOML_FUNCTIONAL_TEST_KEEP_ARTIFACTS` only controls generated pipeline artifacts.

### Pass criteria

**Positive scenarios:**
- Pipeline run reaches `SUCCEEDED` within `RHOAI_PIPELINE_RUN_TIMEOUT`
- At least one model with a metrics JSON exists in S3
- Primary metric present (`r2` for regression, `accuracy` for classification, `MASE` for time series)
- Leaderboard HTML artifact exists in S3
- Sampled test dataset artifact exists in S3 as Parquet or CSV
- User-provided test scenarios (`user_test_data` tag): `sampled_test_dataset` matches the external dataset row count rather than a default 80/20 holdout
- When `run_notebook: true`, a selected predictor notebook completes in a Kubernetes Job
- *(when `deploy: true`)* InferenceService becomes Ready and returns non-empty predictions

**Negative scenarios:**
- Pipeline run reaches `FAILED` within 600 s
- At least one of `expected_failing_task` names appears among the run's failed tasks (the list also contains DAG nodes — the root pipeline and `condition-*` groups — which fail whenever any child does; ignore them when reading a failure message)
- `expected_error_pattern`, when set, matches the task errors or failed-pod logs

### Troubleshooting

- **Tests skip with "AutoML functional test env not set"** — one of the required variables is missing; check `.env.ml` against `.env.ml.example`.
- **Session setup fails with `MaxRetryError` / `Connection to api.<domain> timed out`** — the OpenShift API was unreachable from the test runner. First check whether the runner needs an egress proxy and that `HTTPS_PROXY` uses an explicit scheme; the harness normalizes it and configures the kubernetes and KFP clients automatically (see [Corporate proxy](#corporate-proxy)). If it still fails, verify DNS, firewall/VPN, and load-balancer health from the runner with `curl -k https://api.<domain>:6443/version`. This is infrastructure connectivity, not an AutoML/AutoRAG test failure.
- **HardwareProfile 404** — `RHOAI_HARDWARE_PROFILE_NAME` does not exist on the cluster. Run `oc get hardwareprofile -n redhat-ods-applications` to find the correct name, or set `RHOAI_HARDWARE_PROFILE_RESOURCE_VERSION` to skip the live fetch.
- **InferenceService OOMKilled** — increase `RHOAI_PREDICTOR_MEMORY` (default `4Gi`; AutoGluon models can be large).
- **Scoring HTTP 500** — check pod logs; the test captures and prints them automatically on failure.
- **Notebook Job fails** — confirm `RHOAI_NOTEBOOK_RUNNER_IMAGE` contains `boto3`, `papermill`, and the generated notebook's runtime dependencies; the failed Job pod log is included in the test failure.
- **Notebook Job fails with `SSL: CERTIFICATE_VERIFY_FAILED ... self-signed certificate in certificate chain`** — the notebook's MaaS (or S3) endpoint is signed by a private CA. Do not disable verification; publish the CA instead. For the cluster's default ingress certificate (routes under `*.apps`): `oc -n openshift-config-managed get configmap default-ingress-cert -o jsonpath='{.data.ca-bundle\.crt}' > ingress-ca.pem`, then `oc -n "$RHOAI_PROJECT_NAME" create configmap notebook-ca-bundle --from-file=ca-bundle.crt=ingress-ca.pem` and set `RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP=notebook-ca-bundle`. Alternatively, add the PEM data as a `MAAS_CA_BUNDLE` key to the MaaS secret.
- **ISVC creation HTTP 500 (`no endpoints available for service "kserve-webhook-server-service"`)** — the KServe webhook pod is down. Run `oc rollout restart deployment/kserve-controller-manager -n redhat-ods-applications` and wait for it to become ready before re-running the test.
- **ISVC creation HTTP 500 (`no endpoints available for service "rhods-operator-service"`)** — the RHODS operator webhook pod is down. Run `oc rollout restart deployment/rhods-operator -n redhat-ods-operator` and wait for it to become ready before re-running the test.
- **Every remaining test fails with `KFP API returned 401 Unauthorized`** — `RHOAI_TOKEN` expired part-way through the run. A full AutoML suite takes well over an hour; refresh the token (`oc whoami -t`) in `.env.ml` before starting, or run a tag-filtered subset. (Without the guard installed by `make_kfp_client_for_session`, the KFP SDK reacts to the 401 by trying a GCP token refresh, gets `None`, and every later call dies inside urllib3 with `TypeError: expected string or bytes-like object, got 'NoneType'`.)
- **`boto3` / `kubernetes` import errors** — re-run `uv sync`.

---

## AutoRAG functional tests

End-to-end tests for the Documents RAG optimization and indexing pipelines. They submit pipeline runs to KFP, validate S3 artifacts, and can execute generated optimization notebooks in Kubernetes Jobs.

The selected scenarios' document inputs and optimization benchmarks are always uploaded from `autorag/data/` before the tests run. Documents go to `INPUT_DATA_BUCKET_NAME`; benchmarks go to `TEST_DATA_BUCKET_NAME`. Indexing-only runs upload only their document inputs. Shared keys are uploaded once per bucket. Uploaded datasets are deleted at session teardown, including after setup or test failures. `AUTORAG_FUNCTIONAL_TEST_KEEP_ARTIFACTS` only controls generated pipeline artifacts.

### Directory layout

```
autox_tests/
├── .env.rag.example                       # env template — copy to .env.rag and fill in
└── autorag/
    ├── conftest.py                        # pytest fixtures (KFP client, S3 client, pipeline YAML)
    ├── test_pipeline_functional.py        # optimization positive + negative tests
    ├── test_indexing_pipeline_functional.py # indexing positive + negative tests
    ├── utils.py                           # run submission, diagnostics, artifact validation
    └── configs/
        ├── configs.py                     # dataclasses + config loaders
        ├── optimisation_test_configs.json # optimization scenario definitions
        └── indexing_test_configs.json     # indexing scenario definitions
```

### Prerequisites

```bash
uv sync
# or
pip install -e .
```

You also need a running RHOAI cluster with Data Science Pipelines, a MaaS (Model-as-a-Service) inference endpoint, and a vector database (Milvus, PGVector, or Neo4j).

### Environment setup

```bash
cp autox_tests/.env.rag.example autox_tests/.env.rag
# edit .env.rag with your cluster details
```

#### Required

| Variable | Purpose |
|---|---|
| `RHOAI_KFP_URL` | Data Science Pipelines HTTP API URL |
| `RHOAI_TOKEN` | Bearer token for KFP |
| `RHOAI_PROJECT_NAME` | OpenShift namespace for pipeline runs |
| `TEST_DATA_SECRET_NAME` | Kubernetes secret with S3 credentials for test data |
| `TEST_DATA_BUCKET_NAME` | S3 bucket for test data |
| `INPUT_DATA_BUCKET_NAME` | S3 bucket for input documents |
| `INPUT_DATA_SECRET_NAME` | Kubernetes secret for input data bucket |
| `MAAS_SECRET_NAME` | Kubernetes secret for MaaS scenarios (`MAAS_BASE_URL`, `MAAS_API_KEY`) |
| `EMBEDDING_MODEL_SECRET_NAME` | Direct OpenAI-compatible embedding Secret for `direct-openai` scenarios |
| `GENERATION_MODEL_SECRET_NAME` | Direct OpenAI-compatible generation Secret for optimization scenarios tagged `direct-openai` |
| `VECTOR_DB_SECRET_NAME` | Kubernetes secret with the standard scenarios' vector DB connection (`MILVUS_*` or `PGVECTOR_*` keys) |
| `NEO4J_DB_SECRET_NAME` | Kubernetes secret with `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD`; required for the `neo4j` scenario |

The [Corporate proxy](#corporate-proxy) settings (`HTTPS_PROXY` and `NO_PROXY`) apply to AutoRAG as well.

#### S3 artifact validation

| Variable | Purpose |
|---|---|
| `ARTIFACTS_AWS_ACCESS_KEY_ID` | S3 access key for artifact bucket |
| `ARTIFACTS_AWS_SECRET_ACCESS_KEY` | S3 secret key for artifact bucket |
| `ARTIFACTS_AWS_S3_ENDPOINT` | S3 endpoint for artifact bucket |
| `ARTIFACTS_AWS_DEFAULT_REGION` | S3 region (default: `us-east-1`) |
| `RHOAI_TEST_ARTIFACTS_BUCKET` | Bucket where pipeline outputs are written. Required for `TC-P-10` and `IDX-P-4`. |

#### Pipeline package mode

Managed AutoRAG pipelines are used by default for both optimization and indexing. Set `RHOAI_USE_MANAGED_PIPELINES=false` to use compiled YAML packages: `AUTORAG_PIPELINE_PATH` for optimization and `AUTORAG_INDEXING_PIPELINE_PATH` for indexing. Only paths needed by the selected tests are required. In managed mode, both YAML paths are ignored.

#### Notebook execution (optimization only)

| Variable | Default | Purpose                                                                                                                                            |
|---|---|----------------------------------------------------------------------------------------------------------------------------------------------------|
| `RHOAI_NOTEBOOK_RUNNER_IMAGE` | — | Image containing Python, `boto3`, `papermill`, and notebook dependencies. Required when an optimization scenario enables `run_notebook`.           |
| `RHOAI_NOTEBOOK_JOB_TIMEOUT` | `900` | Maximum seconds to wait for each notebook Job.                                                                                                     |
| `RHOAI_NOTEBOOK_CPU` | `2` | CPU request and limit for the notebook Job container.                                                                                              |
| `RHOAI_NOTEBOOK_MEMORY` | `4Gi` | Memory request and limit for the notebook Job container.                                                                                           |
| `RHOAI_NOTEBOOK_KERNEL_NAME` | `python3` | Jupyter kernel registered in the runner image.                                                                                                     |
| `RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP` | — | Optional ConfigMap with a CA bundle (default key `ca-bundle.crt`) trusted by the notebook Job. Set it when the MaaS (or S3) route is signed by a private CA — for example the cluster's default ingress certificate — instead of disabling TLS verification. The runner points `MAAS_CA_BUNDLE` (ai4rag's hook) at the file and exports a merged system+private bundle via `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE`. |
| `RHOAI_NOTEBOOK_CA_BUNDLE_CONFIGMAP_KEY` | `ca-bundle.crt` | ConfigMap key holding the PEM bundle when it is not `ca-bundle.crt` (for example `tls.crt` from `router-certs-default`).                            |
| `S3_SSL_VERIFY` | `true` | Verify S3 TLS in the notebook Job; use `false` only for a trusted development endpoint with a self-signed certificate.                             |
| Model Secrets | — | MaaS Jobs import `MAAS_SECRET_NAME`. Direct-model Jobs map keys from `EMBEDDING_MODEL_SECRET_NAME` and `GENERATION_MODEL_SECRET_NAME` to each model role. A `MAAS_CA_BUNDLE` key with PEM data in the MaaS Secret is an alternative to the ConfigMap. |
| Scenario database Secret | — | Jobs use `VECTOR_DB_SECRET_NAME` or the database Secret configured for the scenario. |
| `RHOAI_TEST_S3_SECRET_NAME` | — | Existing S3 secret injected into notebook Jobs.                                                                                                    |

#### Model IDs

| Variable | Purpose |
|---|---|
| `AUTORAG_EMBEDDING_MODELS` | Embedding model IDs (JSON array / comma-separated) for optimization configs using `"env"` |
| `AUTORAG_GENERATION_MODELS` | Generation model IDs (JSON array / comma-separated) for optimization configs using `"env"` |
| `AUTORAG_INDEXING_EMBEDDING_MODEL_ID` | Embedding model ID for MaaS indexing scenarios using `"env"` |
| `AUTORAG_INDEXING_DIRECT_EMBEDDING_MODEL_ID` | `OPENAI_MODEL` from the direct embedding Secret for indexing scenarios using `"env"` |
| `AUTORAG_INDEXING_FOUNDATION_MODEL_ID` | Generation model ID used for Neo4j graph extraction in `IDX-P-3` |

#### Test filtering and timeouts

| Variable | Default | Purpose |
|---|---|---|
| `AUTORAG_FUNCTIONAL_TESTS_TAGS` | — | Comma-separated tags — only matching scenarios run. Unset = run all. |
| `AUTORAG_TEST_CONFIGS_PATH` | — | Path to custom optimization configs JSON. Overrides built-in `optimisation_test_configs.json`. |
| `RHOAI_PIPELINE_RUN_TIMEOUT` | `3600` | Max seconds to wait for a pipeline run |
| `K8S_API_URL` | — | Kubernetes API URL for pod log fetching (derived from KFP URL when unset) |

### Running the tests

```bash
# All AutoRAG functional tests
pytest autox_tests/autorag/ -v

# Positive scenarios only
pytest autox_tests/autorag/ -m positive -v

# Optimization tests only
pytest autox_tests/autorag/test_pipeline_functional.py -v

# Indexing tests only
pytest autox_tests/autorag/test_indexing_pipeline_functional.py -v

# Smoke scenarios only
AUTORAG_FUNCTIONAL_TESTS_TAGS=smoke pytest autox_tests/autorag/ -v

# Single scenario
pytest autox_tests/autorag/ -k "TC-P-1" -v
```

### Test scenarios

Scenarios are defined in `configs/optimisation_test_configs.json` (optimization) and `configs/indexing_test_configs.json` (indexing). Each entry specifies `id`, `description`, `tags`, `expected_result` (`"pass"` or `"fail"`), and per-scenario pipeline inputs. MaaS optimization uses candidate model lists. Direct-model scenarios use model Secrets, and standalone indexing supplies an embedding model ID. The vector-store backend is auto-detected from the selected database Secret. Scenarios use `VECTOR_DB_SECRET_NAME` by default and can select a dedicated Secret by setting `db_secret_name` or `db_secret_name_env`. `TC-P-9` uses `NEO4J_DB_SECRET_NAME`.

Only positive optimization scenarios accept `"run_notebook": true`; it defaults to `false`. This runs the best pattern's indexing and inference notebooks sequentially in one Kubernetes Job pod. AutoRAG has no `deploy` field, and indexing scenarios do not run notebook Jobs.

### Pass criteria

**Positive scenarios:**
- Pipeline run reaches `SUCCEEDED`
- At least one pattern artifact exists in S3
- Indexing notebook, inference notebook, and `evaluation_results.json` exist in S3
- When the optimization scenario has `run_notebook: true`, the best pattern's indexing and inference notebooks complete sequentially in one Kubernetes Job pod

**Negative scenarios:**
- Pipeline run reaches `FAILED` within 600 s
- Failure details are logged

### Troubleshooting

- **Tests skip** — check that all required variables are set in `.env.rag`.
- **Pod log fetch fails** — set `K8S_API_URL` explicitly if the automatic derivation from the KFP URL does not match your cluster pattern.
- **Notebook Job fails** — confirm the runner image includes `boto3`, `papermill`, and the notebook's dependencies; the failed Job pod log is included in the test failure.
