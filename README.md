# AutoX CI

End-to-end test suite and CI tooling for AutoX components (AutoRAG, AutoML) running on Red Hat OpenShift AI with Kubeflow Pipelines.

## Project structure

```
autox_tests/
  autorag/              AutoRAG functional tests (pipeline submission, artifact + notebook validation)
  automl/               AutoML functional tests (tabular, time series)
  lib/                  Shared utilities (env loading, KFP helpers, S3, failure diagnostics)
  .env.rag.example      Env template for AutoRAG tests
  .env.ml.example       Env template for AutoML tests
run_tests.sh            Test runner (uv + pytest wrapper)
pyproject.toml          Dependencies, extras, and pytest markers
```

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- [pre-commit](https://pre-commit.com/) for the `autox_tests` Ruff checks
- A RHOAI cluster with Data Science Pipelines enabled
- Environment variables for cluster access and pipeline parameters (see `.env.*.example` files)

## Quick start

1. In the RHOAI UI, create an **S3 Data Connection** in your test namespace (e.g. `minio`) and set its secret name in the suite's local env file (`autox_tests/.env.ml` or `autox_tests/.env.rag`).
2. Copy and fill the env template — leave **`RHOAI_KFP_URL` unset** so tests auto-create **DSPA** and import managed pipelines.
3. Run via `run_tests.sh` (details: [autox_tests/README.md](autox_tests/README.md#running-tests-cluster-setup)).

```bash
# AutoML
cp autox_tests/.env.ml.example autox_tests/.env.ml
./run_tests.sh --suite automl --env-file autox_tests/.env.ml -t smoke

# AutoRAG
cp autox_tests/.env.rag.example autox_tests/.env.rag
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag -t smoke
```

Git ignores the filled-in `.env.ml` and `.env.rag` files; the `.example` templates remain tracked.

## Code quality

Pre-commit runs Ruff only on Python files under `autox_tests/`. Install the hook after cloning the repository:

```bash
pre-commit install
```

Run the configured check manually at any time:

```bash
pre-commit run ruff --all-files
```

## Test runner (`run_tests.sh`)

```
./run_tests.sh [OPTIONS] [MARKER_EXPR] [-- PYTEST_ARGS...]
```

| Option | Description |
|---|---|
| `-t, --tags TAGS` | Comma-separated tags for scenario filtering (matched against test config JSON) |
| `--env-file FILE` | Source a `.env` file before running (shell exports take precedence) |
| `--rag-configs PATH` | Custom AutoRAG test configs JSON (sets `AUTORAG_TEST_CONFIGS_PATH`) |
| `--tabular-configs PATH` | Custom AutoML tabular test configs JSON (sets `AUTOML_TABULAR_TEST_CONFIGS_PATH`) |
| `--timeseries-configs PATH` | Custom AutoML timeseries test configs JSON (sets `AUTOML_TIMESERIES_TEST_CONFIGS_PATH`) |
| `--dry-run` | Print the command without executing |

Everything after `--` is forwarded to pytest.

Suite runs exclude `config`-marked configuration/unit tests by default
(`-m "not config"`); pass a marker expression that selects `config` to run them.

### Persistent test artifacts

Pass `--log-dir PATH` (or set `AUTOX_TEST_LOG_DIR`) to retain per-test artifacts:

```bash
./run_tests.sh --suite automl --log-dir test-logs
```

The layout is shared by AutoRAG and AutoML:

```text
test-logs/
  session-<timestamp>-<id>/
    summary.json
    instrumentation.jsonl
    tests/
      <sanitized-test-id>__<hash>/
        attempt-001/
          run.log
          error.log
          instrumentation.jsonl
```

Each pytest invocation gets a unique `session-*` directory, so repeated runs
never combine artifacts. Within that session, `summary.json` contains suite
timestamps, passed/failed/skipped counts, retry counts, and each test's final
artifact path. Every test invocation gets its own `attempt-NNN` directory,
including reruns. `run.log` records setup, call, teardown, captured output, and
redacted application logs. `error.log` is written for failed or errored
attempts. Instrumentation records service versions, service endpoints,
endpoint durations, and status codes; credentials, query strings, and sensitive
payloads are omitted.

When a CI runner archives the `--log-dir` directory as a job artifact,
reviewers can retrieve logs by test ID and attempt number without parsing the
console output.

### Examples

```bash
# AutoRAG smoke tests
./run_tests.sh --env-file autox_tests/.env.rag -t smoke "autorag and positive"

# AutoML tabular tests
./run_tests.sh --env-file autox_tests/.env.ml "tabular"

# Dry-run to inspect the command
./run_tests.sh --dry-run "autorag and negative"

# Pass extra pytest flags
./run_tests.sh --env-file autox_tests/.env.rag "autorag" -- -v -x
```

## Pytest markers

| Marker | Description |
|---|---|
| `autorag` | AutoRAG pipeline tests |
| `tabular` | Tabular AutoML tests |
| `timeseries` | Time series AutoML tests |
| `positive` | Scenarios expected to pass |
| `negative` | Scenarios expected to fail |
| `integration` | Integration tests hitting a live cluster |
| `openshift_ai` | RHOAI-specific scenarios |
| `config` | Configuration, pipeline-argument, and reporting unit tests |

Combine markers with `and` / `or` / `not` in the marker expression:

```bash
./run_tests.sh "autorag and positive and not integration"
```

## Credential redaction

`RHOAI_TOKEN`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and other
environment-provided credentials never appear in pytest output: tracebacks,
function arguments, captured stdout/stderr, log sections, live logs, and the
JUnit XML are sanitized (`autox_tests/lib/redaction.py`). Redaction also
handles truncated values that pytest prints as `head...` or `head...tail`, and
escaped spellings such as the doubled backslashes `repr()` emits.
Credentials kept in functional-test config dicts are wrapped in `SecretStr`,
whose `repr()` is masked while `str()` still returns the real value (needed by
boto3/kubernetes). JUnit XML is sanitized when produced with `--junitxml`.

## Submodule usage

This repo can be embedded as a git submodule:

```bash
./submodules/autox-ci/run_tests.sh --env-file my.env "autorag"
```

`run_tests.sh` resolves paths relative to its own location, so it works from any calling directory.

### Custom test configurations

Downstream repos can provide their own test config JSONs to override the built-in scenarios (e.g. different datasets, models, or S3 paths). Custom files must follow the same JSON schema as the built-in configs.

```bash
# AutoRAG with custom scenarios
./submodules/autox-ci/run_tests.sh --suite autorag --env-file my.env \
    --rag-configs my_configs/autorag_scenarios.json

# AutoML with custom tabular + timeseries scenarios
./submodules/autox-ci/run_tests.sh --suite automl --env-file my.env \
    --tabular-configs my_configs/tabular.json \
    --timeseries-configs my_configs/timeseries.json
```

The same overrides work via environment variables (useful in CI):

```bash
export AUTORAG_TEST_CONFIGS_PATH=my_configs/autorag_scenarios.json
./submodules/autox-ci/run_tests.sh --suite autorag --env-file my.env
```
