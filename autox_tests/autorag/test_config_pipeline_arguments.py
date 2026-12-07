"""Unit tests for AutoRAG scenario-to-pipeline argument mapping."""

import pytest

from autox_tests.autorag.configs.configs import (
    get_indexing_configs_for_run,
    get_test_configs_for_run,
)
from autox_tests.autorag.conftest import get_functional_config, get_indexing_functional_config
from autox_tests.autorag.test_indexing_pipeline_functional import _assert_indexing_report


pytestmark = pytest.mark.config

_BASE = {
    "test_data_secret_name": "test-s3",
    "test_data_bucket_name": "test-bucket",
    "input_data_secret_name": "input-s3",
    "input_data_bucket_name": "input-bucket",
    "maas_secret_name": "maas",
    "vector_db_secret_name": "standard-vector-db",
}


@pytest.fixture(autouse=True)
def _clear_scenario_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTORAG_FUNCTIONAL_TESTS_TAGS", raising=False)
    monkeypatch.delenv("AUTORAG_EXPECTED_VECTOR_PROVIDER", raising=False)
    monkeypatch.delenv("NEO4J_DB_SECRET_NAME", raising=False)
    monkeypatch.setenv("AUTORAG_EMBEDDING_MODELS", '["embedding-model"]')
    monkeypatch.setenv("AUTORAG_GENERATION_MODELS", '["generation-model"]')
    monkeypatch.setenv("AUTORAG_INDEXING_EMBEDDING_MODEL_ID", "embedding-model")
    monkeypatch.setenv("AUTORAG_INDEXING_FOUNDATION_MODEL_ID", "generation-model")


def test_standard_scenario_uses_default_database_secret() -> None:
    scenario = next(c for c in get_test_configs_for_run("positive") if c.id == "TC-P-1")

    arguments = scenario.get_pipeline_arguments(
        dict(_BASE, embedding_model_secret_name="embed", generation_model_secret_name="generate")
    )
    assert arguments["db_secret_name"] == "standard-vector-db"
    assert arguments["maas_secret_name"] == "maas"
    assert arguments["embedding_models"] == ["embedding-model"]
    assert arguments["generation_models"] == ["generation-model"]
    assert "embedding_model_secret_name" not in arguments
    assert "generation_model_secret_name" not in arguments


def test_model_secret_prerequisites_depend_on_scenario() -> None:
    scenarios = {c.id: c for c in get_test_configs_for_run("positive")}
    direct = scenarios["TC-P-10"]
    maas = scenarios["TC-P-1"]
    direct_config = {"embedding_model_secret_name": "embed", "generation_model_secret_name": "generate"}

    assert direct.missing_model_env_vars(_BASE) == [
        "EMBEDDING_MODEL_SECRET_NAME", "GENERATION_MODEL_SECRET_NAME",
    ]
    assert direct.missing_model_env_vars({"embedding_model_secret_name": "embed"}) == [
        "GENERATION_MODEL_SECRET_NAME",
    ]
    assert direct.missing_model_env_vars(direct_config) == []
    assert maas.missing_model_env_vars(direct_config) == ["MAAS_SECRET_NAME"]
    assert maas.missing_model_env_vars(_BASE) == []


def test_direct_model_secret_names_are_loaded_without_maas(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "RHOAI_KFP_URL": "https://kfp.example.invalid",
        "RHOAI_TOKEN": "token",
        "AWS_S3_ENDPOINT": "https://s3.example.invalid",
        "AWS_ACCESS_KEY_ID": "access",
        "AWS_SECRET_ACCESS_KEY": "secret",
        "TEST_DATA_BUCKET_NAME": "benchmarks",
        "INPUT_DATA_BUCKET_NAME": "inputs",
        "VECTOR_DB_SECRET_NAME": "vector-db",
        "MAAS_SECRET_NAME": "",
        "EMBEDDING_MODEL_SECRET_NAME": " embed ",
        "GENERATION_MODEL_SECRET_NAME": "generate",
    }.items():
        monkeypatch.setenv(name, value)

    config = get_functional_config()

    assert config["maas_secret_name"] == ""
    assert config["embedding_model_secret_name"] == "embed"
    assert config["generation_model_secret_name"] == "generate"

    monkeypatch.setenv("TEST_DATA_BUCKET_NAME", "")
    indexing_config = get_indexing_functional_config()
    assert indexing_config["maas_secret_name"] == ""
    assert indexing_config["embedding_model_secret_name"] == "embed"


@pytest.mark.parametrize(("pass_type", "scenario_id"), [("positive", "TC-P-10"), ("negative", "TC-F-5")])
def test_direct_model_scenario_payload(pass_type, scenario_id) -> None:
    scenario, = get_test_configs_for_run(pass_type, tags=["direct-openai"])
    assert scenario.id == scenario_id
    config = dict(_BASE, embedding_model_secret_name="embed", generation_model_secret_name="generate")

    arguments = scenario.get_pipeline_arguments(config)

    assert arguments["maas_secret_name"] == ""
    assert arguments["embedding_model_secret_name"] == "embed"
    assert arguments["generation_model_secret_name"] == "generate"
    assert arguments["db_secret_name"] == "standard-vector-db"
    assert arguments["input_data_keys"] == ["datasets/rag/rh_summit_2026/documents"]
    assert arguments["test_data_key"] == "datasets/rag/rh_summit_2026/benchmark_data.json"
    assert arguments["optimization_max_rag_patterns"] == 4
    assert arguments["optimization_metric"] == "unitxt:answer_correctness"
    assert "generation_models" not in arguments
    if pass_type == "positive":
        assert "embedding_models" not in arguments
        assert scenario.run_notebook
    else:
        assert arguments["embedding_models"] == ["unexpected-candidate"]
        assert scenario.expected_failing_task == "validate-optimization-models"
        assert scenario.expected_error == "embedding_models must be empty for direct models."


def test_neo4j_scenario_uses_its_dedicated_database_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEO4J_DB_SECRET_NAME", "neo4j-vector-db")
    scenario = next(c for c in get_test_configs_for_run("positive") if c.id == "TC-P-9")

    assert scenario.get_pipeline_arguments(_BASE)["db_secret_name"] == "neo4j-vector-db"


def test_neo4j_scenario_uses_the_lightweight_dataset() -> None:
    scenario = next(c for c in get_test_configs_for_run("positive") if c.id == "TC-P-9")

    assert scenario.input_data_keys == ["datasets/rag/neo4j_light/documents"]
    assert scenario.test_data_key == "datasets/rag/neo4j_light/benchmark_data.json"
    assert scenario.run_notebook is False


def test_dedicated_database_secret_env_is_required() -> None:
    scenario = next(c for c in get_test_configs_for_run("positive") if c.id == "TC-P-9")

    with pytest.raises(EnvironmentError, match="NEO4J_DB_SECRET_NAME"):
        scenario.get_pipeline_arguments(_BASE)


def test_neo4j_indexing_scenario_uses_its_dedicated_database_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEO4J_DB_SECRET_NAME", "neo4j-vector-db")
    scenario = next(c for c in get_indexing_configs_for_run("positive") if c.id == "IDX-P-3")

    arguments = scenario.get_pipeline_arguments(_BASE)

    assert arguments["db_secret_name"] == "neo4j-vector-db"
    assert arguments["input_data_keys"] == ["datasets/rag/neo4j_light/documents"]
    assert arguments["foundation_model_id"] == "generation-model"
    assert arguments["graph_extraction_config"] == {"mode": "constrained"}
    assert "kg_extraction_config" not in arguments
    assert "embedding_model_secret_name" not in arguments
    assert scenario.expected_vector_provider == "neo4j"


def test_direct_indexing_scenario_payload() -> None:
    scenario, = get_indexing_configs_for_run("positive", tags=["direct-openai"])
    assert scenario.id == "IDX-P-4"
    config = dict(_BASE, embedding_model_secret_name="embed")

    assert scenario.get_pipeline_arguments(config) == {
        "db_secret_name": "standard-vector-db",
        "embedding_model_id": "embedding-model",
        "embedding_model_secret_name": "embed",
        "input_data_secret_name": "input-s3",
        "input_data_bucket_name": "input-bucket",
        "input_data_keys": ["datasets/rag/rh_summit_2026/documents"],
        "maas_secret_name": "",
    }


def test_direct_indexing_checks_prerequisites_before_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario, = get_indexing_configs_for_run("positive", tags=["direct-openai"])
    monkeypatch.delenv("AUTORAG_INDEXING_EMBEDDING_MODEL_ID")

    assert scenario.missing_model_env_vars(_BASE) == [
        "EMBEDDING_MODEL_SECRET_NAME", "AUTORAG_INDEXING_EMBEDDING_MODEL_ID",
    ]


@pytest.mark.parametrize("binding_secret", ["embed", "other"])
def test_direct_indexing_report_must_match_submitted_binding(binding_secret: str) -> None:
    scenario, = get_indexing_configs_for_run("positive", tags=["direct-openai"])
    arguments = {
        "embedding_model_id": "embedding-model",
        "embedding_model_secret_name": "embed",
    }
    report = {
        "total_documents": 4, "completed": 4, "failed": 0, "total_chunks": 10,
        "settings": {
            "store_binding": {"provider_type": "milvus", "collection_name": "my_collection"},
            "embedding": {
                "model_id": arguments["embedding_model_id"],
                "binding": {
                    "type": "direct", "secret_name": binding_secret,
                    "base_url": "https://embed.example.invalid/v1",
                },
            },
        },
    }
    if binding_secret == "embed":
        _assert_indexing_report(report, scenario, arguments)
    else:
        with pytest.raises(AssertionError, match="Embedding binding secret_name"):
            _assert_indexing_report(report, scenario, arguments)
