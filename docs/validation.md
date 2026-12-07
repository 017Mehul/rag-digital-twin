# System Validation Guide

This document captures the final checkpoint evidence for the RAG Digital Twin project: what is validated, how it is validated, and where each requirement is implemented and tested.

## Final Checkpoint Status

- All automated tests pass with `python -m pytest -q`.
- End-to-end, integration-property, and performance benchmarks are covered by dedicated test modules.
- Requirement coverage is traceable from acceptance criteria to implementation and tests.
- User-facing and integration-facing documentation is available in `README.md` and `docs/api.md`.

## Validation Commands

Run the complete validation suite:

```bash
python -m pytest -q
```

Run focused validation suites:

```bash
pytest -q tests/test_cli.py
pytest -q tests/test_integration.py
pytest -q tests/test_performance.py
pytest -q tests/test_rag_pipeline.py
```

## Performance Expectations

The benchmark-oriented tests in `tests/test_performance.py` define the project's current acceptance thresholds:

- Ingesting a 60-document corpus must complete in under `10.0` seconds.
- Running 12 concurrent queries with 4 worker threads must complete in under `5.0` seconds.
- Searching a 140-document corpus across sampled queries must complete in under `4.0` seconds.
- Peak Python memory during a 120-document ingestion benchmark must stay under `64 MB`.

These checks validate Requirements `8.1` and `8.3`, while the concurrent-query tests in `tests/test_integration.py` validate Requirement `8.2`.

## Requirement Traceability

| Requirement | Primary implementation | Representative tests |
| --- | --- | --- |
| `1. Document Ingestion and Preprocessing` | `src/document_processor.py`, `src/cli.py` | `tests/test_document_processor.py`, `tests/test_cli.py`, `tests/test_integration.py` |
| `2. Vector Embedding Generation` | `src/embedding_generator.py`, `src/providers/embedding_provider.py`, `src/providers/factory.py` | `tests/test_embedding_generator.py`, `tests/test_provider_factory.py`, `tests/test_integration.py` |
| `3. Vector Database Storage` | `src/vector_store.py` | `tests/test_vector_store.py`, `tests/test_integration.py`, `tests/test_performance.py` |
| `4. Query Processing and Similarity Search` | `src/query_processor.py`, `src/context_retriever.py` | `tests/test_query_processor.py`, `tests/test_context_retriever.py`, `tests/test_integration.py` |
| `5. Context Retrieval and Response Generation` | `src/context_retriever.py`, `src/response_generator.py`, `src/providers/llm_provider.py` | `tests/test_response_generator.py`, `tests/test_integration.py` |
| `6. System Integration and Pipeline Orchestration` | `src/rag_pipeline.py`, `src/cli.py`, `src/utils/logging_utils.py` | `tests/test_rag_pipeline.py`, `tests/test_integration.py`, `tests/test_cli.py` |
| `7. Configuration and Extensibility` | `src/models/rag_config.py`, `src/utils/config_utils.py`, `src/providers/factory.py`, `docs/api.md` | `tests/test_models.py`, `tests/test_provider_factory.py`, `tests/test_cli.py`, `tests/test_rag_pipeline.py` |
| `8. Performance and Scalability` | `src/rag_pipeline.py`, `src/vector_store.py`, `src/embedding_generator.py` | `tests/test_performance.py`, `tests/test_integration.py`, `tests/test_vector_store.py` |
| `9. Explainability and Transparency` | `src/response_generator.py`, `src/context_retriever.py`, `src/rag_pipeline.py` | `tests/test_response_generator.py`, `tests/test_query_processor.py`, `tests/test_rag_pipeline.py`, `tests/test_integration.py` |

## Documentation Coverage

- `README.md` covers installation, configuration templates, CLI usage, Python API entry points, and test commands.
- `docs/api.md` covers integration patterns for the high-level pipeline and lower-level components.
- `docs/validation.md` covers release validation, requirement traceability, and benchmark expectations.

## Notes on Graceful Degradation

Final validation also confirms resilience expectations:

- Invalid or unsupported documents fail per-file without aborting successful document ingestion.
- Query-time failures produce a safe fallback response instead of crashing the caller.
- Concurrent query handling preserves vector-store integrity, audit events, and performance metrics.
- Persisted vector stores can be reloaded and validated before reuse.

## Evidence and abstention

Run `pytest -q tests/test_evidence.py`. This covers original PDF page numbering
(including blank pages), the exact included excerpt, valid source references,
and abstention when the model omits or invents source labels.

The dashboard lets a reader expand cited evidence. It does not interpret
reference validity as a calibrated accuracy score, and a valid reference does
not prove that each generated claim is entailed. Re-ingest old PDF indexes to
attach page metadata. The tests use a deterministic model stub and are not a
live-provider quality benchmark.

`benchmarks/grounding/` contains a synthetic policy and a five-question smoke
scorecard. Upload the policy file, capture `/api/query` JSON bodies into an object
keyed by case ID from `cases.json`, and run
`python benchmarks/grounding/score.py captured.json`. This checks expected
source and answer terms or abstention, separately for each case. Or, with the app running on localhost, run `python benchmarks/grounding/run_local.py --port 8000` to upload the synthetic document in a fresh session, capture all five answers, and print the scorecard. The runner never sends an arbitrary local file and exits nonzero if the grounding check or either endpoint fails. The configured RAG service may call its own model provider. Keyword checks
are a smoke signal, not an entailment benchmark; review successful answers too.


### What the credential-free run demonstrated

The 131 automated tests passed, but an independent run of the actual API and
FAISS stack using `config/rag_config.local.yaml` passed only one of the five
synthetic grounding questions. That configuration uses deterministic mock
embeddings and mock answers. It does not exercise a production model. Two
questions not supported by the policy text nevertheless received citations;
the loan-period case abstained and the renewal answer missed the expected term.
Do not treat accepted citation identifiers as evidence of answer entailment.

Before opening a staging instance to users, run the scorecard against the
selected provider with synthetic data only, inspect every answer against its
cited excerpt, and use a more representative evaluation set to assess provider
quality and abstention. Do not make live provider calls merely to run the local
unit suite.

## Single-instance release boundary

The anonymous site is still an ephemeral demonstration, not a persistent or
multi-tenant document store. Test `tests/test_release_limits.py` for declared
and streamed over-size bodies and active-session capacity. Up to eight query or
ingest operations can be admitted concurrently per process, and
`RAG_MAX_SESSIONS` bounds occupied indexes. Browser query history is scoped to
the tab rather than stored permanently by the app.

Before serving untrusted traffic, confirm TLS and a same-origin proxy,
ingress-level body/time/rate limits shared across instances, provider spending
limits, health and latency monitoring, and a real load/runbook test. Use a
single process for coherent ephemeral sessions. A durable multi-worker
deployment still needs external session/index storage, enforceable tenant
isolation and a retention policy. The repository tests use stub providers.
