# Architecture Decision Record: Secure Aggregation Engine

- **Status:** Accepted for evaluation; implementation not yet integrated
- **Decision date:** 2026-12-07
- **Decision owners:** TensorVeil project
- **Scope:** First real secure-aggregation prototype

## Context

TensorVeil currently has a FastAPI coordinator that receives and persists plaintext model updates. The protocol-neutral contracts and test-only mask-cancellation simulator are not cryptographic protections. We need an established implementation rather than designing a new cryptographic protocol.

The first integration must preserve the current dashboard and SDK while ensuring that a secure round never routes individual plaintext updates through the existing `Coordinator.submit` method or the existing `POST /api/nodes/update` endpoint.

## Decision

Evaluate **Flower's SecAgg+ workflow** as the first secure-aggregation engine.

Flower documents a SecAgg+ workflow with setup, key sharing, masked-vector collection, and unmasking stages. It supports weighted aggregation by masking both the client weight and weighted model parameters. Its documented configuration exposes share count, reconstruction threshold, maximum weight, clipping range, quantization range, modulus range, and timeout.

References:
- Flower secure-aggregation overview: https://flower.ai/docs/framework/main/en/explanation-ref-secure-aggregation-protocols.html
- SecAggPlusWorkflow API and configuration: https://flower.ai/docs/framework/main/en/ref-api/flwr.server.workflow.SecAggPlusWorkflow.html
- Flower end-to-end SecAgg+ example: https://flower.ai/docs/examples/flower-secure-aggregation.html
- Flower installation and Python requirements: https://flower.ai/docs/framework/main/en/how-to-install-flower.html

This is a decision to evaluate and integrate Flower, not a claim that TensorVeil currently has secure aggregation or that the integration has been independently security-audited.

## Why this choice

1. Flower provides a documented implementation of SecAgg+ rather than requiring TensorVeil to implement masking, key sharing, and unmasking itself.
2. Its documented workflow matches TensorVeil's weighted federated averaging use case.
3. It exposes protocol parameters that can be documented and tested rather than hidden in custom code.
4. Flower provides an end-to-end example and deployment guidance, including TLS and SuperNode authentication.

## Architectural boundary

Flower will initially run as a **separate secure-federation runtime**. The current FastAPI service remains the dashboard/control-plane prototype. The existing plaintext coordinator remains a development-only path and must not be presented as the secure path.

Initial integration shape:

- A TensorVeil secure-runtime package owns Flower ServerApp/ClientApp definitions and the SecAgg+ workflow.
- Client-side training stays at the participating node; only protocol messages travel through Flower's secure workflow.
- The server obtains the aggregate model parameters exposed by the Flower workflow.
- A narrow adapter may later publish approved aggregate metadata and completed model versions to TensorVeil's dashboard.
- The adapter must never forward per-client plaintext updates, individual sample counts, masks, key shares, or secret material to FastAPI, SQLite, logs, or dashboard responses.
- Secure rounds fail closed. A secure-round failure must not fall back to the plaintext coordinator.

Do not force the current `NodeClient` REST protocol to impersonate Flower messages. The existing SDK and Flower runtime are separate transports until a deliberately designed and tested integration exists.

## Compatibility and dependency policy

- The repository currently runs on Python 3.14.2.
- Flower's current documentation states a minimum Python version, but that alone does not prove every Flower dependency, simulation extra, or SecAgg+ workflow is compatible with this repository's Python 3.14 environment.
- Do not add Flower to the core dependency list yet.
- First test Flower in an isolated virtual environment or a separate Codespace branch, record the exact installed version, verify imports, and run the official SecAgg+ example.
- If successful, add Flower as an optional extra or isolate it in a dedicated secure-runtime package. Keep the dashboard's core install lightweight.
- Pin a tested version range and add a reproducible lock file before integration.

## Security and correctness review gates

Before the feature can be called a TensorVeil secure-aggregation implementation:

1. Pin and record the exact Flower release and source revision.
2. Review the SecAgg+ protocol assumptions, threat model, dropout/reconstruction behavior, and parameter choices against the upstream documentation and source.
3. Confirm TLS and node authentication for deployed communications; do not confuse transport authentication with update confidentiality.
4. Verify that individual plaintext updates and per-client weights are not exposed to the server-side application, persistence layer, logs, metrics, or error traces.
5. Test successful aggregation against a plaintext reference using synthetic vectors, including quantization error bounds.
6. Test participant dropout, insufficient shares, timeouts, malformed messages, duplicate/replayed round messages, and aborted rounds using the supported Flower workflow.
7. Confirm secure failure never triggers plaintext fallback.
8. Conduct an independent security review before any production privacy claim.

Flower's documented SecAgg+ parameters explicitly trade off dropout tolerance, reconstruction threshold, computation, and quantization precision. TensorVeil must choose and justify these values for a defined deployment; defaults are not a security policy.

## Consequences

### Positive

- TensorVeil can build on an established protocol implementation.
- The existing FastAPI dashboard and REST SDK can continue evolving independently.
- The secure runtime can be tested and deployed separately before dashboard integration.

### Costs and limitations

- The first secure runtime will use Flower's application and deployment architecture rather than being a drop-in replacement for the current REST endpoints.
- Additional runtime dependencies and operational components are required.
- Secure aggregation does not itself provide differential privacy, prevent inference from final aggregates, prevent model poisoning, or guarantee regulatory compliance.
- Protocol configuration, participant identity, TLS, logging, persistence, and operational controls still require careful review.

## Implementation sequence

1. [x] Evaluate candidate and record this architecture decision.
2. [ ] Create an isolated Flower compatibility environment and record the tested version.
3. [ ] Run the upstream SecAgg+ example unchanged with synthetic data.
4. [ ] Build a minimal TensorVeil Flower ServerApp and ClientApp using synthetic local updates.
5. [ ] Add automated integration tests and verify aggregate correctness and dropout behavior.
6. [ ] Add a narrow dashboard adapter for aggregate-only results.
7. [ ] Review deployment security and obtain independent review before production claims.

**Current status:** Flower SecAgg+ is selected for evaluation. No Flower dependency, Flower runtime, or cryptographic secure-aggregation path has been added to TensorVeil yet.
