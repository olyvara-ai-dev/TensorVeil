# TensorVeil Secure Aggregation: Design Proposal

**Status:** design only; no secure-aggregation code is implemented by this document.  
**Scope:** a staged path from the current FedAvg coordinator to an auditable secure-aggregation prototype.

## 1. Current system and security boundary

The current coordinator implements sample-count-weighted FedAvg. Each node sends its plaintext model vector and `num_examples` to `POST /api/nodes/update`. The coordinator stores each submitted vector in its pending state and in SQLite until the round completes. The shared bearer token authenticates access to the development API, but it does not give each node a distinct cryptographic identity.

Therefore, the current system provides federated orchestration, not update confidentiality. SQLite persistence is not encryption. Do not submit real personal, clinical, or otherwise sensitive data or model updates.

## 2. Goal

For a fixed set of participating nodes in a round, the coordinator should learn only the aggregate needed for training (and explicitly approved aggregate metadata), not each node's individual update.

For sample-weighted FedAvg, each node can locally form a weighted vector:

`v_i = n_i * w_i`

The intended result is:

`w_global = sum(v_i) / sum(n_i)`

A protocol must ensure the coordinator obtains the aggregate numerator and the approved denominator without receiving any unmasked `v_i`. Whether individual sample counts are disclosed is a separate privacy decision; the initial design should treat counts as sensitive and expose only the total if the protocol supports it.

## 3. Threat model to settle before implementation

### Protect against

- An honest-but-curious coordinator inspecting individual client updates.
- Network observers, provided production transport uses correctly configured TLS.
- Accidental disclosure through logs, exceptions, API responses, and persisted pending-round state.
- Replay or cross-round submission of previously captured protocol messages.

### Explicitly out of scope for the first prototype

- A malicious coordinator colluding with clients.
- Arbitrary malicious clients submitting crafted updates or poisoning the global model.
- Dropout recovery during a round.
- Side-channel resistance and traffic-analysis resistance.
- Differential privacy and protection against inference from the final aggregate.
- Production identity, key lifecycle, compliance, and multi-organization deployment.

These exclusions must remain visible in documentation. Secure aggregation does not by itself prevent model poisoning, inference from aggregates, or leakage through repeated small cohorts.

## 4. Proposed staged architecture

### Stage A — protocol-independent interfaces

Separate the existing plaintext FedAvg path from a new secure-round path. Define typed messages and a round state machine before adding cryptography:

1. **Setup:** coordinator creates a round ID, protocol version, fixed participant roster, parameter dimension, and policy limits.
2. **Key agreement:** each participant establishes authenticated, per-round pairwise secrets with the other participants using a reviewed protocol and unique node credentials.
3. **Masking:** each participant clips/validates its local update according to the agreed policy, weights it locally, and applies pairwise masks. Pairwise masks must cancel in the sum.
4. **Submission:** coordinator accepts only correctly bound, authenticated messages for the active round. It stores masked payloads, not plaintext updates.
5. **Aggregation:** coordinator sums masked payloads and obtains only the approved aggregate and denominator.
6. **Completion/abort:** all state is finalized or securely discarded. A failed round must not silently fall back to plaintext aggregation.

The first real protocol version should require all roster members to participate. Do not add dropout recovery until the full-participation protocol is reviewed and tested. Dropout recovery introduces additional secret-sharing and collusion-threshold assumptions.

### Stage B — test-only simulator (implemented; not cryptographic)

The isolated module `tensorveil.secure_aggregation_simulator` demonstrates pairwise mask cancellation with caller-supplied deterministic masks. Each simulated client returns a weighted masked vector without its individual sample count; the aggregation function receives the masked submissions and an approved total count. The module is not connected to the web API or coordinator. It has no key agreement, cryptographic randomness, authentication, dropout recovery, or malicious-client defenses. It is explicitly insecure test machinery and must never be used to protect real updates or advertised as privacy. Its tests cover cancellation, weighted-average equivalence, invalid participants, duplicate submissions, incomplete rounds, malformed masks, and non-finite values.

### Stage C — reviewed cryptographic implementation

Do not invent a production key-exchange, pseudorandom mask generator, signature, or secret-sharing construction. Select an established secure-aggregation protocol and a maintained, reviewed implementation. Record the protocol version, security assumptions, supported dropout behavior, collusion threshold, key lifecycle, and independent review status before integrating it.

## 5. Required coordinator changes

The current `Coordinator.submit` accepts plaintext `weights` and stores them in `SubmittedUpdate`. The secure path must be separate and must not call that plaintext method.

Before a secure round is enabled:

- Give every node a distinct credential and bind authenticated identity to `client_id`; a single shared bearer token is insufficient.
- Freeze the participant roster and protocol parameters for each round.
- Bind every message to the round ID, protocol version, participant roster, and parameter dimension.
- Reject duplicate, stale, out-of-roster, malformed, non-finite, and oversized messages.
- Persist only the minimum protocol state required; protect secrets and erase ephemeral key material after completion or abort.
- Ensure logs and API responses never include masks, secrets, or individual plaintext updates.
- Make aborts explicit and prevent automatic plaintext fallback.
- Add bounded retention and a documented cleanup policy for completed and aborted round state.

The existing plaintext endpoint should remain clearly marked as development-only until a migration decision is made.

## 6. Test and acceptance plan

A secure-aggregation milestone is not complete merely because the final average is numerically correct.

### Simulator tests

- Pairwise masks cancel for a complete participant roster.
- The aggregate matches plaintext FedAvg on synthetic vectors.
- No individual unmasked vector is present in coordinator-visible simulator state.
- Wrong-round, duplicate, unknown-participant, malformed-dimension, non-finite, and oversized messages are rejected.
- Incomplete rounds abort cleanly and cannot be mistaken for successful aggregation.
- State transitions are deterministic and restart behavior is defined.

### Cryptographic integration tests

- Use protocol test vectors and independent interoperability tests from the selected implementation.
- Verify authentication, transcript/round binding, replay rejection, and key erasure behavior.
- Test the documented collusion and dropout assumptions.
- Conduct independent security review before any production privacy claim.

### Release gate

Do not set `secure_aggregation: true` in the dashboard until the reviewed cryptographic path is integrated, the threat model is documented, the relevant tests pass, and the limitations are accurately disclosed.

## 7. Non-goals and adjacent controls

- **Differential privacy** is a separate layer. It may be needed to limit information exposed by the final aggregate, with a documented privacy accountant and budget.
- **Robust aggregation** is separate from confidentiality and may be needed to mitigate malicious updates.
- **Encryption at rest**, TLS, per-node identity, authorization, rate limiting, backups, and operational monitoring are separate deployment controls.
- Secure aggregation does not make the whole system anonymous or automatically compliant with any law or regulation.

## 8. Immediate implementation order

1. [x] Correct the README's outdated security/persistence description and link this design.
2. [ ] Add a protocol-neutral secure-round state model without changing the existing FedAvg path.
3. [x] Add the isolated test-only mask-cancellation simulator.
4. [ ] Extend simulator tests with explicit round-abort state behavior.
5. [ ] Select a reviewed cryptographic protocol and implementation before building a real secure path.

**Current status:** a test-only algebra simulator exists, but no secure-aggregation protocol is implemented or enabled. The running TensorVeil coordinator still receives and persists plaintext individual model updates.


## 9. Secure-round lifecycle model (implemented; protocol-neutral)

The separate module `tensorveil.secure_round` now provides a small lifecycle state model. It freezes a participant roster, round ID, protocol version, and parameter dimension; records participant submission receipts; marks the round complete only when every roster member has submitted; and supports explicit aborts while rejecting changes to terminal rounds.

The model intentionally accepts submission metadata only. It does not accept or store payloads, authenticate participants, validate cryptographic messages, aggregate updates, or persist state. A future protocol adapter must perform authentication and cryptographic verification before recording a receipt. The model is process-local and is not wired into the web API or existing FedAvg coordinator.

Tests cover valid completion, fixed-roster behavior, metadata mismatches, duplicate and unknown participants, abort behavior, terminal-state enforcement, and invalid configuration.


## 10. Protocol-neutral message contracts (implemented; not cryptographic)

The module `tensorveil.secure_protocol` now defines:

- `SecureRoundConfig`: an immutable round configuration with a sorted, fixed roster, protocol version, model parameter count, and deterministic SHA-256 transcript digest.
- `MaskedUpdateEnvelope`: an immutable message envelope bound to the round ID, protocol version, participant ID, transcript digest, and an opaque message ID. It validates vector shape and finite numeric values and can validate its public metadata against a round configuration.
- Explicit resource bounds for roster size and parameter count.

The transcript digest provides deterministic metadata binding only. It is public and is **not** a signature, MAC, sender authentication mechanism, replay defense, key exchange, or proof that the vector is actually masked. The message ID is an opaque identifier; replay tracking must be implemented by a future protocol adapter and round store. The envelope currently holds its vector in process memory and does not encrypt or persist it.

These contracts are not connected to the web API or plaintext coordinator. No real secure aggregation is implemented or enabled. A reviewed protocol adapter remains a prerequisite before these envelopes can be accepted from network clients.
