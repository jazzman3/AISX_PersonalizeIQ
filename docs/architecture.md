# AISX PersonalizeIQ architecture and design decisions

```mermaid
flowchart TD
  A[Trusted business backend: consented events and catalog] --> B[FastAPI validation and HMAC pseudonymization]
  B --> C[(SQLite events and catalog)]
  C --> D[Chronological batch training]
  D --> E[Prefix feature snapshots, SVD and PyTorch two towers]
  E --> F[Pairwise ranker, CTR, conditional conversion]
  F --> G[Validation and held-out test evaluation]
  G --> H[(HMAC integrity checked registry)]
  H --> I[Admin promotion or rollback]
  I --> J[Serving API and sticky A/B assignment]
  J --> K[Actual display confirmation and feedback]
  K --> L[(Serving event and experiment store)]
  H --> M[Dashboard and read-only MCP adapter]
  L --> M
  N[Consent withdrawal] --> C
  N --> H
  N --> L
  O[External consent, identity, TLS, monitoring: required for live use] -.-> B
```

## Data path
Catalog has immutable opaque ID and category only. Events require stable event IDs, timestamps and channel, click and click-through conversion labels. Input user IDs are HMACed before storage. Timestamp-ordered prefix fit computes smoothed item click rate, user click rate, log counts, category affinity, SVD embeddings and two-tower neural embeddings. Supervised fit uses only prefix features and later impression labels. User-specific pairwise rank training learns from clicked and nonclicked impressions in the same channel. CTR is logistic; conversion is `P(click) * P(conversion | click)`, so it is bounded by CTR. Hybrid score = .15 normalized popularity + .15 content + .15 SVD + .25 two-tower + .30 pairwise score. For new users, popularity and item bias provide fallback. New catalog items require retraining.

## Operations and boundaries
Single organization per deployment; SQLite uses WAL and serialized writes. Training and serving use consistent transactions, not a distributed job queue. Feature snapshot and model are a single authenticated serialized artifact. Models are loaded only from a trusted local registry. Audit is hash chained and requires off-host anchoring for privileged-tamper resistance. The browser dashboard uses bearer token in memory, no third-party frontend dependencies. Four roles separate administration, training, serving and aggregate analysis. No raw user embedding export. Deletion invalidates every model and disables personalization until retraining. Stop experiments before model promotion. This release is a reference deployment, not a managed SaaS or a guarantee of privacy compliance.

## Integration roadmap
Spark/object storage for distributed event ETL; online point-in-time feature store and model registry; FAISS/HNSW or managed ANN for candidates; stateless inference with managed database; OIDC and service identities, TLS, encryption, rate limits and consent ledger; cloud deployment to AWS/Azure; independent privacy/security acceptance. Use signed API contracts to share non-identifying governance telemetry with TransformIQ, EquityIQ or GovernIQ. Optional MCP server is read-only and requires external runtime validation. No live integrations with other AISX repositories are claimed.
