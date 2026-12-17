# AISX PersonalizeIQ v1.0.0
Enterprise Predictive Personalization & Recommendation Intelligence Platform

A production-oriented, single-organization reference implementation of traditional applied ML for recommendation, ranking, CTR and click-through conversion prediction. No LLM is required. The platform is locally tested, not certified for processing real consumer data. Distributed processing, external feature stores, SSO, managed serving, commercial integrations and independent security review remain acceptance requirements.

## Quick start (Windows PowerShell or VS Code)
From the extracted PersonalizeIQ folder, use Python 3.13 (verified on 3.13.5):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/init_env.py --demo
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --env-file .env --no-access-log
```

In a second terminal with the same virtual environment activated, run `python scripts/demo.py`. It requires a new empty database and `PERSONALIZEIQ_DEMO=true`. The script ingests 60 synthetic items, 10,000 impressions for 80 artificial users, trains two versions, promotes both and restores the first, starts an A/B experiment, obtains 400 recommendations and submits simulated display/click/conversion feedback. It prints a JSON report. Open http://127.0.0.1:8000 and paste the viewer token from `.env` into the password field. API docs: http://127.0.0.1:8000/docs. Use an admin token only for privileged controls. Never distribute `.env`, the database, or consumer identifiers.

Linux/macOS: activate with `source .venv/bin/activate`. Use `python3` if your `python` is not Python 3.13. CPU PyTorch wheels depend on platform availability; verify platform compatibility. The local code was tested against preinstalled direct dependencies; a fresh network dependency installation and Docker build were not tested.

## Docker (local, not internet-facing)
Generate `.env` using `python scripts/init_env.py --demo` (never overwrite an existing key). Run `docker compose up -d --build`; `docker compose logs -f`; `docker compose ps`. The service binds to loopback, runs as a non-root user with read-only root filesystem and a named database volume. Use a host venv to run the demo and training scripts. `docker compose down` stops the service without deleting the volume. Do NOT use `down -v` unless intentionally deleting the entire data store. Docker runtime was not available for verification.

## Architecture and lifecycle
See `docs/architecture.md` and the PDF manual. SQLite stores catalog, consented labeled impressions, pseudonymous IDs, versioned model/feature artifacts, experiments, feedback and audit records. Each model bundle stores SVD representations, trained two-tower vectors, category profiles, learned pairwise ranker, click and conditional conversion logistic models, feature metadata and chronological cutoffs. No raw user IDs or embeddings are exposed by dashboard/MCP.

Training splits globally by distinct timestamps: earliest 40% fit features and embeddings; next 25% fit supervised ranker/CTR/conversion; next 15% validation; final 20% test. No future outcome labels enter earlier-stage representations. Catalog category data is treated as known at the beginning of the observation window. Test ranking compares top 10 results across the full catalog against unique held-out clicked items per user, including repeat items. Unobserved items are not confirmed negatives; exposure bias remains. Ranking uses web context in offline evaluation. Impression-level classification uses each event's channel. The hybrid weights are fixed, not tuned on the test set. Promotion requires hybrid validation NDCG@10 at least the popularity baseline and defined AUC for both prediction targets. Admin promotion is separate from training. Stop an active experiment before promoting or rolling back. Retrain to include new catalog items and fresher events.

## API contract
All `/api/*` routes require `Authorization: Bearer <token>`. Four distinct server-held tokens (admin, trainer, serving, viewer). Roles are shared service credentials rather than individual enterprise identities. `GET /health` is liveness; `GET /ready` checks the database/key, not model availability. `GET /docs` provides interactive API schemas. Requests with bodies are limited to 4 MiB. Use opaque IDs, never emails, phone numbers, names or sensitive attributes.

| Route | Roles | Purpose |
|---|---|---|
| POST /api/catalog | admin, trainer | Register immutable item IDs/categories |
| POST /api/events | admin, trainer | Atomic batch of up to 5,000 matured labeled impressions |
| POST /api/train | admin, trainer | Train candidate; request blocks while local training runs |
| GET /api/models | admin, trainer, viewer | Registry and metrics |
| POST /api/models/{id}/promote | admin | Promote validation-passing model / roll back to prior approved model |
| POST /api/experiments | admin | Start experiment on two approved versions |
| GET /api/experiments | admin, trainer, viewer | Experiment inventory |
| POST /api/experiments/{id}/stop | admin | End routing experiment |
| POST /api/recommend | admin, serving | Get ordered recommendations (k=1..50) |
| POST /api/batch | admin, serving | Up to 50 requests, atomic |
| POST /api/feedback | admin, serving | Confirm actual display and click/conversion outcome |
| POST /api/privacy/delete | admin | Revoke consent, delete user rows, invalidate all models |
| GET /api/features | admin, trainer, viewer | Feature metadata and suppressed aggregate segments |
| GET /api/dashboard | admin, trainer, viewer | Offline and observed serving metrics |
| GET /api/audit/verify | admin | Verify local audit chain |

Catalog example:
```json
{"items":[{"id":"item_101","category":"books"}]}
```
Event example (timestamp must be timezone-aware and past; use a stable event ID; conversion requires click):
```json
{"events":[{"event_id":"evt_001","user_id":"opaque_001","item_id":"item_101","timestamp":"2025-01-01T12:00:00Z","channel":"web","clicked":true,"converted":false,"consent":true}]}
```
Serving example:
```json
{"user_id":"opaque_001","channel":"web","k":5,"consent":true}
```
Use returned request_id and item_id to confirm actual display via `/api/feedback`:
```json
{"request_id":"<returned 32-character hexadecimal ID>","item_id":"item_101","displayed":true,"clicked":true,"converted":false}
```
Feedback updates are monotonic/idempotent for a request-item pair; correcting false positives requires an audited remediation/rebuild outside this interface. Serving is not an impression; only display confirmation contributes to CTR and conversion denominators. Feedback is intentionally not silently added to training data: build an upstream mature-label ETL after attribution windows close and re-ingest deduplicated events. No messaging or ads are sent by this application.

## Model operations
`python scripts/train.py --seed 42` submits a candidate with the trainer token. Inspect `/api/models`, compare validation metrics, review data and intended use, then promote via dashboard or API with admin token. Roll back by stopping active experiments and promoting a previously approved version. A/B assignment is a stable hash of experiment ID plus pseudonymous user ID; each arm references an approved version. Observed arm rates and uplift are descriptive, not proof of causality; pre-register metrics, sample-size, duration, guardrails, clustered analysis and stopping rules before a real experiment.

## Verification and results
`python -m pytest -q` -> 28 passing tests. Actual HTTP demo report: `docs/synthetic_benchmark.json`. Held-out hybrid Recall@10 0.7381, NDCG@10 0.5341, precision@10 0.2838, coverage 1.000. Popularity baseline NDCG@10 0.1211. CTR AUC 0.8749; click-through conversion AUC 0.9132. Synthetic user preferences are intentionally learnable; these are not commercial model results. The demo recorded 80 requests, 400 displayed items and simulated clicks/conversions. A/B arms are not statistically powered; a high prediction-shift alert is expected because selected recommendations differ from random historical exposure. Scoring-only p95 excludes HTTP/DB writes and is not a service-level benchmark. Dashboard assets and API were tested and JavaScript syntax checked; headless browser navigation was blocked by the environment's administrator policy, so visual rendering was not verified. Docker, cloud, MCP and remote CI were not run.

## Privacy, security and production acceptance
Only ingest lawfully collected, purpose-limited, consented opaque identifiers and non-sensitive catalog categories. HMAC pseudonymization is not anonymization or differential privacy. Do not use for credit, insurance, hiring, healthcare eligibility or sensitive targeting. The application does not enforce source-side consent proof, data retention schedules or per-user identities; enforce those in the integration layer. Never expose serving/training credentials to a browser or consumer; call from a trusted backend. Viewer dashboard credentials are trusted operator credentials. Restrict network access and terminate TLS at a hardened gateway; apply per-client rate limits, request timeouts, centralized secret storage, least-privilege identity and audit export. SQLite and backup artifacts contain pseudonymous personal data; encrypt volumes and backups. HMAC integrity prevents undetected modification by a database-only attacker without the secret; never load externally supplied joblib/pickle artifacts. Local audit chain detects unsophisticated changes, not a privileged rewrite. Configure OS file permissions, monitoring, and off-host immutable audit.

Consent deletion: `/api/privacy/delete` permanently blocks the opaque identity, deletes its training and serving rows, and invalidates all models/feature snapshots and experiments. Other users cannot receive recommendations until retraining and promotion. Keep the original HMAC key: accidental key change is rejected. Old backups/WAL, exports, caches and upstream copies require separate purge/retention handling. Restore only after replaying all subsequent revocation requests from a protected authoritative ledger; do not resurrect deleted records. SQLite secure_delete does not guarantee physical erasure on all filesystems. `python scripts/backup.py backups/personalize.db` makes a consistent SQLite backup, refuses overwrite. Encrypt and validate restoration in isolation.

## Production scaling and handoff
Local caps: 100k events, 2k catalog items, users x items x 4 <= 2m for dense feature/cache safety; single database writer and synchronous training. For real traffic replace the bounded SQLite/batch layer with managed PostgreSQL/object storage, partitioned Spark/Beam jobs, point-in-time feature store, distributed training and ANN vector search; make serving stateless with atomic version publication and bounded model cache. Add identity provider integration, purpose/consent authorization, retention jobs, monitoring, queue-based training, signed artifacts and external registry, data contracts, load and failover tests, threat model, security review and client acceptance. No cloud deployment or commercial customer use is claimed. Shared AISX Core integration is planned through authenticated service contracts; optional MCP `python -m app.mcp_gateway` exposes read-only aggregate tools after installing requirements-mcp.txt and providing the viewer token in its environment. MCP runtime is untested.

## GitHub publication
Create an empty private repository named `AISX-PersonalizeIQ`; inspect `git status` and verify `.env`, DB, backups and model artifacts are ignored. `git init`; `git add .`; `git commit -m "Initial PersonalizeIQ release"`; `git branch -M main`; `git remote add origin YOUR_URL`; `git push -u origin main`. Do not push real data, credentials or customer files. No public cloud or repository was created by this delivery.
