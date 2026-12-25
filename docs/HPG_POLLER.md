# HPG Poller Mode (No SSH from API)

This mode avoids API->HPG SSH (and Duo prompts) by letting HPG submit to itself.

## Overview

1. User submits a run in the web UI.
2. API enqueues run in `run_queue`.
3. A periodic HPG poller job calls API `/queue/claim`.
4. Poller downloads prepared bundle from `/queue/bundles/{run_id}`.
5. Poller runs `sbatch submit.sh` on HPG.
6. Poller reports job id to `/queue/report-submission`.
7. Poller syncs active SLURM states to `/queue/report-status`.

## API environment

Set in API `.env`:

```bash
QUEUE_POLLER_TOKEN=<long-random-token>
QUEUE_CLAIM_LEASE_SECONDS=600
```

Use a strong token; poller endpoints authenticate only with `X-Queue-Token`.

## HPG poller script

Use `scripts/hpg_queue_poller.sh` on HPG.

Required env on HPG:

```bash
export API_BASE="https://api.yourdomain.com"
export QUEUE_POLLER_TOKEN="<same-token-as-api>"
export POLLER_RUNS_DIR="/blue/<group>/<user>/nicherunner/runs"
```

Manual test:

```bash
bash scripts/hpg_queue_poller.sh
```

## scrontab example

Run every 5 minutes:

```bash
*/5 * * * * bash /blue/<group>/<user>/nicherunner/scripts/hpg_queue_poller.sh
```

Adjust path to where the script lives on HPG.

## Notes

- Poller endpoints:
  - `POST /queue/claim`
  - `GET /queue/bundles/{run_id}?claim_id=<claim_id>`
  - `POST /queue/report-submission`
  - `GET /queue/active`
  - `POST /queue/report-status`
- Claims use leases (`QUEUE_CLAIM_LEASE_SECONDS`) to recover from crashed pollers.
