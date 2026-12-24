#!/usr/bin/env bash
set -euo pipefail

# Required environment:
#   API_BASE=https://api.example.com
#   QUEUE_POLLER_TOKEN=<shared token>
# Optional:
#   POLLER_RUNS_DIR=/blue/<group>/<user>/nicherunner/runs

API_BASE="${API_BASE:-}"
QUEUE_POLLER_TOKEN="${QUEUE_POLLER_TOKEN:-}"
POLLER_RUNS_DIR="${POLLER_RUNS_DIR:-/blue/kejun.huang/vasco.hinostroza/nicherunner/runs}"
LOG_TAIL_LINES="${LOG_TAIL_LINES:-200}"
POLLER_API_RETRIES="${POLLER_API_RETRIES:-4}"
POLLER_RETRY_DELAY_SECONDS="${POLLER_RETRY_DELAY_SECONDS:-3}"
POLLER_SYNC_ENABLED="${POLLER_SYNC_ENABLED:-true}"
POLLER_SYNC_MAX_FILE_MB="${POLLER_SYNC_MAX_FILE_MB:-50}"
POLLER_SYNC_MAX_FILES="${POLLER_SYNC_MAX_FILES:-128}"

if [[ -z "$API_BASE" || -z "$QUEUE_POLLER_TOKEN" ]]; then
  echo "API_BASE and QUEUE_POLLER_TOKEN are required." >&2
  exit 2
fi

tmpdir="$(mktemp -d)"
cleanup() { rm -rf "$tmpdir"; }
trap cleanup EXIT

# Pass the token to curl through a header file (mode 600 inside a private mktemp dir) rather than
# on the command line, where other users on a shared login node can read it with ps.
auth_header="$tmpdir/auth_header"
( umask 077; printf 'X-Queue-Token: %s\n' "$QUEUE_POLLER_TOKEN" > "$auth_header" )

curl_retry() {
  curl --retry "$POLLER_API_RETRIES" \
    --retry-delay "$POLLER_RETRY_DELAY_SECONDS" \
    --retry-connrefused \
    --connect-timeout 15 \
    --max-time 120 \
    "$@"
}

# Claim one queued run, materialize it and submit it. Runs in a subshell with `set -e` so a failure
# stops the claim step without skipping the status sync below.
claim_and_submit() {
claim_json="$tmpdir/claim.json"
curl_retry -fsS -X POST \
  -H "@$auth_header" \
  "$API_BASE/queue/claim" > "$claim_json"

job_json="$(python3 - <<'PY' "$claim_json"
import json, sys
data=json.load(open(sys.argv[1], encoding="utf-8"))
if not data.get("ok", True):
    raise SystemExit(data.get("error") or "queue claim failed")
job=data.get("job")
print(json.dumps(job) if job else "null")
PY
)"

if [[ "$job_json" == "null" ]]; then
  # No queued job right now.
  return 0
fi

run_id="$(python3 - <<'PY' "$job_json"
import json, sys
print(json.loads(sys.argv[1])["run_id"])
PY
)"
run_name="$(python3 - <<'PY' "$job_json"
import json, sys
print(json.loads(sys.argv[1])["run_name"])
PY
)"
claim_id="$(python3 - <<'PY' "$job_json"
import json, sys
print(json.loads(sys.argv[1])["claim_id"])
PY
)"
bundle_url="$(python3 - <<'PY' "$job_json"
import json, sys
print(json.loads(sys.argv[1])["bundle_url"])
PY
)"

# The API builds bundle_url from the origin it sees, which is http:// behind a TLS-terminating proxy.
# Use the configured API_BASE origin with the bundle path instead.
bundle_url="${API_BASE%/}/${bundle_url#*://*/}"

target_dir="$POLLER_RUNS_DIR/$run_name"
mkdir -p "$target_dir"

bundle_path="$tmpdir/run_bundle.tar.gz"
curl_retry -fsS \
  -H "@$auth_header" \
  "$bundle_url" -o "$bundle_path"
tar -xzf "$bundle_path" -C "$target_dir"
chmod +x "$target_dir/run.sh" "$target_dir/submit.sh" || true

# SLURM does not create the directories for --output/--error; a missing one fails the job at start.
grep -E '^#SBATCH --(output|error)=' "$target_dir/submit.sh" | sed -E 's/^#SBATCH --(output|error)=//' \
  | while IFS= read -r log_path; do mkdir -p "$(dirname "$log_path")"; done

submit_out="$tmpdir/sbatch.out"
# sbatch exports this environment into the job by default; keep the API token out of it.
if ! env -u QUEUE_POLLER_TOKEN sbatch "$target_dir/submit.sh" > "$submit_out" 2>&1; then
  err_msg="$(tr '\n' ' ' < "$submit_out" | sed 's/"/\\"/g')"
  curl_retry -fsS -X POST \
    -H "@$auth_header" \
    -F "run_id=$run_id" \
    -F "status=error" \
    -F "message=Poller submission failed: $err_msg" \
    "$API_BASE/queue/report-status" >/dev/null
  return 1
fi

job_id="$(python3 - <<'PY' "$submit_out"
import re, sys
text=open(sys.argv[1], encoding="utf-8").read()
m=re.search(r"Submitted batch job (\d+)", text)
print(m.group(1) if m else "")
PY
)"

if [[ -z "$job_id" ]]; then
  out_msg="$(tr '\n' ' ' < "$submit_out" | sed 's/"/\\"/g')"
  curl_retry -fsS -X POST \
    -H "@$auth_header" \
    -F "run_id=$run_id" \
    -F "status=error" \
    -F "message=Poller could not parse sbatch job id: $out_msg" \
    "$API_BASE/queue/report-status" >/dev/null
  return 1
fi

curl_retry -fsS -X POST \
  -H "@$auth_header" \
  -F "run_id=$run_id" \
  -F "claim_id=$claim_id" \
  -F "slurm_job_id=$job_id" \
  -F "message=Submitted by HPG poller" \
  "$API_BASE/queue/report-submission" >/dev/null
}

set +e
( set -e; claim_and_submit )
claim_rc=$?
set -e

# Lightweight status sync for active jobs. Runs on every invocation, including when nothing was claimed.
active_json="$tmpdir/active.json"
curl_retry -fsS -H "@$auth_header" "$API_BASE/queue/active" > "$active_json"
POLLER_AUTH_HEADER_FILE="$auth_header" python3 - <<'PY' "$active_json" "$API_BASE" "" "$POLLER_RUNS_DIR" "$LOG_TAIL_LINES" "$POLLER_API_RETRIES" "$POLLER_RETRY_DELAY_SECONDS" "$POLLER_SYNC_ENABLED" "$POLLER_SYNC_MAX_FILE_MB" "$POLLER_SYNC_MAX_FILES"
from collections import deque
from pathlib import Path
import json
import subprocess
import sys
import time
import urllib.parse
import os
import urllib.request
from typing import Optional

active = json.load(open(sys.argv[1], encoding="utf-8")).get("items", [])
api_base = sys.argv[2].rstrip("/")
# The token comes from the header file, not argv, so it never appears in ps output.
auth_header_file = os.environ["POLLER_AUTH_HEADER_FILE"]
token = open(auth_header_file, encoding="utf-8").read().split(":", 1)[1].strip()
runs_dir = Path(sys.argv[4])
log_tail_lines = max(1, int(sys.argv[5]))
api_retries = max(1, int(sys.argv[6]))
retry_delay = max(1, int(sys.argv[7]))
sync_enabled = sys.argv[8].strip().lower() == "true"
sync_max_file_bytes = max(1, int(float(sys.argv[9]) * 1024 * 1024))
sync_max_files = max(1, int(sys.argv[10]))


def map_state(state: str) -> str:
    # Keep in sync with apps/api/app/worker.py:map_slurm_state. sacct reports e.g. "CANCELLED by 123".
    parts = (state or "").strip().upper().split()
    s = parts[0].rstrip("+") if parts else ""
    if s in {"PENDING", "CONFIGURING", "REQUEUED", "RESIZING", "SUSPENDED"}:
        return "queued"
    if s in {"RUNNING", "COMPLETING", "STAGE_OUT"}:
        return "running"
    if s == "COMPLETED":
        return "succeeded"
    if s in {"CANCELLED", "REVOKED"}:
        return "canceled"
    if s in {"FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}:
        return "failed"
    return "unknown"


def get_info(job_id: str):
    sacct = subprocess.run(
        [
            "sacct",
            "-j",
            job_id,
            "--format=JobID,State,ExitCode,Elapsed,Reason,Submit,Start,End",
            "-n",
            "-P",
        ],
        capture_output=True,
        text=True,
    )
    if sacct.returncode == 0 and sacct.stdout.strip():
        line = None
        for row in sacct.stdout.splitlines():
            parts = row.split("|")
            if len(parts) >= 8 and parts[0].strip() == job_id:
                line = parts
                break
        if line is None:
            row = sacct.stdout.splitlines()[0]
            line = row.split("|")
        if len(line) >= 8:
            return {
                "state": line[1].strip(),
                "reason": line[4].strip(),
                "elapsed": line[3].strip(),
                "started_at": line[6].strip(),
                "finished_at": line[7].strip(),
            }
    squeue = subprocess.run(["squeue", "-j", job_id, "-h", "-o", "%T|%r"], capture_output=True, text=True)
    if squeue.returncode == 0 and squeue.stdout.strip():
        first = squeue.stdout.splitlines()[0]
        parts = first.split("|", 1)
        return {
            "state": parts[0].strip(),
            "reason": parts[1].strip() if len(parts) > 1 else "",
            "elapsed": "",
            "started_at": "",
            "finished_at": "",
        }
    return None


def tail_lines(path: Path, max_lines: int) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return "".join(deque(handle, max_lines)).strip()


def candidate_logs_dir(run_name: str, output_dir: str) -> Optional[Path]:
    candidates_dirs = []
    if output_dir:
        candidates_dirs.append(Path(output_dir) / "logs")
    candidates_dirs.append(runs_dir / str(run_name) / "outputs" / "logs")
    candidates_dirs.append(runs_dir / str(run_name) / "output" / "logs")
    for candidate in candidates_dirs:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def collect_log_tail(run_name: str, output_dir: str) -> str:
    logs_dir = candidate_logs_dir(run_name, output_dir)
    if logs_dir is None:
        return ""

    candidates = []
    preferred = ["cell2loc_nmf.err", "cell2loc_nmf.out"]
    seen = set()
    for name in preferred:
        path = logs_dir / name
        if path.exists() and path.is_file():
            candidates.append(path)
            seen.add(path.name)

    others = sorted(logs_dir.glob("*.err")) + sorted(logs_dir.glob("*.out"))
    for path in others:
        if path.name in seen:
            continue
        candidates.append(path)
        seen.add(path.name)

    if not candidates:
        return ""

    sections = []
    for path in candidates[:2]:
        try:
            content = tail_lines(path, log_tail_lines)
        except Exception:
            continue
        if content:
            sections.append(f"== {path.name} ==\n{content}")
    if not sections:
        return ""
    message = "\n\n".join(sections)
    return message[:12000]


def collect_sync_candidates(output_dir: str):
    base = Path(output_dir)
    if not output_dir or not base.exists() or not base.is_dir():
        return [], [{"reason": "missing_output_dir", "path": output_dir}]

    allowed_prefixes = {"logs", "report", "artifacts"}
    allowed_root_suffixes = {".html", ".pdf", ".csv", ".tsv", ".parquet", ".json", ".txt", ".png", ".jpg", ".jpeg", ".svg", ".xlsx", ".xls"}
    files = []
    skipped = []

    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base).as_posix()
        parts = rel.split("/")
        include = False
        if parts[0] in allowed_prefixes:
            include = True
        elif len(parts) == 1 and path.suffix.lower() in allowed_root_suffixes:
            include = True
        if not include:
            continue
        size = path.stat().st_size
        if size > sync_max_file_bytes:
            skipped.append({"path": rel, "reason": "too_large", "size": size})
            continue
        files.append({"path": rel, "abs_path": path, "size": size})

    if len(files) > sync_max_files:
        for item in files[sync_max_files:]:
            skipped.append({"path": item["path"], "reason": "over_limit", "size": item["size"]})
        files = files[:sync_max_files]

    return files, skipped


def upload_synced_artifacts(run_id: str, run_name: str, output_dir: str, status: str):
    files, skipped = collect_sync_candidates(output_dir)
    if not files:
        return {"ok": False, "error": "No eligible artifacts found for sync.", "skipped": skipped}

    manifest = {
        "run_id": run_id,
        "run_name": run_name,
        "status": status,
        "output_dir": output_dir,
        "files": [{"path": item["path"], "size": item["size"]} for item in files],
        "skipped": skipped,
    }
    command = [
        "curl",
        "--retry",
        str(api_retries),
        "--retry-delay",
        str(retry_delay),
        "--retry-connrefused",
        "--connect-timeout",
        "15",
        "--max-time",
        "300",
        "-fsS",
        "-X",
        "POST",
        "-H",
        f"@{auth_header_file}",
        "-F",
        f"run_id={run_id}",
        "-F",
        f"manifest_json={json.dumps(manifest)}",
    ]
    for item in files:
        command.extend(["-F", f"paths={item['path']}"])
        command.extend(["-F", f"files=@{item['abs_path']};filename={Path(item['path']).name}"])
    command.append(f"{api_base}/queue/report-artifacts")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return {"ok": False, "error": (result.stderr or result.stdout or "Artifact sync failed").strip()}
    return {"ok": True, "count": len(files), "skipped": skipped}


def report_status(payload: dict):
    data = urllib.parse.urlencode(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{api_base}/queue/report-status",
        data=data,
        headers={"X-Queue-Token": token},
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=20):
                return True
        except Exception:
            if attempt == 3:
                return False
            time.sleep(2 ** attempt)
    return False


for item in active:
    run_id = item.get("run_id")
    run_name = str(item.get("run_name") or "").strip()
    job_id = str(item.get("job_id") or "").strip()
    if not run_id or not job_id:
        continue
    info = get_info(job_id)
    if not info:
        continue
    output_dir = str(item.get("output_dir") or "").strip()
    payload = {
        "run_id": str(run_id),
        "status": map_state(info.get("state", "")),
        "slurm_state": info.get("state", ""),
        "slurm_reason": info.get("reason", ""),
        "slurm_elapsed": info.get("elapsed", ""),
        "started_at": info.get("started_at", ""),
        "finished_at": info.get("finished_at", ""),
        "message": collect_log_tail(run_name, output_dir) if run_name else "",
    }
    report_status(payload)
    if sync_enabled and payload["status"] in {"succeeded", "failed", "canceled", "error"}:
        sync_result = upload_synced_artifacts(str(run_id), run_name, output_dir, payload["status"])
        if not sync_result.get("ok"):
            report_status(
                {
                    "run_id": str(run_id),
                    "status": payload["status"],
                    "message": f"Artifact sync failed: {sync_result.get('error', 'unknown error')}",
                }
            )
PY

exit "$claim_rc"
