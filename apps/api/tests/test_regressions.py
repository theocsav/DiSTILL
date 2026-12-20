"""Regression tests for queue, run-name, auth, upload-cleanup and runner fixes (Dec 2026 audit)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_runs import create_client

REPO_ROOT = Path(__file__).resolve().parents[3]
POLLER_TOKEN = "poller-token"


def _login(client) -> dict:
    login = client.post("/auth/login", json={"username": "test-user", "password": "test-pass"})
    assert login.status_code == 200
    return {"X-CSRF-Token": login.json()["csrf_token"]}


def _payload(tmp_path: Path, name: str, **config) -> dict:
    return {
        "run_name": name,
        "queue": True,
        "submit": True,
        "config": {
            "output_dir": str(tmp_path / "runs" / name / "outputs"),
            "cosmx_h5ad_path": str(tmp_path / "data.h5ad"),
            "reference_h5ad_path": str(tmp_path / "ref.h5ad"),
            "cell_metadata_path": str(tmp_path / "meta.csv"),
            "n_components": 4,
            **config,
        },
    }


def _queue_client(tmp_path: Path):
    return create_client(tmp_path, extra_env={"QUEUE_POLLER_TOKEN": POLLER_TOKEN})


@pytest.mark.parametrize("bad_name", ["../escape", "my run", ".", "-leading-dash", "a/b", "x" * 200])
def test_run_name_is_validated(tmp_path: Path, bad_name: str) -> None:
    client = create_client(tmp_path)
    with client:
        headers = _login(client)
        resp = client.post("/runs", json=_payload(tmp_path, bad_name), headers=headers)
        assert resp.status_code == 422


def test_duplicate_run_name_is_rejected(tmp_path: Path) -> None:
    client = create_client(tmp_path)
    with client:
        headers = _login(client)
        assert client.post("/runs", json=_payload(tmp_path, "dup"), headers=headers).status_code == 200
        second = client.post("/runs", json=_payload(tmp_path, "dup"), headers=headers)
        assert second.status_code == 409
        assert "already exists" in second.json()["detail"]


def test_canceled_queued_run_is_never_claimed(tmp_path: Path) -> None:
    client = _queue_client(tmp_path)
    with client:
        headers = _login(client)
        run_id = client.post("/runs", json=_payload(tmp_path, "cancel-me"), headers=headers).json()["id"]

        cancel = client.post(f"/runs/{run_id}/cancel", headers=headers)
        assert cancel.status_code == 200
        assert client.get(f"/runs/{run_id}").json()["status"] == "canceled"

        claim = client.post("/queue/claim", headers={"X-Queue-Token": POLLER_TOKEN})
        assert claim.status_code == 200
        assert claim.json()["job"] is None
        assert client.get(f"/runs/{run_id}").json()["status"] == "canceled"

        again = client.post(f"/runs/{run_id}/cancel", headers=headers)
        assert again.status_code == 409


def test_late_poller_report_does_not_reopen_finished_run(tmp_path: Path) -> None:
    client = _queue_client(tmp_path)
    with client:
        headers = _login(client)
        run_id = client.post("/runs", json=_payload(tmp_path, "late-report"), headers=headers).json()["id"]
        client.post(f"/runs/{run_id}/cancel", headers=headers)

        report = client.post(
            "/queue/report-status",
            data={"run_id": run_id, "status": "running"},
            headers={"X-Queue-Token": POLLER_TOKEN},
        )
        assert report.status_code == 200
        assert report.json().get("ignored") is True
        assert client.get(f"/runs/{run_id}").json()["status"] == "canceled"


def test_cancel_with_unreachable_scheduler_reports_conflict(tmp_path: Path, monkeypatch) -> None:
    client = create_client(tmp_path)
    with client:
        headers = _login(client)
        run_id = client.post("/runs", json=_payload(tmp_path, "remote-job"), headers=headers).json()["id"]
        from app import db, main

        db.update_run(run_id, status="submitted", job_id="4242")
        monkeypatch.setattr(main, "cancel_job", lambda job_id: False)
        resp = client.post(f"/runs/{run_id}/cancel", headers=headers)
        assert resp.status_code == 409
        assert "scancel 4242" in resp.json()["detail"]
        assert client.get(f"/runs/{run_id}").json()["status"] == "submitted"


def test_artifacts_for_unsynced_remote_output_dir_return_empty(tmp_path: Path) -> None:
    client = create_client(tmp_path)
    with client:
        headers = _login(client)
        run_id = client.post("/runs", json=_payload(tmp_path, "remote-out"), headers=headers).json()["id"]
        from app import db

        db.update_run(run_id, output_dir="/blue/somewhere/else/outputs")
        assert client.get(f"/runs/{run_id}/artifacts").status_code == 404
        assert client.get(f"/runs/{run_id}/logs").status_code == 404


def test_identifier_aliasing_is_limited_to_configured_domain(tmp_path: Path) -> None:
    create_client(tmp_path, extra_env={"BASIC_AUTH_USER": "boss", "AUTH_IDENTIFIER_DOMAIN": "ufl.edu"})
    from app import auth

    assert auth.is_admin("boss")
    assert auth.is_admin("boss@ufl.edu")
    assert not auth.is_admin("boss@gmail.com")
    assert auth.authenticate("boss@ufl.edu", "test-pass")
    assert not auth.authenticate("boss@evil.org", "test-pass")


def test_stale_upload_cleanup_keeps_completed_file(tmp_path: Path) -> None:
    create_client(tmp_path, extra_env={"DATA_UPLOADS_DIR": str(tmp_path / "uploads")})
    from app import upload_store

    final_path = tmp_path / "uploads" / "ds" / "staged__data.h5ad"
    final_path.parent.mkdir(parents=True)
    final_path.write_bytes(b"completed upload")
    sessions_dir = upload_store._sessions_dir()
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "abandoned.json").write_text(
        json.dumps(
            {
                "upload_id": "abandoned",
                "completed": False,
                "temp_path": str(tmp_path / "uploads" / "tmp" / "abandoned.part"),
                "final_path": str(final_path),
                "created_at": "2000-01-01T00:00:00+00:00",
                "updated_at": "2000-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    result = upload_store.cleanup_stale_uploads(ttl_hours=1)
    assert result["removed_sessions"] == 1
    assert final_path.read_bytes() == b"completed upload"


def test_preflight_rejects_unknown_mode_without_nmf_stage(tmp_path: Path) -> None:
    create_client(tmp_path)
    from app import validation

    errors, _warnings, _checks = validation.validate_config(
        {"stages": ["post_nmf"], "mode": "bogus", "cosmx_h5ad_path": str(tmp_path / "x.h5ad")},
        check_paths=False,
    )
    assert any("mode must be" in error for error in errors)


def test_merge_run_config_keeps_preset_slurm_fields(tmp_path: Path) -> None:
    create_client(tmp_path)
    from app import main

    merged = main.merge_run_config(
        {"slurm": {"account": "lab", "qos": "lab-b", "time": "24:00:00"}, "mode": "fixed_k"},
        {"slurm": {"time": "02:00:00"}, "mode": "elbow_k"},
    )
    assert merged["slurm"] == {"account": "lab", "qos": "lab-b", "time": "02:00:00"}
    assert merged["mode"] == "elbow_k"


def test_worker_maps_sacct_cancelled_by_uid() -> None:
    from app.worker import map_slurm_state

    assert map_slurm_state("CANCELLED by 1234") == "canceled"
    assert map_slurm_state("CANCELLED+") == "canceled"
    assert map_slurm_state("PREEMPTED") == "failed"
    assert map_slurm_state("COMPLETED") == "succeeded"


# ---- run_pipeline.py ----


def _run_pipeline(tmp_path: Path, config: dict) -> subprocess.CompletedProcess:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "run_pipeline.py"), "--config", str(config_path), "--emit-sbatch"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def _mlp_config(tmp_path: Path, name: str, **slurm) -> dict:
    return {
        "run_name": name,
        "run_dir": str(tmp_path / "runs" / name),
        "stages": ["mlp"],
        "output_dir": str(tmp_path / "runs" / name / "outputs"),
        "slurm": {"enabled": True, "time": "96h", "conda_env": "env_one", **slurm},
    }


def test_run_pipeline_writes_lf_scripts_with_valid_slurm_time(tmp_path: Path) -> None:
    result = _run_pipeline(tmp_path, _mlp_config(tmp_path, "lf-check"))
    assert result.returncode == 0, result.stderr
    run_dir = tmp_path / "runs" / "lf-check"
    submit = (run_dir / "submit.sh").read_bytes()
    assert b"\r" not in submit
    assert b"\r" not in (run_dir / "run.sh").read_bytes()
    assert b"#SBATCH --time=96:00:00" in submit
    # SLURM needs the --output/--error directory to exist before the job starts.
    assert (run_dir / "outputs").is_dir()


def test_run_pipeline_rejects_shell_metacharacters_in_slurm_fields(tmp_path: Path) -> None:
    result = _run_pipeline(tmp_path, _mlp_config(tmp_path, "inject", conda_env="base; touch PWNED"))
    assert result.returncode != 0
    assert "conda_env" in result.stderr
    assert not (tmp_path / "runs" / "inject" / "submit.sh").exists()


def test_run_pipeline_rejects_unsafe_run_name(tmp_path: Path) -> None:
    config = _mlp_config(tmp_path, "ok")
    config["run_name"] = "bad name $(touch x)"
    result = _run_pipeline(tmp_path, config)
    assert result.returncode != 0
    assert "run_name" in result.stderr


def test_replace_assignment_keeps_backslashes_literal() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    import run_pipeline

    text, count = run_pipeline.replace_assignment("path = 'x'\n", "path", '"C:\\\\users\\\\new"')
    assert count == 1
    assert text == 'path = "C:\\\\users\\\\new"\n'
