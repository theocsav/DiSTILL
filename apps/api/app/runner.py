import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .db import run_name_exists
from .registry import get_dataset
from .settings import (
    ARTIFACT_ROOTS,
    DATA_UPLOADS_DIR,
    PIPELINE_TIMEOUT_SECONDS,
    PRESETS_DIR,
    REPO_ROOT,
    RUNS_DIR,
    SLURM_BACKEND,
    SLURM_COMMAND_TIMEOUT_SECONDS,
    SSH_REMOTE_RUNS_DIR,
    SYNCED_ARTIFACTS_DIR,
)
from .ssh_exec import run_ssh_command, scp_upload, shell_quote
from .storage import enforce_allowed_path

PIPELINE_RUNNER = REPO_ROOT / "run_pipeline.py"
PIPELINE_ASSETS_DIR = REPO_ROOT / "pipeline_assets"
# Config keys whose file run_pipeline.py copies or executes; see enforce_code_paths.
CODE_PATH_KEYS = (
    "template_path",
    "nmf_script_path",
    "post_nmf_script_path",
    "post_nmf_notebook_path",
    "rcausal_script_path",
    "rcausal_notebook_path",
    "mlp_script_path",
    "mlp_input_builder_script",
    "protocol_script_path",
)
LEGACY_RUN_BOUND_PATH_KEYS = ("run_dir", "output_dir", "ref_model_dir", "rcausal_output_dir")
LEGACY_RUN_BOUND_SLURM_KEYS = ("output", "error")
# run_name becomes a directory on the API host and on HPG; keep in sync with run_pipeline.RUN_NAME_PATTERN.
RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_run_name(run_name: Any) -> str:
    if not isinstance(run_name, str) or not RUN_NAME_PATTERN.match(run_name):
        raise ValueError(
            "run_name must start with a letter or digit and use only letters, digits, '.', '_' or '-' "
            "(max 128 characters)."
        )
    return run_name


def run_subprocess(cmd: list[str], timeout: int, label: str) -> subprocess.CompletedProcess[str]:
    """Run a child process with a hard wall-clock cap so it cannot pin a worker."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{label} timed out after {timeout}s.") from exc


def load_preset(preset_path: str) -> Dict[str, Any]:
    preset_file = Path(preset_path)
    if not preset_file.is_absolute():
        preset_file = PRESETS_DIR / preset_file
    preset_file = preset_file.resolve()
    presets_root = PRESETS_DIR.resolve()
    if presets_root not in preset_file.parents and preset_file != presets_root:
        raise ValueError("Preset path must be inside the presets directory.")
    if not preset_file.exists():
        raise FileNotFoundError(f"Preset not found: {preset_file}")
    return json.loads(preset_file.read_text(encoding="utf-8"))


def apply_dataset_registry(config: Dict[str, Any]) -> Dict[str, Any]:
    dataset_id = config.get("dataset_id")
    if not dataset_id:
        return config
    dataset = get_dataset(dataset_id)
    if not dataset:
        raise ValueError(f"Dataset not found: {dataset_id}")

    mapping = {
        "staged_path": "cosmx_h5ad_path",
        "cosmx_h5ad_path": "cosmx_h5ad_path",
        "cosmx_with_nmf_path": "cosmx_with_nmf_path",
        "cell_metadata_path": "cell_metadata_path",
        "reference_h5ad_path": "reference_h5ad_path",
        "ref_model_dir": "ref_model_dir",
    }
    merged = dict(config)
    for source, dest in mapping.items():
        if dest not in merged and dataset.get(source):
            merged[dest] = dataset[source]
    if "dataset_label" not in merged and dataset.get("label"):
        merged["dataset_label"] = dataset["label"]
    return merged


def _rewrite_legacy_run_bound_path(value: Any, old_run_name: str, new_run_name: str) -> Any:
    if not isinstance(value, str) or not value:
        return value
    pattern = re.compile(rf"(?:(?<=^)|(?<=[\\/])){re.escape(old_run_name)}(?:(?=$)|(?=[\\/]))")
    return pattern.sub(new_run_name, value)


def normalize_legacy_run_bound_paths(run_name: str, config: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(config)
    original_run_name = str(normalized.get("run_name") or "").strip()
    normalized["run_name"] = run_name
    if not original_run_name or original_run_name == run_name:
        return normalized

    for key in LEGACY_RUN_BOUND_PATH_KEYS:
        normalized[key] = _rewrite_legacy_run_bound_path(normalized.get(key), original_run_name, run_name)

    slurm = normalized.get("slurm")
    if isinstance(slurm, dict):
        slurm_copy = dict(slurm)
        for key in LEGACY_RUN_BOUND_SLURM_KEYS:
            slurm_copy[key] = _rewrite_legacy_run_bound_path(slurm_copy.get(key), original_run_name, run_name)
        normalized["slurm"] = slurm_copy

    return normalized


def enforce_code_paths(config: Dict[str, Any]) -> None:
    """Reject script, notebook and template paths outside pipeline_assets/.

    run_pipeline.py copies the template into the run folder on the API host and the job executes
    every one of these files, so an arbitrary path would let any signed-in user read files on the
    API host (through the run's artifacts) or run code as the service account.
    """
    assets_root = PIPELINE_ASSETS_DIR.resolve()
    for key in CODE_PATH_KEYS:
        value = config.get(key)
        if value in (None, ""):
            continue
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a path inside pipeline_assets/.")
        candidate = Path(value)
        if not candidate.is_absolute():
            if ".." in candidate.parts:
                raise ValueError(f"{key} must be a path inside pipeline_assets/; got {value!r}")
            candidate = REPO_ROOT / candidate
        resolved = candidate.resolve()
        if assets_root not in resolved.parents:
            raise ValueError(f"{key} must be a path inside pipeline_assets/; got {value!r}")


def _is_same_or_ancestor(path: Path, other: Path) -> bool:
    return path == other or path in other.parents


def resolve_run_paths(run_name: str, config: Dict[str, Any]) -> tuple[Path, Path, Dict[str, Any]]:
    validate_run_name(run_name)
    config = normalize_legacy_run_bound_paths(run_name, config)
    enforce_code_paths(config)
    runs_root = RUNS_DIR.resolve()
    run_dir = runs_root / run_name
    requested_run_dir = config.get("run_dir")
    if requested_run_dir:
        requested = Path(requested_run_dir)
        if not requested.is_absolute():
            if requested.parts and requested.parts[0] == "runs":
                requested = RUNS_DIR / Path(*requested.parts[1:])
            else:
                requested = REPO_ROOT / requested
        # Each run owns RUNS_DIR/<run_name>: pointing run_dir anywhere else would overwrite
        # another run's config or bundle (and later clean up) folders the run does not own.
        if requested.resolve() != run_dir:
            raise ValueError(f"run_dir must be RUNS_DIR/{run_name}")
    for reserved in (DATA_UPLOADS_DIR.resolve(), SYNCED_ARTIFACTS_DIR.resolve()):
        if _is_same_or_ancestor(run_dir, reserved):
            raise ValueError(f"run_name '{run_name}' is reserved; choose another name.")

    # Pin run_dir in the config: without it run_pipeline.py falls back to <repo>/runs/<run_name>,
    # which differs from RUNS_DIR whenever RUNS_DIR is configured elsewhere.
    config["run_dir"] = str(run_dir)
    output_dir = config.get("output_dir")
    if not output_dir:
        output_dir = str(run_dir / "outputs")
        config["output_dir"] = output_dir
    enforce_allowed_path(Path(output_dir), ARTIFACT_ROOTS)
    enforce_output_dir(run_name, Path(output_dir))
    return run_dir, Path(output_dir), config


def enforce_output_dir(run_name: str, output_dir: Path) -> None:
    """Keep output_dir away from folders the artifact endpoints must not expose.

    output_dir is what /runs/{id}/artifacts browses, so it may not be the runs root, the upload
    store or the synced-artifact store (or a folder above them). Whether it may sit inside another
    run's folder depends on who owns that run, which main.py checks (see output_dir_run_owner).
    """
    resolved = output_dir.resolve()
    runs_root = RUNS_DIR.resolve()
    for protected in (runs_root, DATA_UPLOADS_DIR.resolve(), SYNCED_ARTIFACTS_DIR.resolve()):
        if _is_same_or_ancestor(resolved, protected):
            raise ValueError("output_dir may not be the runs folder, the upload store or a folder above them.")
    for private in (DATA_UPLOADS_DIR.resolve(), SYNCED_ARTIFACTS_DIR.resolve()):
        if private in resolved.parents:
            raise ValueError("output_dir may not be inside the upload store or the synced-artifact store.")


def output_dir_run_name(run_name: str, output_dir: Path) -> Optional[str]:
    """Name of the other run whose folder output_dir sits in, if any (None for shared folders)."""
    resolved = output_dir.resolve()
    runs_root = RUNS_DIR.resolve()
    if runs_root not in resolved.parents:
        return None
    folder = resolved.relative_to(runs_root).parts[0]
    if folder == run_name or not run_name_exists(folder):
        return None
    return folder


def prepare_run(run_name: str, config: Dict[str, Any], submit: bool) -> Tuple[str, str, str, Optional[str]]:
    # Prepare-only runs must stay local so queue=false/submit=false never depends on ssh.
    if submit and SLURM_BACKEND == "ssh":
        return _prepare_run_ssh(run_name, config, submit)

    return _prepare_run_local(run_name, config, submit)


def _prepare_run_local(run_name: str, config: Dict[str, Any], submit: bool) -> Tuple[str, str, str, Optional[str]]:
    run_dir, output_dir, config = resolve_run_paths(run_name, config)
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    emit_sbatch = submit or bool(config.get("slurm", {}).get("enabled"))
    cmd = [sys.executable, str(PIPELINE_RUNNER), "--config", str(config_path)]
    if emit_sbatch:
        cmd.append("--emit-sbatch")

    result = run_subprocess(cmd, PIPELINE_TIMEOUT_SECONDS, "Pipeline preparation")
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout or "Pipeline preparation failed")

    job_id = None
    if submit:
        submit_path = run_dir / "submit.sh"
        if not submit_path.exists():
            raise FileNotFoundError("submit.sh not found; use --emit-sbatch or enable slurm in config")
        submit_result = run_subprocess(
            ["sbatch", str(submit_path)], SLURM_COMMAND_TIMEOUT_SECONDS, "sbatch"
        )
        if submit_result.returncode != 0:
            raise RuntimeError(submit_result.stderr or submit_result.stdout or "sbatch failed")
        match = re.search(r"Submitted batch job (\d+)", submit_result.stdout)
        if match:
            job_id = match.group(1)

    return str(run_dir), str(output_dir), str(config_path), job_id


def _prepare_run_ssh(run_name: str, config: Dict[str, Any], submit: bool) -> Tuple[str, str, str, Optional[str]]:
    run_dir, output_dir, config = resolve_run_paths(run_name, config)
    remote_run_dir = _remote_run_dir(run_name)

    with tempfile.TemporaryDirectory(prefix=f"nicherunner-{run_name}-") as tmp_dir:
        staging_root = Path(tmp_dir)
        local_run_dir = staging_root / run_name
        local_run_dir.mkdir(parents=True, exist_ok=True)

        local_config = dict(config)
        local_config["run_dir"] = str(local_run_dir)
        local_config_path = local_run_dir / "config.json"
        local_config_path.write_text(json.dumps(local_config, indent=2), encoding="utf-8")

        emit_sbatch = submit or bool(config.get("slurm", {}).get("enabled"))
        cmd = [sys.executable, str(PIPELINE_RUNNER), "--config", str(local_config_path)]
        if emit_sbatch:
            cmd.append("--emit-sbatch")

        result = run_subprocess(cmd, PIPELINE_TIMEOUT_SECONDS, "Pipeline preparation")
        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout or "Pipeline preparation failed")

        _rewrite_staged_paths(local_run_dir, str(local_run_dir).replace("\\", "/"), remote_run_dir)
        _upload_run_dir_ssh(local_run_dir, remote_run_dir)

    job_id = None
    if submit:
        submit_path = f"{remote_run_dir}/submit.sh"
        submit_result = run_ssh_command(f"sbatch {shell_quote(submit_path)}")
        if submit_result.returncode != 0:
            raise RuntimeError(submit_result.stderr or submit_result.stdout or "sbatch failed")
        match = re.search(r"Submitted batch job (\d+)", submit_result.stdout)
        if match:
            job_id = match.group(1)

    output_dir_str = str(output_dir).replace("\\", "/")
    remote_output_dir = output_dir_str.replace(str(run_dir).replace("\\", "/"), remote_run_dir, 1)
    config_path = f"{remote_run_dir}/config.json"
    return remote_run_dir, remote_output_dir, config_path, job_id


def _remote_run_dir(run_name: str) -> str:
    base = SSH_REMOTE_RUNS_DIR.rstrip("/")
    return f"{base}/{run_name}"


def _rewrite_staged_paths(run_dir: Path, local_prefix: str, remote_prefix: str) -> None:
    for path in run_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in {".sh", ".json", ".py"}:
            continue
        text = path.read_text(encoding="utf-8")
        updated = text.replace(local_prefix, remote_prefix)
        if updated != text:
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(updated)


def _upload_run_dir_ssh(local_run_dir: Path, remote_run_dir: str) -> None:
    # Copy prepared run artifacts to the remote HPG path before submission.
    remote_parent = str(Path(remote_run_dir).parent).replace("\\", "/")
    remote_target = remote_run_dir.replace("\\", "/")
    mkdir = run_ssh_command(f"mkdir -p {shell_quote(remote_parent)}")
    if mkdir.returncode != 0:
        raise RuntimeError(mkdir.stderr or mkdir.stdout or f"Failed to create remote directory: {remote_parent}")

    archive_base = local_run_dir.parent / f"{local_run_dir.name}.tar"
    archive_path = shutil.make_archive(str(archive_base.with_suffix("")), "tar", root_dir=local_run_dir.parent, base_dir=local_run_dir.name)
    try:
        copied = scp_upload(archive_path, remote_parent)
        if copied.returncode != 0:
            raise RuntimeError(copied.stderr or copied.stdout or "scp upload failed")
        archive_name = Path(archive_path).name
        remote_archive = f"{remote_parent}/{archive_name}"
        extract = run_ssh_command(
            f"tar -xf {shell_quote(remote_archive)} -C {shell_quote(remote_parent)} && rm -f {shell_quote(remote_archive)}"
        )
        if extract.returncode != 0:
            raise RuntimeError(extract.stderr or extract.stdout or "Remote extract failed")
        run_ssh_command(f"chmod +x {shell_quote(remote_target)}/run.sh || true")
        run_ssh_command(f"chmod +x {shell_quote(remote_target)}/submit.sh || true")
    finally:
        Path(archive_path).unlink(missing_ok=True)


def prepare_run_bundle(run_name: str, config: Dict[str, Any], remote_run_dir: Optional[str] = None) -> Dict[str, str]:
    run_dir, output_dir, config = resolve_run_paths(run_name, config)
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    cmd = [sys.executable, str(PIPELINE_RUNNER), "--config", str(config_path), "--emit-sbatch"]
    result = run_subprocess(cmd, PIPELINE_TIMEOUT_SECONDS, "Pipeline preparation")
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout or "Pipeline preparation failed")

    submit_path = run_dir / "submit.sh"
    if not submit_path.exists():
        raise FileNotFoundError("submit.sh not found after preparation")
    submit_script = submit_path.read_text(encoding="utf-8")

    remote_output_dir = str(output_dir)
    if remote_run_dir:
        _rewrite_staged_paths(run_dir, str(run_dir).replace("\\", "/"), remote_run_dir.replace("\\", "/"))
        submit_script = submit_path.read_text(encoding="utf-8")
        output_dir_str = str(output_dir).replace("\\", "/")
        remote_output_dir = output_dir_str.replace(str(run_dir).replace("\\", "/"), remote_run_dir.replace("\\", "/"), 1)

    bundle_path = run_dir / "run_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        for path in sorted(run_dir.rglob("*")):
            if path == bundle_path:
                continue
            arcname = str(path.relative_to(run_dir))
            if path.is_dir():
                # Keep empty directories (e.g. outputs/): SLURM needs the --output/--error directory to exist.
                tar.add(path, arcname=arcname, recursive=False)
            elif path.is_file():
                tar.add(path, arcname=arcname)

    return {
        "run_dir": str(run_dir),
        "output_dir": remote_output_dir,
        "config_path": str(config_path),
        "bundle_path": str(bundle_path),
        "submit_script": submit_script,
    }
