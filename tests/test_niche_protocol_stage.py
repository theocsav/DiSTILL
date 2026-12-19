"""Runner-level tests for the cross-organ Visium stages (visium_cell2loc, niche_protocol) and their presets."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import run_pipeline as rp

REPO = Path(__file__).resolve().parents[1]
PRESETS = sorted((REPO / "presets").glob("niche_protocol_*.json"))
BASH = shutil.which("bash")
needs_bash = pytest.mark.skipif(BASH is None, reason="bash not available")


def protocol_config(tmp_path, **overrides):
    prepared = tmp_path / "prepared"
    prepared.mkdir(exist_ok=True)
    config = {
        "run_name": "np_test",
        "run_dir": str(tmp_path / "run"),
        "stages": ["niche_protocol"],
        "protocol_prepared_dir": str(prepared),
        "protocol_abundances_dir": str(tmp_path / "abund"),
        "protocol_common_args": ["--control", "HC", "--case", "SSc"],
        "protocol_runs": [
            {"name": "rank", "stage": "select-rank", "args": ["--design", "all"]},
            {"name": "primary", "args": ["--rank-file", "{protocol_output_dir}/rank/rank_selection.json",
                                         "--permutations", "4"]},
            {"name": "fixed", "args": ["--rank", "4"]},
        ],
    }
    config.update(overrides)
    return config


def generate(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    result = subprocess.run([sys.executable, str(REPO / "run_pipeline.py"), "--config", str(path), "--emit-sbatch"],
                            capture_output=True, text=True, cwd=REPO)
    assert result.returncode == 0, result.stderr
    return Path(config["run_dir"])


def errors_for(config, tmp_path):
    errors, _ = rp.validate_cli_config(config, REPO, check_paths=False)
    return errors


@pytest.mark.parametrize("preset", PRESETS, ids=[p.stem for p in PRESETS])
def test_presets_validate(preset):
    config = json.loads(preset.read_text(encoding="utf-8"))
    errors, _ = rp.validate_cli_config(config, REPO, check_paths=False)
    assert errors == []
    assert config["id"] == preset.stem and config["platform"] == "visium"


def test_presets_cover_every_organ():
    organs = {json.loads(p.read_text(encoding="utf-8"))["organ"] for p in PRESETS}
    assert {"skin", "brain", "kidney", "placenta"} <= organs


def test_valid_protocol_config(tmp_path):
    assert errors_for(protocol_config(tmp_path), tmp_path) == []


@pytest.mark.parametrize("change, message", [
    (lambda c: c.update(protocol_runs=[]), "non-empty list"),
    (lambda c: c.pop("protocol_prepared_dir"), "requires protocol_prepared_dir"),
    (lambda c: c["protocol_runs"][2].update(args=[]), "needs --rank or --rank-file"),
    (lambda c: c["protocol_runs"].reverse(), "not an earlier protocol run"),
    (lambda c: c["protocol_runs"][1].update(name="rank"), "Duplicate protocol run name"),
    (lambda c: c["protocol_runs"][1].update(name="bad name"), "name must match"),
    (lambda c: c["protocol_runs"][1].update(stage="fit"), "stage must be one of"),
    (lambda c: c["protocol_runs"][2]["args"].extend(["--jobs", "8"]), "--jobs is set by the stage"),
])
def test_protocol_config_errors(tmp_path, change, message):
    config = protocol_config(tmp_path)
    change(config)
    assert any(message in e for e in errors_for(config, tmp_path)), errors_for(config, tmp_path)


def test_cell2loc_config_errors(tmp_path):
    config = {"run_name": "c", "stages": ["visium_cell2loc"], "visium_cell2loc_accelerator": "tpu"}
    errors = errors_for(config, tmp_path)
    assert any("visium_project_root" in e for e in errors)
    assert any("visium_reference_name" in e for e in errors)
    assert any("accelerator" in e for e in errors)


def test_protocol_stage_generation(tmp_path):
    run_dir = generate(tmp_path, protocol_config(tmp_path))
    script = (run_dir / "run_niche_protocol_stage.sh").read_text(encoding="utf-8")
    assert (run_dir / "run_niche_protocol.py").exists()
    assert (run_dir / "controlled_rank_generic_fov_features.py").exists()
    out = rp.norm_path(str(run_dir / "outputs" / "niche_protocol"))
    assert "{protocol_output_dir}" not in script
    assert f"--rank-file {out}/rank/rank_selection.json" in script
    assert script.index("select-rank \"$OUT/rank\"") < script.index("compare \"$OUT/primary\"")
    assert script.count("--control HC --case SSc") == 3
    run_sh = (run_dir / "run.sh").read_text(encoding="utf-8")
    assert "run_niche_protocol_stage.sh" in run_sh
    resolved = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))
    assert resolved["stages"] == ["niche_protocol"]


def test_protocol_run_dir_holds_every_local_import(tmp_path):
    """Every non-library import of the protocol script, including ones inside functions, is copied next to it."""
    import ast
    run_dir = generate(tmp_path, protocol_config(tmp_path))
    tree = ast.parse((run_dir / "run_niche_protocol.py").read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    local = {n for n in names if (REPO / "scripts" / f"{n}.py").exists()
             or (REPO / "pipeline_assets" / "niche_protocol" / f"{n}.py").exists()}
    assert {"controlled_rank_generic_fov_features", "slide_bootstrap"} <= local
    for name in local:
        assert (run_dir / f"{name}.py").exists(), name


def test_cell2loc_stage_generation(tmp_path):
    project = tmp_path / "project"
    config = {"run_name": "c2l", "run_dir": str(tmp_path / "run"), "stages": ["visium_cell2loc"],
              "visium_project_root": str(project), "visium_reference_name": "kidney_reference.h5ad"}
    run_dir = generate(tmp_path, config)
    script = (run_dir / "run_visium_cell2loc_stage.sh").read_text(encoding="utf-8")
    assert (run_dir / "visium_section_cell2location.py").exists()
    assert "--reference-name kidney_reference.h5ad --accelerator gpu --reference-only" in script
    assert f"SECTIONS={rp.norm_path(str(project / 'sections.txt'))}" in script


def fake_python(tmp_path):
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "fake_python.sh"
    fake.write_text(f'#!/usr/bin/env bash\necho "$@" >> "{rp.norm_path(str(calls))}"\nmkdir -p "$3"\n',
                    encoding="utf-8", newline="\n")
    return fake, calls


@needs_bash
def test_protocol_stage_runs_only_selected_runs_and_never_overwrites(tmp_path):
    run_dir = generate(tmp_path, protocol_config(tmp_path))
    fake, calls = fake_python(tmp_path)
    # The stage runs "$PY" as one word, so point it at an executable wrapper around the fake interpreter.
    wrapper = tmp_path / "py.sh"
    wrapper.write_text(f'#!/usr/bin/env bash\nexec bash "{rp.norm_path(str(fake))}" "$@"\n', newline="\n")
    os.chmod(wrapper, 0o755)
    env = {**os.environ, "NICHERUNNER_PYTHON": rp.norm_path(str(wrapper)), "SLURM_CPUS_PER_TASK": "3"}
    stage = rp.norm_path(str(run_dir / "run_niche_protocol_stage.sh"))
    first = subprocess.run([BASH, stage], env={**env, "NICHERUNNER_PROTOCOL_RUNS": "fixed"}, capture_output=True,
                           text=True)
    assert first.returncode == 0, first.stderr
    lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and " compare " in f" {lines[0]} " and lines[0].endswith("--rank 4 --jobs 3")
    again = subprocess.run([BASH, stage], env={**env, "NICHERUNNER_PROTOCOL_RUNS": "fixed"}, capture_output=True,
                           text=True)
    assert again.returncode != 0 and "already exists" in again.stderr
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 1


def test_submit_helper_dependencies(tmp_path):
    run_dir = generate(tmp_path, protocol_config(tmp_path, protocol_runs=[
        {"name": "rank", "stage": "select-rank", "args": [], "slurm": {"cpus_per_task": 16, "mem": "48G"}},
        {"name": "primary", "args": ["--rank-file", "{protocol_output_dir}/rank/rank_selection.json"]},
        {"name": "fixed", "args": ["--rank", "4"], "slurm": {"time": "01:00:00"}},
    ]))
    result = subprocess.run([sys.executable, str(REPO / "scripts" / "submit_niche_protocol.py"), "protocol",
                             str(run_dir), "--dry-run", "--after", "77"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    commands = [line for line in result.stdout.splitlines() if line.startswith("sbatch")]
    assert len(commands) == 3
    rank, primary, fixed = commands
    assert "--dependency=afterok:77" in rank and "--cpus-per-task=16" in rank and "--mem=48G" in rank
    assert "--dependency=afterok:DRY1:77" in primary and "NICHERUNNER_PROTOCOL_RUNS=primary" in primary
    assert "--dependency=afterok:77" in fixed and "--time=01:00:00" in fixed


def test_submit_helper_cell2loc_array(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "sections.txt").write_text("A\nB\n\nC\n", encoding="utf-8")
    run_dir = generate(tmp_path, {"run_name": "c2l", "run_dir": str(tmp_path / "run"), "stages": ["visium_cell2loc"],
                                  "visium_project_root": str(project), "visium_reference_name": "r.h5ad",
                                  "visium_section_slurm": {"mem": "24G", "gres": "gpu:l4:1"}})
    result = subprocess.run([sys.executable, str(REPO / "scripts" / "submit_niche_protocol.py"), "cell2loc",
                             str(run_dir), "--dry-run", "--throttle", "3"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    reference, array = [line for line in result.stdout.splitlines() if line.startswith("sbatch")]
    assert "NICHERUNNER_C2L_PART=reference" in reference and "--dependency" not in reference
    assert "--array=0-2%3" in array and "--dependency=afterok:DRY1" in array and "--mem=24G" in array
