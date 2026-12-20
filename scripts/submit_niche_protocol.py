#!/usr/bin/env python3
"""Submit a generated DiSTILL run of the cross-organ Visium stages as parallel SLURM jobs.

``run_pipeline.py --config <preset> --emit-sbatch`` writes one ``submit.sh`` that runs every stage in order. For
the ``visium_cell2loc`` and ``niche_protocol`` stages that is correct but slow, so this helper submits the same
``submit.sh`` several times, each restricted by an environment variable the stage scripts read:

  cell2loc   one reference job (NICHERUNNER_C2L_PART=reference), then a section array
             (NICHERUNNER_C2L_PART=sections, one section per task) that waits for it.
  protocol   one job per protocol run (NICHERUNNER_PROTOCOL_RUNS=<name>). A run whose arguments use another
             run's output ({protocol_output_dir}/<other>/...) waits for that run's job.

Per-run resources come from ``slurm`` inside each protocol run of the preset, and the section array's from
``visium_section_slurm`` (cpus_per_task, mem, time, qos, gres); anything missing falls back to submit.sh's
own #SBATCH lines.

Usage: submit_niche_protocol.py cell2loc <run_dir> [--after JOBID] [--throttle 2] [--dry-run]
       submit_niche_protocol.py protocol <run_dir> [--after JOBID] [--only a,b] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

PLACEHOLDER = "{protocol_output_dir}"


def load_run(run_dir: Path) -> dict:
    config = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))
    if not (run_dir / "submit.sh").exists():
        raise SystemExit(f"{run_dir / 'submit.sh'} not found; generate the run with --emit-sbatch.")
    return config


def sbatch(args: list[str], dry_run: bool, counter: list[int]) -> str:
    command = ["sbatch", "--parsable", *args]
    if dry_run:
        counter[0] += 1
        print(" ".join(shlex.quote(a) for a in command))
        return f"DRY{counter[0]}"
    out = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    return out.split(";", 1)[0]


def dependency(ids: list[str]) -> list[str]:
    ids = [i for i in ids if i]
    return [f"--dependency=afterok:{':'.join(ids)}", "--kill-on-invalid-dep=yes"] if ids else []


def resources(slurm: dict) -> list[str]:
    flags = []
    if slurm.get("cpus_per_task") is not None:
        flags.append(f"--cpus-per-task={int(slurm['cpus_per_task'])}")
    for key, flag in (("mem", "--mem"), ("time", "--time"), ("qos", "--qos"), ("gres", "--gres")):
        if slurm.get(key):
            flags.append(f"{flag}={slurm[key]}")
    return flags


def submit_cell2loc(run_dir: Path, config: dict, after: str | None, throttle: int, dry_run: bool) -> dict:
    if "visium_cell2loc" not in config.get("stages", []):
        raise SystemExit("This run has no visium_cell2loc stage.")
    project = Path(config["visium_project_root"])
    sections_file = Path(config.get("visium_sections_file") or project / "sections.txt")
    n = len([line for line in sections_file.read_text(encoding="utf-8").splitlines() if line.strip()])
    if n == 0:
        raise SystemExit(f"No sections listed in {sections_file}")
    logs = Path(config["output_dir"]) / "logs"
    counter = [0]
    reference = sbatch([*dependency([after] if after else []), "--export=ALL,NICHERUNNER_C2L_PART=reference",
                        f"--output={logs}/slurm_c2l_reference_%j.out", str(run_dir / "submit.sh")], dry_run, counter)
    array = sbatch([*dependency([reference]), *resources(config.get("visium_section_slurm", {})),
                    f"--array=0-{n - 1}%{throttle}",
                    "--export=ALL,NICHERUNNER_C2L_PART=sections",
                    f"--output={logs}/slurm_c2l_section_%A_%a.out", str(run_dir / "submit.sh")], dry_run, counter)
    return {"reference": reference, "sections": array, "n_sections": n}


def submit_protocol(run_dir: Path, config: dict, after: str | None, only: set[str] | None, dry_run: bool) -> dict:
    if "niche_protocol" not in config.get("stages", []):
        raise SystemExit("This run has no niche_protocol stage.")
    runs = config["protocol_runs"]
    names = [r["name"] for r in runs]
    if only and only - set(names):
        raise SystemExit(f"Unknown protocol runs: {sorted(only - set(names))}")
    logs = Path(config["output_dir"]) / "logs"
    common = list(config.get("protocol_common_args", []))
    ids: dict[str, str] = {}
    counter = [0]
    for run in runs:
        name = run["name"]
        if only and name not in only:
            continue
        needs = []
        for arg in common + list(run.get("args", [])):
            if arg.startswith(PLACEHOLDER + "/"):
                ref = arg[len(PLACEHOLDER) + 1:].split("/", 1)[0]
                if ref in ids:  # otherwise produced by an earlier submission (--only) and must already exist
                    needs.append(ids[ref])
        if after:
            needs.append(after)
        ids[name] = sbatch([*dependency(needs), *resources(run.get("slurm", {})),
                            f"--job-name={config.get('run_name', 'niche')}_{name}"[:64],
                            f"--export=ALL,NICHERUNNER_PROTOCOL_RUNS={name}",
                            f"--output={logs}/slurm_protocol_{name}_%j.out", str(run_dir / "submit.sh")],
                           dry_run, counter)
    return ids


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("cell2loc", "protocol"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--after", help="Job id every submitted job waits for (afterok).")
    parser.add_argument("--throttle", type=int, default=2, help="Concurrent cell2location section tasks.")
    parser.add_argument("--only", help="Comma-separated protocol run names.")
    parser.add_argument("--dry-run", action="store_true", help="Print the sbatch commands instead of running them.")
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    config = load_run(run_dir)
    if not args.dry_run:
        Path(config["output_dir"], "logs").mkdir(parents=True, exist_ok=True)
    if args.stage == "cell2loc":
        result = submit_cell2loc(run_dir, config, args.after, args.throttle, args.dry_run)
    else:
        only = {n.strip() for n in args.only.split(",") if n.strip()} if args.only else None
        result = submit_protocol(run_dir, config, args.after, only, args.dry_run)
    print(json.dumps(result, indent=1))
    if not args.dry_run:
        with open(run_dir / "submitted_jobs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"stage": args.stage, "jobs": result}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
