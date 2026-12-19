# Cross-organ niche protocol in DiSTILL

The cross-organ thesis results (skin SSc, brain schizophrenia, kidney KPMP, placenta preeclampsia; all
10x Visium) apply one fixed analysis, the accepted ICBCB 2027 skin protocol, to every organ. Until December
2026 they ran from standalone scripts in the git-ignored `deliverables/` folder. They are now two DiSTILL
stages driven by presets, like every other run.

## Stages

| Stage | Script | What it does |
|---|---|---|
| `visium_cell2loc` | `pipeline_assets/niche_protocol/visium_section_cell2location.py` | Fits the frozen cell2location reference once, then each section on its own. Skin settings: reference 500 epochs, sections 3000 epochs, N_cells_per_location = 1, detection_alpha = 20. Writes `<visium_project_root>/cell2location/full/`. |
| `niche_protocol` | `pipeline_assets/niche_protocol/run_niche_protocol.py` | `select-rank` (KL-NMF sweep k = 2..20, 75% error-reduction rule) and `compare` (C, E, G, CE, CG, EG, CEG and the QC-only arm Q; leave-one-donor-out folds; weighted logistic regression; optional permutations, spatial shuffles, repeated splits, tuned C, other tile sizes, other classifiers). |

`run_niche_protocol.py` is the shared protocol script, `deliverables/brain_visium_feasibility/run_skin_protocol_comparison.py`,
with only the import header and argument defaults changed (no brain-relative default paths). The analysis code
is the same, and `tests/test_niche_protocol.py` still checks it against the accepted skin code when that code
is present. `visium_section_cell2location.py` is the kidney script (placenta used an identical copy) with the
reference file name made an argument.

## Config keys

`visium_cell2loc`: `visium_project_root` (folder holding `prepared/<reference>` and `prepared/full/`),
`visium_reference_name`, optional `visium_sections_file` (default `<root>/sections.txt`),
`visium_cell2loc_accelerator` (gpu/cpu), `visium_section_slurm` (resources of the section array).

`niche_protocol`: `protocol_prepared_dir`, `protocol_abundances_dir`, optional `protocol_common_args` and
`protocol_output_dir` (default `<output_dir>/niche_protocol`), and `protocol_runs`, an ordered list of
`{name, stage, args, slurm}`. `stage` is `select-rank` or `compare` (default). `{protocol_output_dir}` in an
argument is replaced by the output folder, so a compare run can read an earlier rank run with
`--rank-file {protocol_output_dir}/rank/rank_selection.json`. The validator checks names, stages, that every
compare has `--rank` or `--rank-file`, and that a referenced run comes earlier. `--jobs` is not allowed in
`args`: the stage sets it from `SLURM_CPUS_PER_TASK`. A run whose output folder already exists stops the
stage. Results are never overwritten.

## Presets

| Preset | Runs |
|---|---|
| `niche_protocol_skin_ssc_visium` | rank sweep, checks_k9 (accepted rank 9, 1000 permutations, 100 shuffles), checks_k4, repeated splits, tuned C |
| `niche_protocol_skin_ssc_visium_physical` | physical 1 mm tiles, and 500 / 2000 µm |
| `niche_protocol_brain_scz_visium` | rank sweep, selected rank with checks, rank 4, repeated splits, tuned C, tiles 500 / 2000 µm, log-CPM genes |
| `niche_protocol_kidney_kpmp_cell2loc_gpu` / `_visium` | deconvolution; HR vs CKD primary with checks and sensitivities, living donors, DMR vs CKD, DMR clean |
| `niche_protocol_placenta_pe_cell2loc_gpu` / `_visium` | authors' CellTypeManual.l2 reference (primary): PVBP primary, GA control (pvbp_late), membranes, myometrium, sensitivities |
| `niche_protocol_placenta_pe_own_annotation_*` | our marker-based reference (sensitivity): rank, primary, repeated splits |

Each preset records in `provenance` which deliverables submit script it reproduces. Dataset builders, which
turn raw downloads into `prepared/` inputs, are in `scripts/niche_protocol_inputs/<organ>/`. They are utilities,
as the pipeline audit describes; see the README there.

## Running on HiPerGator

```bash
python run_pipeline.py --config presets/niche_protocol_kidney_kpmp_visium.json --emit-sbatch
python scripts/submit_niche_protocol.py protocol runs/niche_protocol_kidney_kpmp_visium [--after JOBID] [--only primary,dmr]
```

`submit.sh` alone runs every protocol run one after another in a single job, which is correct but slow. The
helper submits the same `submit.sh` once per protocol run, with `NICHERUNNER_PROTOCOL_RUNS=<name>` and that
run's `slurm` resources. A compare run that reads another run's output waits for that job. For deconvolution,
`submit_niche_protocol.py cell2loc <run_dir>` submits the reference fit and then a throttled section array.
Each protocol run logs to `<output_dir>/logs/protocol_<name>_<jobid>.log`, and each section to
`c2l_<section>_<jobid>.log`.

## Reproduction check

Three published runs were regenerated through the presets on HiPerGator on 2026-12-19: skin checks_k9, skin
physical_1000 and kidney HR vs CKD primary. Metrics, all held-out donor probabilities and selected genes were
identical to the original outputs (maximum difference 0). Details are in "Reproduction" in
`DISTILL_PIPELINE_AUDIT.md`.
