import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";

import Layout from "../components/Layout";
import Tissue from "../components/Tissue";
import { CheckResults, EmptyState, Field, KeyValue, Notice, Pill, StatusBadge, type NoticeState } from "../components/ui";
import {
  createRun,
  createShareLink,
  dryRun,
  errorMessage,
  fetchDatasets,
  fetchPresets,
  fetchRuns,
  preflightRun,
  rerunRun,
  type Dataset,
  type DryRunResponse,
  type PreflightResponse,
  type Preset,
  type Run,
} from "../lib/api";
import { formatRelative, isActiveStatus, stageLabel, statusTone } from "../lib/format";
import { useSession } from "../lib/useSession";

const DEFAULT_STAGES = ["cell2loc_nmf", "post_nmf", "rcausal_mgm", "mlp", "report"];
const REFERENCE_STAGES = ["cell2loc_nmf", "cell2loc", "visium_cell2loc"];
const NMF_PRODUCING_STAGES = ["cell2loc_nmf", "nmf"];
// SLURM time strings (HH:MM:SS; hours may exceed 24). "96h" is not valid SLURM syntax.
const RESOURCE_TIME_OPTIONS = ["01:00:00", "04:00:00", "12:00:00", "24:00:00", "48:00:00", "72:00:00", "96:00:00"];
const DEFAULT_TIME = "72:00:00";
const RESOURCE_CPU_OPTIONS = [1, 2, 4, 8, 16, 32];
const RESOURCE_MEM_OPTIONS = ["8gb", "16gb", "32gb", "64gb", "128gb", "256gb", "400gb"];
const PIPELINE_COMMIT = process.env.NEXT_PUBLIC_PIPELINE_COMMIT || "not set";
const WEB_BASE = process.env.NEXT_PUBLIC_WEB_BASE;
// Run names become directory names on the API host and on HPG.
const RUN_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const RETIRED_STATUSES = ["discontinued", "blocked"];
const STEPS = ["Preset", "Data", "Parameters", "Compute"] as const;
const MODE_LABELS: Record<string, string> = {
  fixed_k: "fixed",
  elbow_k: "elbow",
  poisson_redundancy_k: "Poisson redundancy",
  poisson_cumulative_improvement_k: "Poisson cumulative",
};

type RunFilter = "all" | "active" | "completed" | "failed";

type SlurmDefaults = NonNullable<Preset["slurm"]>;

function timestamp() {
  const now = new Date();
  const pad2 = (value: number) => value.toString().padStart(2, "0");
  return `${now.getFullYear()}${pad2(now.getMonth() + 1)}${pad2(now.getDate())}-${pad2(now.getHours())}${pad2(
    now.getMinutes()
  )}`;
}

function buildRunName(baseName: string) {
  const safeBase = baseName.trim().replace(/[^A-Za-z0-9._-]+/g, "_") || "run";
  return `${safeBase}-${timestamp()}`;
}

function buildRerunName(baseName: string) {
  const safeBase = (baseName.trim() || "run").replace(/-\d{8}-\d{4}$/, "");
  return `${safeBase}-rerun-${timestamp()}`;
}

/** Old presets and runs used "96h"; SLURM wants HH:MM:SS. */
function normalizeTime(value: string) {
  const match = /^(\d+)\s*h$/i.exec(value.trim());
  return match ? `${match[1].padStart(2, "0")}:00:00` : value;
}

/** Keep a user-entered option visible in a <select> even if it is not a stock value. */
function withCurrent<T extends string | number>(options: T[], current: T): T[] {
  return options.includes(current) ? options : [...options, current];
}

function isRetired(preset?: Preset | null) {
  return RETIRED_STATUSES.includes((preset?.status || "").toLowerCase());
}

export default function Home() {
  const session = useSession();
  const currentUser = session.user;

  const [runs, setRuns] = useState<Run[]>([]);
  const [runsLoaded, setRunsLoaded] = useState(false);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState("");
  const [selectedDatasetId, setSelectedDatasetId] = useState("");
  const [showRetired, setShowRetired] = useState(false);
  const [selectedStages, setSelectedStages] = useState<string[]>([]);
  const [runName, setRunName] = useState("");
  const [mode, setMode] = useState("fixed_k");
  const [nComponents, setNComponents] = useState(4);
  const [kMin, setKMin] = useState(2);
  const [kMax, setKMax] = useState(20);
  const [poissonImprovementTarget, setPoissonImprovementTarget] = useState(0.95);
  const [cosmxPath, setCosmxPath] = useState("");
  const [cellMetadataPath, setCellMetadataPath] = useState("");
  const [referencePath, setReferencePath] = useState("");
  const [cosmxWithNmfPath, setCosmxWithNmfPath] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [refModelDir, setRefModelDir] = useState("");
  const [slurmTime, setSlurmTime] = useState(DEFAULT_TIME);
  const [slurmCpus, setSlurmCpus] = useState(8);
  const [slurmMem, setSlurmMem] = useState("400gb");
  const [slurmAccount, setSlurmAccount] = useState("");
  const [slurmPartition, setSlurmPartition] = useState("");
  const [slurmQos, setSlurmQos] = useState("");
  const [slurmMailUser, setSlurmMailUser] = useState("");
  const [slurmCondaEnv, setSlurmCondaEnv] = useState("");
  const [submit, setSubmit] = useState(true);
  const [notice, setNotice] = useState<NoticeState>(null);
  const [loading, setLoading] = useState(false);
  const [rerunLoadingId, setRerunLoadingId] = useState<number | null>(null);
  const [shareLoadingId, setShareLoadingId] = useState<number | null>(null);
  const [preflightLoading, setPreflightLoading] = useState(false);
  const [preflightResult, setPreflightResult] = useState<PreflightResponse | null>(null);
  const [dryRunLoading, setDryRunLoading] = useState(false);
  const [dryRunResult, setDryRunResult] = useState<DryRunResponse | null>(null);
  const [autoRefreshRuns, setAutoRefreshRuns] = useState(true);
  const [step, setStep] = useState(1);
  const [composerOpen, setComposerOpen] = useState(true);
  const [runFilter, setRunFilter] = useState<RunFilter>("all");
  const [runQuery, setRunQuery] = useState("");

  const showError = useCallback((error: unknown) => {
    setNotice({ tone: "bad", text: errorMessage(error) });
  }, []);

  const selectedPreset = useMemo(
    () => presets.find((preset) => preset.id === selectedPresetId) || null,
    [presets, selectedPresetId]
  );
  const selectedDataset = useMemo(
    () => datasets.find((dataset) => dataset.id === selectedDatasetId) || null,
    [datasets, selectedDatasetId]
  );

  const presetStages = useMemo(
    () => (selectedPreset?.stages && selectedPreset.stages.length > 0 ? selectedPreset.stages : DEFAULT_STAGES),
    [selectedPreset]
  );
  // Keep the preset's stage order whatever order stages were toggled in.
  const stages = useMemo(
    () => presetStages.filter((stage) => selectedStages.includes(stage)),
    [presetStages, selectedStages]
  );

  const usesReference = stages.some((stage) => REFERENCE_STAGES.includes(stage));
  const producesNmf = stages.some((stage) => NMF_PRODUCING_STAGES.includes(stage));
  const needsNmfArtifact = !producesNmf && (stages.includes("post_nmf") || stages.includes("rcausal_mgm"));
  const isNicheProtocol = stages.includes("niche_protocol");
  const needsFeatureInputs = !usesReference && !producesNmf && !needsNmfArtifact && stages.includes("mlp");

  const groupedPresets = useMemo(() => {
    const visible = presets.filter((preset) => showRetired || !isRetired(preset) || preset.id === selectedPresetId);
    const groups = new Map<string, Preset[]>();
    for (const preset of visible) {
      const organ = preset.organ ? preset.organ[0].toUpperCase() + preset.organ.slice(1) : "Other";
      const key = preset.platform ? `${organ}, ${preset.platform}` : organ;
      groups.set(key, [...(groups.get(key) || []), preset]);
    }
    return Array.from(groups.entries()).sort(([a], [b]) => a.localeCompare(b));
  }, [presets, showRetired, selectedPresetId]);
  const retiredCount = useMemo(() => presets.filter(isRetired).length, [presets]);

  const effectiveSpatial = cosmxPath || selectedDataset?.staged_path || selectedPreset?.cosmx_h5ad_path || "";
  const effectiveMetadata = cellMetadataPath || selectedDataset?.cell_metadata_path || "";
  const effectiveReference =
    referencePath || selectedDataset?.reference_h5ad_path || selectedPreset?.reference_h5ad_path || "";
  const effectiveNmf =
    cosmxWithNmfPath || selectedDataset?.cosmx_with_nmf_path || selectedPreset?.cosmx_with_nmf_path || "";

  const runNameError =
    runName && !RUN_NAME_PATTERN.test(runName)
      ? "Use letters, digits, dot, dash or underscore (no spaces or slashes)."
      : "";
  const kRangeError = mode !== "fixed_k" && kMin > kMax ? "K min must not exceed K max." : "";
  const blockers = [
    !currentUser ? "Sign in" : "",
    !selectedPreset ? "Choose a preset" : "",
    !runName ? "Name the run" : "",
    runNameError ? "Fix the run name" : "",
    stages.length === 0 ? "Select at least one stage" : "",
    kRangeError ? "Fix the K range" : "",
  ].filter(Boolean);

  const refreshRuns = useCallback(async () => {
    try {
      const data = await fetchRuns();
      setRuns(data);
    } catch (error) {
      showError(error);
    } finally {
      setRunsLoaded(true);
    }
  }, [showError]);

  useEffect(() => {
    if (!currentUser) {
      return;
    }
    refreshRuns();
    fetchPresets()
      .then((data) => setPresets(data))
      .catch(showError);
  }, [currentUser, refreshRuns, showError]);

  useEffect(() => {
    // A dataset chosen for the previous preset may not be compatible with this one.
    setSelectedDatasetId("");
    if (!currentUser || !selectedPresetId) {
      setDatasets([]);
      return;
    }
    fetchDatasets({ preset_id: selectedPresetId })
      .then((data) => setDatasets(data))
      .catch(showError);
  }, [currentUser, selectedPresetId, showError]);

  useEffect(() => {
    if (!selectedPreset) {
      return;
    }
    setNotice(null);
    // Run names must be unique (each run owns runs/<run_name>/), so default to a timestamped name.
    setRunName(buildRunName(selectedPreset.run_name || selectedPreset.id || "run"));
    setSelectedStages(
      selectedPreset.stages && selectedPreset.stages.length > 0 ? selectedPreset.stages : DEFAULT_STAGES
    );

    const defaults = selectedPreset.default_params || {};
    setMode(defaults.mode || "fixed_k");
    setNComponents(Number(defaults.n_components ?? 4));
    setKMin(Number(defaults.k_min ?? 2));
    setKMax(Number(defaults.k_max ?? 20));
    setPoissonImprovementTarget(Number(defaults.poisson_cumulative_improvement_target ?? 0.95));

    const resources = selectedPreset.default_resources || {};
    const slurm = selectedPreset.slurm || {};
    setSlurmTime(normalizeTime(resources.time || slurm.time || DEFAULT_TIME));
    setSlurmCpus(Number(resources.cpus_per_task ?? slurm.cpus_per_task ?? 8));
    setSlurmMem(resources.mem || slurm.mem || "400gb");
    setSlurmAccount(slurm.account || "");
    setSlurmPartition(slurm.partition || "");
    setSlurmQos(slurm.qos || resources.qos || "");
    setSlurmMailUser(slurm.mail_user || "");
    setSlurmCondaEnv(slurm.conda_env || "");

    setReferencePath(selectedPreset.reference_h5ad_path || "");
    setCosmxWithNmfPath(selectedPreset.cosmx_with_nmf_path || "");
    setCosmxPath("");
    setCellMetadataPath("");
    setOutputDir(selectedPreset.output_dir || "");
    setRefModelDir(selectedPreset.ref_model_dir || "");
  }, [selectedPreset]);

  useEffect(() => {
    if (!selectedDataset) {
      return;
    }
    setCosmxPath(selectedDataset.staged_path || "");
    setCellMetadataPath(selectedDataset.cell_metadata_path || "");
    if (selectedDataset.reference_h5ad_path) {
      setReferencePath(selectedDataset.reference_h5ad_path);
    }
    if (selectedDataset.cosmx_with_nmf_path) {
      setCosmxWithNmfPath(selectedDataset.cosmx_with_nmf_path);
    }
  }, [selectedDataset]);

  // Any edit invalidates earlier validation results.
  useEffect(() => {
    setPreflightResult(null);
    setDryRunResult(null);
  }, [
    selectedPresetId,
    selectedDatasetId,
    selectedStages,
    runName,
    mode,
    nComponents,
    kMin,
    kMax,
    poissonImprovementTarget,
    cosmxPath,
    cellMetadataPath,
    referencePath,
    cosmxWithNmfPath,
    outputDir,
    refModelDir,
    slurmTime,
    slurmCpus,
    slurmMem,
    slurmAccount,
    slurmPartition,
    slurmQos,
    slurmMailUser,
    slurmCondaEnv,
    submit,
  ]);

  useEffect(() => {
    if (!currentUser || !autoRefreshRuns) {
      return;
    }
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        refreshRuns();
      }
    }, 15000);
    return () => window.clearInterval(timer);
  }, [currentUser, autoRefreshRuns, refreshRuns]);

  function toggleStage(stage: string) {
    setSelectedStages((prev) => (prev.includes(stage) ? prev.filter((item) => item !== stage) : [...prev, stage]));
  }

  function buildSlurmConfig(): SlurmDefaults {
    const base = { ...(selectedPreset?.slurm || {}) };
    return {
      ...base,
      enabled: true,
      time: slurmTime,
      mem: slurmMem,
      cpus_per_task: slurmCpus,
      account: slurmAccount || undefined,
      partition: slurmPartition || undefined,
      qos: slurmQos || undefined,
      mail_user: slurmMailUser || undefined,
      // Only ask SLURM to send mail when someone will receive it.
      mail_type: slurmMailUser ? base.mail_type || "END,FAIL" : undefined,
      conda_env: slurmCondaEnv || base.conda_env,
    };
  }

  function buildConfig() {
    const config: Record<string, unknown> = {
      run_name: runName,
      mode,
      stages,
    };

    if (selectedDataset?.id) {
      config.dataset_id = selectedDataset.id;
    }

    if (mode === "fixed_k") {
      config.n_components = nComponents;
    } else {
      config.k_min = kMin;
      config.k_max = kMax;
      if (mode === "poisson_cumulative_improvement_k") {
        config.poisson_cumulative_improvement_target = poissonImprovementTarget;
      }
    }

    if (effectiveSpatial) {
      config.cosmx_h5ad_path = effectiveSpatial;
    }
    if (effectiveMetadata) {
      config.cell_metadata_path = effectiveMetadata;
    }
    if (usesReference && effectiveReference) {
      config.reference_h5ad_path = effectiveReference;
    }
    if (needsNmfArtifact && effectiveNmf) {
      config.cosmx_with_nmf_path = effectiveNmf;
      if (!selectedPreset?.rcausal_h5ad_path) {
        config.rcausal_h5ad_path = effectiveNmf;
      }
      if (!selectedPreset?.rcausal_niche_h5ad_path) {
        config.rcausal_niche_h5ad_path = effectiveNmf;
      }
      if (!selectedPreset?.rcausal_neighborhood_h5ad_path) {
        config.rcausal_neighborhood_h5ad_path = effectiveNmf;
      }
    }

    if (outputDir) {
      config.output_dir = outputDir;
    }
    if (refModelDir) {
      config.ref_model_dir = refModelDir;
    }

    const passthrough: (keyof Preset)[] = [
      "template_path",
      "post_nmf_notebook_path",
      "post_nmf_mode",
      "rcausal_notebook_path",
      "rcausal_script_path",
      "rcausal_mode",
      "rcausal_parameters",
      "rcausal_args",
      "rcausal_output_dir",
      "rcausal_h5ad_path",
      "rcausal_niche_h5ad_path",
      "rcausal_neighborhood_h5ad_path",
      "mlp_script_path",
      "preflight_slurm",
    ];
    for (const key of passthrough) {
      const value = selectedPreset?.[key];
      if (value) {
        config[key] = value;
      }
    }

    config.slurm = buildSlurmConfig();
    config.report_title = `DiSTILL ${runName}`;

    return config;
  }

  async function handlePreflight() {
    if (!selectedPreset?.path) {
      setNotice({ tone: "warn", text: "Choose a preset before running preflight." });
      return;
    }
    setNotice(null);
    setPreflightLoading(true);
    try {
      const result = await preflightRun({
        preset_path: selectedPreset.path,
        config: buildConfig(),
        check_paths: true,
      });
      setPreflightResult(result);
    } catch (error) {
      showError(error);
    } finally {
      setPreflightLoading(false);
    }
  }

  async function handleDryRun() {
    if (!selectedPreset?.path) {
      setNotice({ tone: "warn", text: "Choose a preset before running a dry run." });
      return;
    }
    setNotice(null);
    setDryRunLoading(true);
    try {
      const result = await dryRun({
        run_name: runName,
        preset_path: selectedPreset.path,
        config: buildConfig(),
        check_paths: true,
        emit_sbatch: true,
      });
      setDryRunResult(result);
    } catch (error) {
      showError(error);
    } finally {
      setDryRunLoading(false);
    }
  }

  async function handleCreate() {
    if (!selectedPreset?.path || blockers.length > 0) {
      setNotice({ tone: "warn", text: `Before creating a run: ${blockers.join(", ").toLowerCase()}.` });
      return;
    }
    if (
      isRetired(selectedPreset) &&
      !window.confirm(
        `This preset is ${selectedPreset.status}. Its results should not be reported. Create the run anyway?`
      )
    ) {
      return;
    }
    setLoading(true);
    setNotice(null);
    try {
      const run = await createRun({ run_name: runName, preset_path: selectedPreset.path, config: buildConfig(), submit });
      setNotice({ tone: "ok", text: `Created run #${run.id} "${run.run_name}" (${run.status}).` });
      await refreshRuns();
    } catch (error) {
      showError(error);
    } finally {
      setLoading(false);
    }
  }

  async function handleRerun(run: Run) {
    const proposed = buildRerunName(run.run_name || "run");
    const name = window.prompt("Name for the rerun", proposed);
    if (!name || !name.trim()) {
      return;
    }
    if (!RUN_NAME_PATTERN.test(name.trim())) {
      setNotice({ tone: "warn", text: "Run names may use letters, digits, dot, dash or underscore only." });
      return;
    }
    setNotice(null);
    setRerunLoadingId(run.id);
    try {
      const rerun = await rerunRun(run.id, { run_name: name.trim(), submit: true });
      setNotice({ tone: "ok", text: `Rerun created: #${rerun.id} "${rerun.run_name}" (${rerun.status}).` });
      await refreshRuns();
    } catch (error) {
      showError(error);
    } finally {
      setRerunLoadingId(null);
    }
  }

  async function handleShare(run: Run) {
    setNotice(null);
    setShareLoadingId(run.id);
    try {
      const link = await createShareLink(run.id);
      const base = (WEB_BASE || window.location.origin).replace(/\/$/, "");
      const progressUrl = `${base}/progress/${link.token}`;
      let copied = false;
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(progressUrl);
          copied = true;
        } catch {
          copied = false;
        }
      }
      setNotice({
        tone: "ok",
        text: copied ? `Progress link copied: ${progressUrl}` : `Progress link: ${progressUrl}`,
      });
    } catch (error) {
      showError(error);
    } finally {
      setShareLoadingId(null);
    }
  }

  const filteredRuns = useMemo(() => {
    const query = runQuery.trim().toLowerCase();
    return runs.filter((run) => {
      const tone = statusTone(run.status);
      if (runFilter === "active" && !isActiveStatus(run.status)) return false;
      if (runFilter === "completed" && tone !== "ok") return false;
      if (runFilter === "failed" && tone !== "bad") return false;
      if (query && !`${run.run_name} ${run.id} ${run.job_id || ""}`.toLowerCase().includes(query)) return false;
      return true;
    });
  }, [runs, runFilter, runQuery]);

  const runCounts = useMemo(
    () => ({
      all: runs.length,
      active: runs.filter((run) => isActiveStatus(run.status)).length,
      completed: runs.filter((run) => statusTone(run.status) === "ok").length,
      failed: runs.filter((run) => statusTone(run.status) === "bad").length,
    }),
    [runs]
  );

  const runsSummary = (() => {
    if (runs.length === 0) {
      return "No runs yet. Start one with New run.";
    }
    const parts: string[] = [];
    if (runCounts.active > 0) {
      parts.push(`${runCounts.active} ${runCounts.active === 1 ? "run is" : "runs are"} queued or running`);
    }
    if (runCounts.completed > 0) {
      parts.push(`${runCounts.completed} succeeded`);
    }
    if (runCounts.failed > 0) {
      parts.push(`${runCounts.failed} failed`);
    }
    if (parts.length === 0) {
      return `${runs.length} ${runs.length === 1 ? "run" : "runs"}, none active.`;
    }
    return `${parts.join(", ")}.`.replace(/^./, (first) => first.toUpperCase());
  })();

  const stepDone = [
    Boolean(selectedPreset && runName && !runNameError && stages.length > 0),
    Boolean(selectedPreset && (effectiveSpatial || effectiveNmf || isNicheProtocol)),
    Boolean(selectedPreset && !kRangeError),
    Boolean(preflightResult?.ok),
  ];

  if (currentUser === undefined) {
    return (
      <Layout user={currentUser}>
        <p className="muted">Loading…</p>
      </Layout>
    );
  }

  if (currentUser === null) {
    return (
      <Layout user={currentUser}>
        <section className="landing">
          <div className="landing-copy">
            <h1>From tissue sections to niche programs, on the cluster.</h1>
            <p className="lede">
              DiSTILL turns a preset and a dataset into a checked, reproducible run bundle, then submits it to SLURM
              directly, over SSH, or through a pull-based HiPerGator poller.
            </p>
            <div className="inline-actions">
              <Link className="button-link" href="/login">
                Sign in to start
              </Link>
              <Link className="button-link ghost" href="/datasets/upload">
                Browse datasets
              </Link>
            </div>
          </div>
          <div className="landing-art">
            <Tissue />
          </div>
        </section>
        <section className="feature-grid" aria-label="What DiSTILL does">
          <div>
            <h3>Checks before queue time</h3>
            <p>Paths, schemas, join keys and compute-user access are checked before a job waits in the queue.</p>
          </div>
          <div>
            <h3>Every run is a bundle</h3>
            <p>
              <code>config.json</code>, <code>config.resolved.json</code>, <code>run.sh</code> and{" "}
              <code>submit.sh</code> are written to disk, so any run can be inspected and rerun.
            </p>
          </div>
          <div>
            <h3>Built for restricted HPC</h3>
            <p>A poller on the cluster claims queued runs with a lease, so no inbound SSH automation is needed.</p>
          </div>
        </section>
      </Layout>
    );
  }

  return (
    <Layout user={currentUser} isAdmin={session.isAdmin} onSignedOut={session.clear} onError={(text) => setNotice({ tone: "bad", text })}>
      <div className="page-header">
        <div>
          <h1>Runs</h1>
          {runsLoaded ? <p className="lede">{runsSummary}</p> : null}
        </div>
        <button type="button" className={composerOpen ? "ghost" : ""} onClick={() => setComposerOpen((prev) => !prev)}>
          {composerOpen ? "Hide new run" : "New run"}
        </button>
      </div>

      <Notice notice={notice} onDismiss={() => setNotice(null)} />

      {composerOpen ? (
        <section className="composer">
          <div className="composer-main band">
            <ol className="stepper">
              {STEPS.map((label, index) => {
                const stepIndex = index + 1;
                const state = step === stepIndex ? "active" : stepDone[index] ? "done" : "";
                return (
                  <li key={label}>
                    <button type="button" className={`step ${state}`} onClick={() => setStep(stepIndex)}>
                      <span className="step-index">{stepIndex}</span>
                      <span>{label}</span>
                    </button>
                  </li>
                );
              })}
            </ol>

            {step === 1 ? (
              <div className="step-body">
                <div className="form-grid">
                  <Field
                    label="Preset"
                    htmlFor="preset"
                    hint={
                      retiredCount > 0 ? (
                        <label className="inline-check">
                          <input
                            type="checkbox"
                            checked={showRetired}
                            onChange={(event) => setShowRetired(event.target.checked)}
                          />
                          Show {retiredCount} discontinued or blocked presets
                        </label>
                      ) : null
                    }
                  >
                    <select id="preset" value={selectedPresetId} onChange={(event) => setSelectedPresetId(event.target.value)}>
                      <option value="">Select a preset…</option>
                      {groupedPresets.map(([group, items]) => (
                        <optgroup key={group} label={group}>
                          {items.map((preset) => (
                            <option key={preset.id} value={preset.id}>
                              {isRetired(preset) ? `[${preset.status?.toUpperCase()}] ` : ""}
                              {preset.label || preset.id}
                            </option>
                          ))}
                        </optgroup>
                      ))}
                    </select>
                  </Field>
                  <Field
                    label="Run name"
                    htmlFor="run-name"
                    hint={runNameError ? <span className="error-text">{runNameError}</span> : "Becomes the run directory name."}
                  >
                    <input
                      id="run-name"
                      value={runName}
                      onChange={(event) => setRunName(event.target.value)}
                      aria-invalid={Boolean(runNameError)}
                      spellCheck={false}
                    />
                  </Field>
                </div>

                {isRetired(selectedPreset) ? (
                  <div className="warning-note">
                    <strong>{selectedPreset?.status === "blocked" ? "Blocked preset." : "Discontinued preset."}</strong>{" "}
                    {selectedPreset?.status_reason || "This preset should not be used for reported results."}
                  </div>
                ) : null}

                {selectedPreset ? (
                  <Field label="Stages" hint="Stages run in the order shown. Untick a stage to run a subset.">
                    <div className="stage-picker">
                      {presetStages.map((stage, index) => {
                        const active = selectedStages.includes(stage);
                        return (
                          <button
                            key={stage}
                            type="button"
                            className={`stage-chip ${active ? "active" : ""}`}
                            onClick={() => toggleStage(stage)}
                            aria-pressed={active}
                            title={stage}
                          >
                            <span className="stage-num">{index + 1}</span>
                            <span>{stageLabel(stage)}</span>
                          </button>
                        );
                      })}
                    </div>
                  </Field>
                ) : (
                  <EmptyState title="Start by choosing a preset">
                    Presets fix the stage order, default paths and compute profile for a workflow.
                  </EmptyState>
                )}
              </div>
            ) : null}

            {step === 2 ? (
              <div className="step-body">
                <div className="form-grid">
                  <Field
                    label="Dataset"
                    htmlFor="dataset"
                    hint={
                      selectedPresetId
                        ? `${datasets.length} compatible dataset${datasets.length === 1 ? "" : "s"} for this preset.`
                        : "Choose a preset first."
                    }
                  >
                    <select
                      id="dataset"
                      value={selectedDatasetId}
                      onChange={(event) => setSelectedDatasetId(event.target.value)}
                      disabled={!selectedPresetId}
                    >
                      <option value="">Use preset defaults</option>
                      {datasets.map((dataset) => (
                        <option key={dataset.id} value={dataset.id}>
                          {dataset.label || dataset.id}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <div>
                    <KeyValue
                      items={[
                        ["Organ", selectedDataset?.organ || selectedPreset?.organ],
                        ["Platform", selectedDataset?.platform || selectedPreset?.platform],
                        ["Notes", selectedDataset?.notes],
                      ]}
                    />
                  </div>
                </div>

                <div className="contract">
                  <strong>Entry point</strong>
                  <p>
                    {isNicheProtocol
                      ? "The niche protocol reads its inputs from the preset's protocol configuration."
                      : usesReference
                        ? "Starts from raw spatial data: a spatial h5ad, a reference h5ad, and metadata with coordinates."
                        : needsNmfArtifact
                          ? "Starts mid-pipeline from an NMF-annotated artifact such as cosmx_with_nmf.h5ad, plus metadata if coordinates are not embedded."
                          : needsFeatureInputs
                            ? "Starts from derived feature tables or a previous run's output."
                            : "Inputs depend on the selected stages."}
                  </p>
                </div>

                <h3 className="section-title">Input files</h3>
                <p className="muted small">
                  Filled from the dataset or preset. Override a path only when the selected stages need a different
                  source file.
                </p>
                <div className="form-grid">
                  <Field label="Spatial h5ad" htmlFor="spatial">
                    <input
                      id="spatial"
                      value={cosmxPath}
                      onChange={(event) => setCosmxPath(event.target.value)}
                      placeholder={selectedDataset?.staged_path || selectedPreset?.cosmx_h5ad_path || "/blue/…/spatial.h5ad"}
                      spellCheck={false}
                    />
                  </Field>
                  <Field label="Cell metadata" htmlFor="metadata">
                    <input
                      id="metadata"
                      value={cellMetadataPath}
                      onChange={(event) => setCellMetadataPath(event.target.value)}
                      placeholder={selectedDataset?.cell_metadata_path || "/blue/…/cell_metadata.csv"}
                      spellCheck={false}
                    />
                  </Field>
                  {usesReference ? (
                    <Field label="Reference h5ad" htmlFor="reference">
                      <input
                        id="reference"
                        value={referencePath}
                        onChange={(event) => setReferencePath(event.target.value)}
                        placeholder="/blue/…/reference.h5ad"
                        spellCheck={false}
                      />
                    </Field>
                  ) : null}
                  {needsNmfArtifact ? (
                    <Field label="NMF artifact (cosmx_with_nmf.h5ad)" htmlFor="nmf">
                      <input
                        id="nmf"
                        value={cosmxWithNmfPath}
                        onChange={(event) => setCosmxWithNmfPath(event.target.value)}
                        placeholder="/blue/…/cosmx_with_nmf.h5ad"
                        spellCheck={false}
                      />
                    </Field>
                  ) : null}
                  <Field label="Output directory" htmlFor="output">
                    <input id="output" value={outputDir} onChange={(event) => setOutputDir(event.target.value)} spellCheck={false} />
                  </Field>
                  <Field label="Reference model directory" htmlFor="ref-model">
                    <input
                      id="ref-model"
                      value={refModelDir}
                      onChange={(event) => setRefModelDir(event.target.value)}
                      spellCheck={false}
                    />
                  </Field>
                </div>
              </div>
            ) : null}

            {step === 3 ? (
              <div className="step-body">
                <div className="form-grid">
                  <Field label="Rank selection" htmlFor="mode" hint="How the number of NMF niches (K) is chosen.">
                    <select id="mode" value={mode} onChange={(event) => setMode(event.target.value)}>
                      <option value="fixed_k">Fixed K</option>
                      <option value="elbow_k">Elbow K</option>
                      <option value="poisson_redundancy_k">Poisson/KL redundancy</option>
                      <option value="poisson_cumulative_improvement_k">Poisson/KL cumulative improvement</option>
                    </select>
                  </Field>
                  {mode === "fixed_k" ? (
                    <Field label="NMF K" htmlFor="k">
                      <input
                        id="k"
                        type="number"
                        min={2}
                        value={nComponents}
                        onChange={(event) => setNComponents(Number(event.target.value))}
                      />
                    </Field>
                  ) : (
                    <>
                      <Field label="K min" htmlFor="kmin">
                        <input id="kmin" type="number" min={2} value={kMin} onChange={(event) => setKMin(Number(event.target.value))} />
                      </Field>
                      <Field
                        label="K max"
                        htmlFor="kmax"
                        hint={kRangeError ? <span className="error-text">{kRangeError}</span> : undefined}
                      >
                        <input
                          id="kmax"
                          type="number"
                          min={kMin}
                          value={kMax}
                          onChange={(event) => setKMax(Number(event.target.value))}
                          aria-invalid={Boolean(kRangeError)}
                        />
                      </Field>
                    </>
                  )}
                  {mode === "poisson_cumulative_improvement_k" ? (
                    <Field label="Cumulative improvement target" htmlFor="target" hint="Fraction between 0 and 1.">
                      <input
                        id="target"
                        type="number"
                        min={0.01}
                        max={1}
                        step={0.01}
                        value={poissonImprovementTarget}
                        onChange={(event) => setPoissonImprovementTarget(Number(event.target.value))}
                      />
                    </Field>
                  ) : null}
                </div>
                {!producesNmf ? (
                  <p className="muted small">
                    None of the selected stages fits NMF, so these settings are recorded but have no effect.
                  </p>
                ) : null}
              </div>
            ) : null}

            {step === 4 ? (
              <div className="step-body">
                <div className="form-grid three">
                  <Field label="Wall time" htmlFor="time">
                    <select id="time" value={slurmTime} onChange={(event) => setSlurmTime(event.target.value)}>
                      {withCurrent(RESOURCE_TIME_OPTIONS, slurmTime).map((value) => (
                        <option key={value} value={value}>
                          {value}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label="CPUs per task" htmlFor="cpus">
                    <select id="cpus" value={slurmCpus} onChange={(event) => setSlurmCpus(Number(event.target.value))}>
                      {withCurrent(RESOURCE_CPU_OPTIONS, slurmCpus).map((value) => (
                        <option key={value} value={value}>
                          {value}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Memory" htmlFor="mem">
                    <select id="mem" value={slurmMem} onChange={(event) => setSlurmMem(event.target.value)}>
                      {withCurrent(RESOURCE_MEM_OPTIONS, slurmMem).map((value) => (
                        <option key={value} value={value}>
                          {value}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Account" htmlFor="account">
                    <input id="account" value={slurmAccount} onChange={(event) => setSlurmAccount(event.target.value)} />
                  </Field>
                  <Field label="Partition" htmlFor="partition">
                    <input id="partition" value={slurmPartition} onChange={(event) => setSlurmPartition(event.target.value)} />
                  </Field>
                  <Field label="QoS" htmlFor="qos">
                    <input id="qos" value={slurmQos} onChange={(event) => setSlurmQos(event.target.value)} />
                  </Field>
                  <Field label="Notify email" htmlFor="mail" hint="SLURM mails on end or failure.">
                    <input
                      id="mail"
                      type="email"
                      value={slurmMailUser}
                      onChange={(event) => setSlurmMailUser(event.target.value)}
                    />
                  </Field>
                  <Field label="Conda environment" htmlFor="conda">
                    <input id="conda" value={slurmCondaEnv} onChange={(event) => setSlurmCondaEnv(event.target.value)} spellCheck={false} />
                  </Field>
                  <Field label="On create">
                    <div className="segmented">
                      <button type="button" className={submit ? "active" : ""} onClick={() => setSubmit(true)}>
                        Submit
                      </button>
                      <button type="button" className={!submit ? "active" : ""} onClick={() => setSubmit(false)}>
                        Prepare only
                      </button>
                    </div>
                  </Field>
                </div>

                <div className="validation">
                  <div className="validation-head">
                    <div>
                      <h3 className="section-title">Validate</h3>
                      <p className="muted small">
                        Preflight checks paths and schemas. A dry run also writes the bundle without submitting.
                      </p>
                    </div>
                    <div className="inline-actions">
                      <button type="button" onClick={handlePreflight} disabled={!selectedPreset || preflightLoading}>
                        {preflightLoading ? "Checking…" : "Run preflight"}
                      </button>
                      <button type="button" className="ghost" onClick={handleDryRun} disabled={!selectedPreset || dryRunLoading}>
                        {dryRunLoading ? "Generating…" : "Dry run"}
                      </button>
                    </div>
                  </div>
                  {preflightResult ? (
                    <CheckResults result={preflightResult} okLabel="Preflight passed" badLabel="Preflight found issues" />
                  ) : null}
                  {dryRunResult ? (
                    <div className="dry-run">
                      <CheckResults result={dryRunResult} okLabel="Dry run OK" badLabel="Dry run issues" />
                      <KeyValue
                        items={[
                          ["Run dir", dryRunResult.run_dir ? <code>{dryRunResult.run_dir}</code> : null],
                          ["Output dir", dryRunResult.output_dir ? <code>{dryRunResult.output_dir}</code> : null],
                          ["Config", dryRunResult.config_path ? <code>{dryRunResult.config_path}</code> : null],
                          [
                            "Resolved config",
                            dryRunResult.resolved_config_path ? <code>{dryRunResult.resolved_config_path}</code> : null,
                          ],
                        ]}
                      />
                      {dryRunResult.pipeline_stdout ? (
                        <details className="disclosure">
                          <summary>Pipeline stdout</summary>
                          <pre>{dryRunResult.pipeline_stdout}</pre>
                        </details>
                      ) : null}
                      {dryRunResult.pipeline_stderr ? (
                        <details className="disclosure" open={!dryRunResult.ok}>
                          <summary>Pipeline stderr</summary>
                          <pre>{dryRunResult.pipeline_stderr}</pre>
                        </details>
                      ) : null}
                    </div>
                  ) : null}
                </div>
              </div>
            ) : null}

            <div className="wizard-actions">
              <button type="button" className="ghost" onClick={() => setStep((prev) => Math.max(prev - 1, 1))} disabled={step === 1}>
                Back
              </button>
              {step < STEPS.length ? (
                <button type="button" onClick={() => setStep((prev) => Math.min(prev + 1, STEPS.length))}>
                  Next: {STEPS[step]}
                </button>
              ) : null}
            </div>
          </div>

          <aside className="composer-side">
            <h3>Run summary</h3>
            <KeyValue
              items={[
                ["Preset", selectedPreset ? selectedPreset.label || selectedPreset.id : null],
                ["Version", selectedPreset?.version],
                ["Dataset", selectedDataset ? selectedDataset.label || selectedDataset.id : selectedPreset ? "Preset defaults" : null],
                ["Stages", stages.length ? stages.map(stageLabel).join(" → ") : null],
                ["K", producesNmf ? (mode === "fixed_k" ? String(nComponents) : `${kMin}–${kMax}, ${MODE_LABELS[mode] || mode}`) : null],
                ["Compute", `${slurmCpus} CPUs, ${slurmMem}, ${slurmTime}`],
                ["Pipeline", <code key="commit">{PIPELINE_COMMIT}</code>],
              ]}
            />
            <div className="side-status">
              {preflightResult ? (
                <Pill tone={preflightResult.ok ? "ok" : "bad"}>{preflightResult.ok ? "Preflight passed" : "Preflight failed"}</Pill>
              ) : (
                <Pill tone="muted">Not validated yet</Pill>
              )}
            </div>
            {blockers.length > 0 ? (
              <ul className="blockers">
                {blockers.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            ) : null}
            <button type="button" className="block" onClick={handleCreate} disabled={loading || blockers.length > 0}>
              {loading ? "Creating…" : submit ? "Create and submit" : "Create (prepare only)"}
            </button>
            {!preflightResult?.ok && blockers.length === 0 ? (
              <p className="muted small">Tip: run preflight on the Compute step before submitting.</p>
            ) : null}
          </aside>
        </section>
      ) : null}

      <section className="panel" aria-labelledby="history-title">
        <div className="panel-header">
          <div className="tabs">
            <h2 id="history-title" className="section-title" style={{ marginRight: 14 }}>
              History
            </h2>
            <div className="tabs" role="tablist" aria-label="Filter runs">
            {(["all", "active", "completed", "failed"] as RunFilter[]).map((key) => (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={runFilter === key}
                className={`tab ${runFilter === key ? "active" : ""}`}
                onClick={() => setRunFilter(key)}
              >
                {key[0].toUpperCase() + key.slice(1)}
                <span className="tab-count">{runCounts[key]}</span>
              </button>
            ))}
          </div>
          </div>
          <div className="inline-actions">
            <input
              className="search"
              type="search"
              placeholder="Search runs"
              value={runQuery}
              onChange={(event) => setRunQuery(event.target.value)}
              aria-label="Search runs"
            />
            <label className="inline-check">
              <input type="checkbox" checked={autoRefreshRuns} onChange={(event) => setAutoRefreshRuns(event.target.checked)} />
              Auto refresh
            </label>
            <button type="button" className="quiet small" onClick={refreshRuns}>
              Refresh
            </button>
          </div>
        </div>

        {!runsLoaded ? (
          <p className="muted">Loading…</p>
        ) : filteredRuns.length === 0 ? (
          <EmptyState title={runs.length === 0 ? "No runs yet" : "No runs match"}>
            {runs.length === 0 ? "Create your first run with the form above." : "Try another filter or search."}
          </EmptyState>
        ) : (
          <div className="table-wrap">
            <table className="runs-table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Stage</th>
                  <th>Status</th>
                  <th>Job</th>
                  <th>Updated</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {filteredRuns.map((run) => (
                  <tr key={run.id}>
                    <td>
                      <Link href={`/runs/${run.id}`} className="run-link">
                        {run.run_name}
                      </Link>
                      <div className="muted small">#{run.id}</div>
                    </td>
                    <td>
                      {run.stage ? (
                        <span className="stage-cell">
                          <span className={`spot ${statusTone(run.status)}`} aria-hidden="true" />
                          {stageLabel(run.stage)}
                        </span>
                      ) : (
                        <span className="muted">-</span>
                      )}
                    </td>
                    <td>
                      <StatusBadge status={run.status} />
                    </td>
                    <td>
                      {run.job_id ? <code>{run.job_id}</code> : <span className="muted">-</span>}
                      {run.slurm_state && run.slurm_state.toLowerCase() !== run.status.toLowerCase() ? (
                        <div className="muted small">{run.slurm_state}</div>
                      ) : null}
                    </td>
                    <td title={run.updated_at}>{formatRelative(run.updated_at || run.created_at)}</td>
                    <td className="row-actions">
                      <button
                        type="button"
                        className="quiet small"
                        onClick={() => handleShare(run)}
                        disabled={shareLoadingId === run.id}
                      >
                        {shareLoadingId === run.id ? "Sharing…" : "Share"}
                      </button>
                      <button
                        type="button"
                        className="quiet small"
                        onClick={() => handleRerun(run)}
                        disabled={rerunLoadingId === run.id}
                      >
                        {rerunLoadingId === run.id ? "Rerunning…" : "Rerun"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </Layout>
  );
}
