import Link from "next/link";
import { useRouter } from "next/router";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import Layout from "../../components/Layout";
import { EmptyState, Notice, StatusBadge, type NoticeState } from "../../components/ui";
import {
  artifactUrl,
  cancelRun,
  createShareLink,
  errorMessage,
  fetchArtifacts,
  fetchLogs,
  fetchRun,
  fetchRunSummary,
  type Run,
  type RunSummary,
} from "../../lib/api";
import { formatBytes, formatDate, isActiveStatus, stageLabel, statusTone } from "../../lib/format";
import { useSession } from "../../lib/useSession";

const WEB_BASE = process.env.NEXT_PUBLIC_WEB_BASE;

type Artifact = { path: string; size: string };

export default function RunDetail() {
  const router = useRouter();
  const session = useSession();
  const currentUser = session.user;
  const runId = typeof router.query.id === "string" ? Number(router.query.id) : NaN;

  const [run, setRun] = useState<Run | null>(null);
  const [runSummary, setRunSummary] = useState<RunSummary | null>(null);
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [artifactQuery, setArtifactQuery] = useState("");
  const [logs, setLogs] = useState("");
  const [logPath, setLogPath] = useState("");
  const [notice, setNotice] = useState<NoticeState>(null);
  const [loading, setLoading] = useState(false);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [shareLoading, setShareLoading] = useState(false);
  const [cancelLoading, setCancelLoading] = useState(false);
  const [lastLoaded, setLastLoaded] = useState<Date | null>(null);
  const [followLog, setFollowLog] = useState(true);
  const logRef = useRef<HTMLPreElement | null>(null);

  useEffect(() => {
    if (currentUser === null) {
      router.replace(`/login?next=${encodeURIComponent(router.asPath)}`);
    }
  }, [currentUser, router]);

  const loadData = useCallback(async () => {
    if (!Number.isFinite(runId)) {
      return;
    }
    setLoading(true);
    try {
      const runData = await fetchRun(runId);
      setRun(runData);
      const [artifactResult, logResult, summaryResult] = await Promise.allSettled([
        fetchArtifacts(runId),
        fetchLogs(runId),
        fetchRunSummary(runId),
      ]);
      setArtifacts(artifactResult.status === "fulfilled" ? artifactResult.value.items : []);
      if (logResult.status === "fulfilled" && logResult.value.content.trim()) {
        setLogs(logResult.value.content);
        setLogPath(logResult.value.path);
      } else {
        setLogs("");
        setLogPath("");
      }
      setRunSummary(summaryResult.status === "fulfilled" ? summaryResult.value : null);
      setLastLoaded(new Date());
    } catch (error) {
      setNotice({ tone: "bad", text: errorMessage(error) });
    } finally {
      setLoading(false);
    }
  }, [runId]);

  useEffect(() => {
    if (currentUser) {
      loadData();
    }
  }, [currentUser, loadData]);

  const active = isActiveStatus(run?.status);
  useEffect(() => {
    // Stop polling once the run has finished.
    if (!currentUser || !autoRefresh || !active) {
      return;
    }
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        loadData();
      }
    }, 15000);
    return () => window.clearInterval(timer);
  }, [currentUser, autoRefresh, active, loadData]);

  useEffect(() => {
    if (followLog && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logs, followLog]);

  async function handleCancel() {
    if (!run || !window.confirm(`Cancel run "${run.run_name}"? A submitted SLURM job will be cancelled.`)) {
      return;
    }
    setNotice(null);
    setCancelLoading(true);
    try {
      await cancelRun(run.id);
      setNotice({ tone: "ok", text: "Cancellation requested." });
      await loadData();
    } catch (error) {
      setNotice({ tone: "bad", text: errorMessage(error) });
    } finally {
      setCancelLoading(false);
    }
  }

  async function handleShare() {
    if (!run) {
      return;
    }
    setNotice(null);
    setShareLoading(true);
    try {
      const link = await createShareLink(run.id);
      const base = (WEB_BASE || window.location.origin).replace(/\/$/, "");
      const progressUrl = `${base}/progress/${link.token}`;
      let copied = false;
      try {
        await navigator.clipboard?.writeText(progressUrl);
        copied = Boolean(navigator.clipboard);
      } catch {
        copied = false;
      }
      setNotice({ tone: "ok", text: copied ? `Progress link copied: ${progressUrl}` : `Progress link: ${progressUrl}` });
    } catch (error) {
      setNotice({ tone: "bad", text: errorMessage(error) });
    } finally {
      setShareLoading(false);
    }
  }

  const filteredArtifacts = useMemo(() => {
    const query = artifactQuery.trim().toLowerCase();
    return query ? artifacts.filter((item) => item.path.toLowerCase().includes(query)) : artifacts;
  }, [artifacts, artifactQuery]);

  const stages = runSummary?.stages || [];
  const currentStageIndex = run?.stage ? stages.indexOf(run.stage) : -1;
  const statusKey = run?.status?.toLowerCase() || "";
  const finished = statusKey === "succeeded";
  const tone = statusTone(run?.status);

  function stepState(index: number): { state: string; spot: string; label: string } {
    if (finished || (currentStageIndex >= 0 && index < currentStageIndex)) {
      return { state: "done", spot: "done", label: "Done" };
    }
    if (index === currentStageIndex) {
      if (tone === "bad") return { state: "failed", spot: "bad", label: "Failed here" };
      if (tone === "warn") return { state: "stopped", spot: "warn", label: "Stopped here" };
      if (active) return { state: "current", spot: "current", label: run?.status ? `${run.status[0].toUpperCase()}${run.status.slice(1)}` : "Running" };
    }
    return { state: "pending", spot: "pending", label: index === currentStageIndex + 1 && active ? "Next" : "Waiting" };
  }

  const facts: [string, ReactNode][] = run
    ? [
        ["SLURM job", run.job_id],
        ["SLURM state", run.slurm_state],
        ["Reason", run.slurm_reason],
        [
          "Exit",
          run.slurm_exit_code !== null && run.slurm_exit_code !== undefined
            ? `${run.slurm_exit_code}${run.slurm_exit_signal ? ` (signal ${run.slurm_exit_signal})` : ""}`
            : null,
        ],
        ["Elapsed", run.slurm_elapsed],
        ["Created", formatDate(run.created_at)],
        ["Submitted", run.submitted_at ? formatDate(run.submitted_at) : null],
        ["Started", run.started_at ? formatDate(run.started_at) : null],
        ["Finished", run.finished_at ? formatDate(run.finished_at) : null],
      ]
    : [];

  return (
    <Layout
      title={run ? run.run_name : "Run"}
      user={currentUser}
      isAdmin={session.isAdmin}
      onSignedOut={session.clear}
      onError={(text) => setNotice({ tone: "bad", text })}
    >
      <nav className="breadcrumb" aria-label="Breadcrumb">
        <Link href="/">All runs</Link>
      </nav>

      <div className="page-header">
        <div style={{ minWidth: 0 }}>
          <h1 className="break">{run ? run.run_name : "Loading run…"}</h1>
          {run ? (
            <p className="lede">
              <StatusBadge status={run.status} />{" "}
              {run.stage ? `Current stage: ${stageLabel(run.stage)}.` : null}{" "}
              {lastLoaded ? `Updated ${lastLoaded.toLocaleTimeString()}.` : null}
            </p>
          ) : null}
        </div>
        <div className="inline-actions">
          <label className="inline-check">
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(event) => setAutoRefresh(event.target.checked)}
              disabled={Boolean(run) && !active}
            />
            {!run || active ? "Auto refresh" : "Finished"}
          </label>
          <button type="button" className="quiet" onClick={loadData} disabled={loading}>
            {loading ? "Refreshing…" : "Refresh"}
          </button>
          <button type="button" className="quiet" onClick={handleShare} disabled={!run || shareLoading}>
            {shareLoading ? "Copying…" : "Copy progress link"}
          </button>
          <button type="button" className="danger" onClick={handleCancel} disabled={!run || !active || cancelLoading}>
            {cancelLoading ? "Cancelling…" : "Cancel run"}
          </button>
        </div>
      </div>

      <Notice notice={notice} onDismiss={() => setNotice(null)} />

      {run?.message && statusKey !== "succeeded" ? (
        <div className={`notice ${tone === "bad" ? "bad" : "info"}`}>
          <p>{run.message}</p>
        </div>
      ) : null}

      <div className="detail-columns panel">
        <section className="main" aria-labelledby="pipeline-title">
          <h2 id="pipeline-title" className="section-title">
            Pipeline
          </h2>
          {stages.length > 0 ? (
            <ol className="spine">
              {stages.map((stage, index) => {
                const step = stepState(index);
                return (
                  <li key={stage} className={`spine-step ${step.state}`}>
                    <span className={`spot ${step.spot}`} aria-hidden="true" />
                    <div className="spine-body">
                      <span className="spine-name">{stageLabel(stage)}</span>
                      <span className="spine-state">{step.label}</span>
                    </div>
                  </li>
                );
              })}
            </ol>
          ) : (
            <p className="muted">
              {run?.stage ? `Current stage: ${stageLabel(run.stage)}. ` : ""}
              The full stage list appears once the run writes its summary.
            </p>
          )}
        </section>
        <aside className="side" aria-labelledby="scheduler-title">
          <h2 id="scheduler-title" className="section-title">
            Scheduler
          </h2>
          {run ? (
            <dl className="facts">
              {facts
                .filter(([, value]) => value !== null && value !== undefined && value !== "")
                .map(([key, value]) => (
                  <div key={key}>
                    <dt>{key}</dt>
                    <dd>{value}</dd>
                  </div>
                ))}
            </dl>
          ) : (
            <p className="muted">Loading…</p>
          )}
          {run?.output_dir ? (
            <p className="small muted break">
              Output directory <code>{run.output_dir}</code>
            </p>
          ) : null}
        </aside>
      </div>

      <section className="panel" aria-labelledby="report-title">
        <h2 id="report-title" className="section-title">
          Report
        </h2>
        {runSummary ? (
          <>
            <dl className="facts" style={{ maxWidth: 560 }}>
              <div>
                <dt>Title</dt>
                <dd>{runSummary.report_title || "-"}</dd>
              </div>
              <div>
                <dt>Generated</dt>
                <dd>{formatDate(runSummary.generated_at)}</dd>
              </div>
              <div>
                <dt>Figures</dt>
                <dd>{runSummary.figures_count}</dd>
              </div>
              <div>
                <dt>Tables</dt>
                <dd>{runSummary.tables_count}</dd>
              </div>
            </dl>
            <a className="button-link" href={artifactUrl(runId, runSummary.report_path)} target="_blank" rel="noreferrer">
              Open report
            </a>
          </>
        ) : (
          <p className="muted">The report appears here once the report stage has run.</p>
        )}
      </section>

      <section className="panel" aria-labelledby="log-title">
        <div className="panel-header">
          <div>
            <h2 id="log-title" className="section-title">
              Log
            </h2>
            {logPath ? (
              <p className="muted small" style={{ margin: "6px 0 0" }}>
                Tail of <code>{logPath}</code>
              </p>
            ) : null}
          </div>
          <label className="inline-check">
            <input type="checkbox" checked={followLog} onChange={(event) => setFollowLog(event.target.checked)} />
            Follow new lines
          </label>
        </div>
        <pre ref={logRef} className="log">
          {logs || run?.message || "No log output yet."}
        </pre>
      </section>

      <section className="panel" aria-labelledby="outputs-title">
        <div className="panel-header">
          <div>
            <h2 id="outputs-title" className="section-title">
              Outputs <span className="tab-count">{artifacts.length}</span>
            </h2>
            <p className="muted small" style={{ margin: "6px 0 0" }}>
              Files synced from the cluster after each stage.
            </p>
          </div>
          {artifacts.length > 8 ? (
            <input
              className="search"
              type="search"
              placeholder="Filter files"
              value={artifactQuery}
              onChange={(event) => setArtifactQuery(event.target.value)}
              aria-label="Filter outputs"
            />
          ) : null}
        </div>
        {filteredArtifacts.length === 0 ? (
          <EmptyState title={artifacts.length === 0 ? "No outputs yet" : "No files match"} />
        ) : (
          <div className="table-wrap">
            <table className="artifact-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th className="num">Size</th>
                  <th aria-label="Download" />
                </tr>
              </thead>
              <tbody>
                {filteredArtifacts.map((item) => (
                  <tr key={item.path}>
                    <td>
                      <code className="break">{item.path}</code>
                    </td>
                    <td className="num">{formatBytes(item.size)}</td>
                    <td className="row-actions">
                      <a className="link" href={artifactUrl(runId, item.path)} target="_blank" rel="noreferrer">
                        Download
                      </a>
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
