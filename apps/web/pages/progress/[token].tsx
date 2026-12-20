import { useRouter } from "next/router";
import { useCallback, useEffect, useState } from "react";

import Layout from "../../components/Layout";
import { KeyValue, Notice, StatusBadge, type NoticeState } from "../../components/ui";
import { errorMessage, fetchPublicRunProgress, type PublicRunProgress } from "../../lib/api";
import { formatDate, formatRelative, isActiveStatus, stageLabel } from "../../lib/format";

export default function PublicProgressPage() {
  const router = useRouter();
  const token = typeof router.query.token === "string" ? router.query.token : null;
  const [progress, setProgress] = useState<PublicRunProgress | null>(null);
  const [notice, setNotice] = useState<NoticeState>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    if (!token) {
      return;
    }
    setLoading(true);
    try {
      setProgress(await fetchPublicRunProgress(token));
      setNotice(null);
    } catch (error) {
      setNotice({ tone: "bad", text: errorMessage(error) });
      setProgress(null);
    } finally {
      setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    load();
  }, [load]);

  const active = isActiveStatus(progress?.status);
  useEffect(() => {
    if (!active) {
      return;
    }
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        load();
      }
    }, 30000);
    return () => window.clearInterval(timer);
  }, [active, load]);

  return (
    <Layout title="Run progress" bare>
      <div className="page-header">
        <div>
          <div className="title-row">
            <h1>{progress ? progress.run_name : "Run progress"}</h1>
            {progress ? <StatusBadge status={progress.status} /> : null}
          </div>
          <p className="muted small">
            Read-only view. {active ? "Refreshes every 30 seconds while the run is active." : null}
          </p>
        </div>
        <button type="button" className="quiet" onClick={load} disabled={loading || !token}>
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>

      <Notice notice={notice} />

      {progress ? (
        <>
          <div className="stat-grid">
            <div className="stat">
              <span className="stat-label">Status</span>
              <StatusBadge status={progress.status} />
            </div>
            <div className="stat">
              <span className="stat-label">Stage</span>
              <strong>{progress.stage ? stageLabel(progress.stage) : "-"}</strong>
            </div>
            <div className="stat">
              <span className="stat-label">SLURM</span>
              <strong>{progress.slurm_state || "-"}</strong>
            </div>
            <div className="stat">
              <span className="stat-label">Last update</span>
              <strong>{formatRelative(progress.updated_at)}</strong>
            </div>
          </div>
          <section className="panel">
            <h2 className="section-title">Timeline</h2>
            <KeyValue
              items={[
                ["Job ID", progress.job_id ? <code>{progress.job_id}</code> : null],
                ["Created", formatDate(progress.created_at)],
                ["Submitted", progress.submitted_at ? formatDate(progress.submitted_at) : null],
                ["Started", progress.started_at ? formatDate(progress.started_at) : null],
                ["Finished", progress.finished_at ? formatDate(progress.finished_at) : null],
                ["Elapsed", progress.slurm_elapsed],
                ["Message", progress.message],
              ]}
            />
          </section>
        </>
      ) : null}
    </Layout>
  );
}
