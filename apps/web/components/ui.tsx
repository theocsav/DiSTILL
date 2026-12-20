import type { ReactNode } from "react";

import { statusTone, type Tone } from "../lib/format";

/** A run or SLURM status as coloured words led by a spot. */
export function StatusBadge({ status, label }: { status?: string | null; label?: string }) {
  const tone = statusTone(status);
  return (
    <span className={`status ${tone}`}>
      <span className={`spot ${tone}`} aria-hidden="true" />
      {label || status || "unknown"}
    </span>
  );
}

export function Pill({ tone = "muted", children }: { tone?: Tone; children: ReactNode }) {
  return <span className={`pill ${tone}`}>{children}</span>;
}

export type NoticeState = { tone: Tone; text: string } | null;

export function Notice({ notice, onDismiss }: { notice: NoticeState; onDismiss?: () => void }) {
  if (!notice) {
    return null;
  }
  return (
    <div className={`notice ${notice.tone}`} role={notice.tone === "bad" ? "alert" : "status"}>
      <p>{notice.text}</p>
      {onDismiss ? (
        <button type="button" className="icon-button" onClick={onDismiss} aria-label="Dismiss">
          ×
        </button>
      ) : null}
    </div>
  );
}

export function Field({
  label,
  hint,
  htmlFor,
  children,
}: {
  label: string;
  hint?: ReactNode;
  htmlFor?: string;
  children: ReactNode;
}) {
  return (
    <div className="field">
      <label htmlFor={htmlFor}>{label}</label>
      {children}
      {hint ? <div className="hint">{hint}</div> : null}
    </div>
  );
}

/** Two-column definition list; values may be long paths, so they wrap. */
export function KeyValue({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([key, value]) => (
        <div key={key} className="kv-row">
          <dt>{key}</dt>
          <dd>{value === undefined || value === null || value === "" ? "-" : value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <strong>{title}</strong>
      {children ? <div className="muted">{children}</div> : null}
    </div>
  );
}

type CheckLike = {
  ok: boolean;
  errors: string[];
  warnings: string[];
  checks?: Record<string, unknown>;
};

function formatCheck(value: unknown): { label: string; tone: Tone } {
  if (value === true) return { label: "ok", tone: "ok" };
  if (value === false) return { label: "fail", tone: "bad" };
  if (value === "unknown_external_poller") return { label: "checked on HPG", tone: "muted" };
  if (value === "missing") return { label: "missing", tone: "bad" };
  if (value === "skipped") return { label: "skipped", tone: "muted" };
  return { label: "unknown", tone: "muted" };
}

const CHECK_GROUPS: [string, string][] = [
  ["exists", "Files exist"],
  ["roots", "Inside allowed roots"],
  ["permissions", "Readable by API host"],
  ["compute_access", "Readable by compute user"],
];

/** Shared renderer for preflight and dry-run validation results. */
export function CheckResults({ result, okLabel, badLabel }: { result: CheckLike; okLabel: string; badLabel: string }) {
  const checks = result.checks && typeof result.checks === "object" ? result.checks : {};
  return (
    <div className="check-results">
      <Pill tone={result.ok ? "ok" : "bad"}>{result.ok ? okLabel : badLabel}</Pill>
      {result.errors.length > 0 ? (
        <div className="check-list bad">
          <strong>Errors</strong>
          <ul>
            {result.errors.map((item, index) => (
              <li key={`${index}-${item}`}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {result.warnings.length > 0 ? (
        <div className="check-list warn">
          <strong>Warnings</strong>
          <ul>
            {result.warnings.map((item, index) => (
              <li key={`${index}-${item}`}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}
      <div className="check-groups">
        {CHECK_GROUPS.map(([key, title]) => {
          const record = checks[key] as Record<string, unknown> | undefined;
          if (!record || typeof record !== "object") {
            return null;
          }
          const rows = Object.entries(record).filter(([name]) => name !== "summary" && name !== "mode");
          return (
            <div key={key} className="check-group">
              <div className="check-group-title">{title}</div>
              {key === "compute_access" && typeof record.summary === "string" ? (
                <p className="muted small">{record.summary}</p>
              ) : null}
              {rows.map(([name, value]) => {
                const meta = formatCheck(value);
                return (
                  <div key={name} className={`check-row ${meta.tone}`}>
                    <code>{name}</code>
                    <span>{meta.label}</span>
                  </div>
                );
              })}
            </div>
          );
        })}
      </div>
      {checks.join_keys ? (
        <details className="disclosure">
          <summary>Join-key check</summary>
          <pre>{JSON.stringify(checks.join_keys, null, 2)}</pre>
        </details>
      ) : null}
    </div>
  );
}
