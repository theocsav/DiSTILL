export type Tone = "ok" | "bad" | "warn" | "info" | "muted";

const STATUS_TONES: Record<string, Tone> = {
  completed: "ok",
  succeeded: "ok",
  success: "ok",
  failed: "bad",
  error: "bad",
  cancelled: "warn",
  canceled: "warn",
  timeout: "bad",
  running: "info",
  submitted: "info",
  pending: "info",
  claimed: "info",
  queued: "muted",
  prepared: "muted",
  created: "muted",
};

/** Colour family for a run or SLURM status string. */
export function statusTone(status?: string | null): Tone {
  if (!status) {
    return "muted";
  }
  const key = status.toLowerCase();
  if (key in STATUS_TONES) {
    return STATUS_TONES[key];
  }
  if (key.includes("fail") || key.includes("error")) {
    return "bad";
  }
  if (key.includes("cancel")) {
    return "warn";
  }
  return "muted";
}

/** True while a run can still change state on its own. */
export function isActiveStatus(status?: string | null): boolean {
  const key = (status || "").toLowerCase();
  // "unknown" means the scheduler has not reported a final state yet, so keep polling.
  return ["queued", "claimed", "submitted", "pending", "running", "prepared", "created", "unknown"].includes(key);
}

export function formatBytes(value?: string | number | null): string {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes < 0) {
    return value === undefined || value === null ? "-" : String(value);
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  const units = ["KB", "MB", "GB", "TB"];
  let size = bytes / 1024;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(size >= 10 ? 0 : 1)} ${units[unit]}`;
}

export function formatDate(value?: string | null): string {
  if (!value) {
    return "-";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** "3 min ago" style label; falls back to the absolute date after a week. */
export function formatRelative(value?: string | null): string {
  if (!value) {
    return "-";
  }
  const date = new Date(value);
  const diff = Date.now() - date.getTime();
  if (Number.isNaN(diff)) {
    return value;
  }
  const minutes = Math.round(diff / 60000);
  if (minutes < 1) {
    return "just now";
  }
  if (minutes < 60) {
    return `${minutes} min ago`;
  }
  const hours = Math.round(minutes / 60);
  if (hours < 24) {
    return `${hours} h ago`;
  }
  const days = Math.round(hours / 24);
  if (days < 7) {
    return `${days} d ago`;
  }
  return formatDate(value);
}

export function stageLabel(stage: string): string {
  const labels: Record<string, string> = {
    cell2loc_nmf: "cell2location + NMF",
    cell2loc: "cell2location",
    visium_cell2loc: "Visium cell2location",
    nmf: "NMF niches",
    post_nmf: "Post-NMF features",
    rcausal_mgm: "rCausalMGM",
    mlp: "MLP classifier",
    report: "Report",
    niche_protocol: "Niche protocol",
  };
  return labels[stage] || stage;
}
