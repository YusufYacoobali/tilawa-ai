/** Synchronous, read-only observations. Only installed for explicit local diagnostics. */
export type DiagnosticTrace = (
  channel: "tracking" | "lexical" | "harakah" | "replay" | "events",
  kind: string,
  data: Record<string, unknown>,
) => void;
