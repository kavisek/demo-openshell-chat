// Turns a turn's trace into the spans of its flame graph. Pure functions only.
import { parseToolOutput, type Trace } from "./chat.ts";

export type Span = {
  id: string;
  kind: "llm" | "tool" | "guard";
  label: string;
  startMs: number;
  endMs: number;
  // The step has no end: it's still running, or the turn stopped first.
  open: boolean;
  // Steps that overlap in time go on separate lanes.
  lane: number;
};

/** A trip is one round of the agent loop: a model call and the tools it runs. */
export type Trip = { id: string; label: string; startMs: number; endMs: number; guard: boolean; spans: Span[] };

export type Latency = {
  totalMs: number;
  trips: Trip[];
  lanes: number;
  // Time when no step was running: the harness's own work.
  otherMs: number;
};

// The agent rounds each start and duration to a millisecond, so steps that follow each
// other can appear to overlap by this much.
const ROUNDING_MS = 2;

/** `nowMs` is the time since a running turn started, which is where its open steps end. */
export function latencyOf(trace: Trace, nowMs = 0): Latency {
  const steps = [
    ...trace.calls.map((c) => ({ id: `llm-${c.call}`, kind: "llm" as const, label: `LLM call ${c.call}`, ...c })),
    ...trace.tools.map((t) => ({
      ...t,
      id: `tool-${t.id}`,
      kind: "tool" as const,
      label: t.output && parseToolOutput(t.output).created ? `${t.name} (new sandbox)` : t.name,
    })),
    ...(trace.guardrails ?? []).map((g) => ({
      ...g,
      id: `guard-${g.stage}`,
      kind: "guard" as const,
      label: g.stage === "input" ? "Message check" : "Answer check",
    })),
  ].sort((a, b) => a.startedMs - b.startedMs);

  const known = Math.max(0, ...steps.map((s) => s.startedMs + (s.durationMs ?? 0)));
  const totalMs = trace.durationMs ?? Math.max(known, trace.status === "running" ? nowMs : 0);

  const trips: Trip[] = [];
  let loops = 0;
  let covered = 0;
  let coveredTo = 0;
  for (const s of steps) {
    const open = s.durationMs === undefined;
    const endMs = Math.max(s.startedMs, open ? totalMs : s.startedMs + (s.durationMs ?? 0));
    covered += Math.max(0, endMs - Math.max(coveredTo, s.startedMs));
    coveredTo = Math.max(coveredTo, endMs);

    // A model call starts a new trip, unless it overlaps the current one, such as a
    // subagent's call inside a tool.
    let trip = trips.at(-1);
    const guard = s.kind === "guard";
    if (!trip || guard || trip.guard || (s.kind === "llm" && s.startedMs >= trip.endMs - ROUNDING_MS)) {
      trip = { id: `trip-${s.id}`, label: guard ? "Guardrails" : `Trip ${++loops}`, startMs: s.startedMs, endMs, guard, spans: [] };
      trips.push(trip);
    }
    const laneEnds: number[] = [];
    for (const other of trip.spans) laneEnds[other.lane] = Math.max(laneEnds[other.lane] ?? 0, other.endMs);
    const free = laneEnds.findIndex((end) => s.startedMs >= end - ROUNDING_MS);
    const lane = free === -1 ? laneEnds.length : free;
    trip.spans.push({ id: s.id, kind: s.kind, label: s.label, startMs: s.startedMs, endMs, open, lane });
    trip.endMs = Math.max(trip.endMs, endMs);
  }
  return {
    totalMs,
    trips,
    lanes: Math.max(0, ...trips.flatMap((t) => t.spans.map((s) => s.lane + 1))),
    otherMs: Math.max(0, totalMs - covered),
  };
}

/** Round axis times from 0 to the total, at most five of them. */
export function axisTicks(totalMs: number): number[] {
  if (totalMs <= 0) return [0];
  const power = 10 ** Math.floor(Math.log10(totalMs / 4));
  const step = [1, 2, 5, 10].map((n) => n * power).find((s) => totalMs / s <= 4.999) ?? 10 * power;
  const ticks: number[] = [];
  for (let i = 0; i * step <= totalMs; i++) ticks.push(i * step);
  return ticks;
}

/** Milliseconds below a second, and seconds above it. */
export function formatMs(ms: number): string {
  return ms < 999.5 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(ms < 9995 ? 2 : 1)} s`;
}

export function formatShare(ms: number, totalMs: number): string {
  if (totalMs <= 0) return "-";
  const share = (ms / totalMs) * 100;
  return share > 0 && share < 1 ? "<1%" : `${Math.round(share)}%`;
}
