"use client";

import { Fragment, useEffect, useState } from "react";

import type { Message } from "@/lib/chat";
import { axisTicks, formatMs, formatShare, latencyOf } from "@/lib/latency";

type Bar = { id: string; kind: string; label: string; startMs: number; endMs: number; open?: boolean; row: number };

const KINDS = [
  { id: "llm", label: "LLM" },
  { id: "tool", label: "Tool" },
  { id: "guard", label: "Guardrails" },
] as const;

/** The time since a running turn started, updated four times a second. */
function useElapsed(since: number | undefined): number {
  const [now, setNow] = useState(0);
  useEffect(() => {
    if (since === undefined) return;
    const timer = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(timer);
  }, [since]);
  return since === undefined ? 0 : Math.max(0, now - since);
}

/** A flame graph of one turn: the turn, its trips, and the steps in each, over time. */
export function LatencyTab({ message }: { message?: Message }) {
  const trace = message?.trace;
  const running = trace?.status === "running";
  const elapsed = useElapsed(running ? message?.createdAt : undefined);
  const [activeId, setActiveId] = useState<string | null>(null);

  if (!trace) return <p className="muted">Send a message, or select a reply, to see where its time went.</p>;
  const { totalMs, trips, lanes, otherMs } = latencyOf(trace, elapsed);
  if (trips.length === 0) return <p className="muted">{running ? "Waiting for the first step..." : "No steps ran in this turn."}</p>;

  const spans = trips.flatMap((t) => t.spans);
  const bars: Bar[] = [
    { id: "turn", kind: "group", label: "Turn", startMs: 0, endMs: totalMs, row: 0 },
    ...trips.map((t) => ({ ...t, kind: "group", row: 1 })),
    ...spans.map((s) => ({ ...s, row: 2 + s.lane })),
  ];
  const active = bars.find((b) => b.id === activeId);
  const slowest = spans.reduce((a, b) => (b.endMs - b.startMs > a.endMs - a.startMs ? b : a));
  const describe = (b: Bar) => {
    const ms = b.endMs - b.startMs;
    const state = b.open ? (running ? ", still running" : ", didn't finish") : "";
    return `${formatMs(ms)}, ${formatShare(ms, totalMs)} of the turn, started at +${formatMs(b.startMs)}${state}`;
  };
  const at = (ms: number) => `${totalMs > 0 ? (ms / totalMs) * 100 : 0}%`;
  const hover = (id: string) => ({
    onMouseEnter: () => setActiveId(id),
    onMouseLeave: () => setActiveId(null),
  });

  return (
    <div className="latency">
      <div className="latency-head">
        <span aria-live="off">
          {active ? (
            <>
              <strong>{active.label}</strong> <span className="muted">{describe(active)}</span>
            </>
          ) : (
            <>
              <strong>{formatMs(totalMs)}</strong>{" "}
              <span className="muted">
                {running ? "so far" : "total"} · slowest step: {slowest.label}, {formatMs(slowest.endMs - slowest.startMs)}
              </span>
            </>
          )}
        </span>
        <span className="legend small muted">
          {KINDS.filter((k) => spans.some((s) => s.kind === k.id)).map((k) => (
            <Fragment key={k.id}>
              <span className={`swatch ${k.id}`} /> {k.label}
            </Fragment>
          ))}
        </span>
      </div>

      <div className="flame" role="group" aria-label="Flame graph of the turn's latency" style={{ height: 20 + (2 + lanes) * 24 }}>
        {axisTicks(totalMs).map((t) => (
          <span key={t} className={t / totalMs > 0.93 ? "flame-tick last" : "flame-tick"} style={{ left: at(t) }}>
            <span>{t === 0 ? "0" : formatMs(t)}</span>
          </span>
        ))}
        {bars.map((b) => (
          <button
            key={b.id}
            type="button"
            className={`flame-bar ${b.kind}${b.open ? " open" : ""}${b.id === activeId ? " active" : ""}`}
            style={{ left: at(b.startMs), width: at(b.endMs - b.startMs), top: 20 + b.row * 24 }}
            aria-label={`${b.label}: ${describe(b)}`}
            onFocus={() => setActiveId(b.id)}
            onBlur={() => setActiveId(null)}
            {...hover(b.id)}
          >
            <span>
              {b.label} · {formatMs(b.endMs - b.startMs)}
            </span>
          </button>
        ))}
      </div>

      <table>
        <thead>
          <tr>
            <th>Step</th>
            <th className="num">Start</th>
            <th className="num">Latency</th>
            <th className="num">Share</th>
          </tr>
        </thead>
        <tbody>
          {trips.map((t) => (
            <Fragment key={t.id}>
              {!t.guard && (
                <tr className={t.id === activeId ? "trip active" : "trip"} {...hover(t.id)}>
                  <td>{t.label}</td>
                  <td className="num">+{formatMs(t.startMs)}</td>
                  <td className="num">{formatMs(t.endMs - t.startMs)}</td>
                  <td className="num">{formatShare(t.endMs - t.startMs, totalMs)}</td>
                </tr>
              )}
              {t.spans.map((s) => (
                <tr key={s.id} className={s.id === activeId ? "active" : undefined} {...hover(s.id)}>
                  <td className={t.guard ? undefined : "nested"}>
                    <span className={`swatch ${s.kind}`} /> {s.label}
                    {s.open && <span className="muted"> · {running ? "running" : "didn't finish"}</span>}
                  </td>
                  <td className="num">+{formatMs(s.startMs)}</td>
                  <td className="num">{formatMs(s.endMs - s.startMs)}</td>
                  <td className="num">{formatShare(s.endMs - s.startMs, totalMs)}</td>
                </tr>
              ))}
            </Fragment>
          ))}
          <tr>
            <td className="muted">Between steps (the harness&apos;s own work)</td>
            <td className="num">-</td>
            <td className="num">{formatMs(otherMs)}</td>
            <td className="num">{formatShare(otherMs, totalMs)}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
