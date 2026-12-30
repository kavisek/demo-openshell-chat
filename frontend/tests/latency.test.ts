import assert from "node:assert/strict";
import { describe, test } from "node:test";

import type { LlmCall, ToolRun, Trace } from "../src/lib/chat.ts";
import { axisTicks, formatMs, formatShare, latencyOf } from "../src/lib/latency.ts";

const call = (n: number, startedMs: number, durationMs?: number): LlmCall => ({
  call: n, model: "m", startedMs, durationMs, thinking: "", toolCalls: [],
});
const tool = (id: string, startedMs: number, durationMs?: number, output = "ok"): ToolRun => ({
  id, name: "shell", input: {}, startedMs, durationMs, output,
});
const trace = (t: Partial<Trace>): Trace => ({ status: "done", calls: [], tools: [], ...t });

describe("latencyOf", () => {
  test("groups each model call with its tools, and keeps checks apart", () => {
    const got = latencyOf(trace({
      durationMs: 1000,
      guardrails: [
        { stage: "input", startedMs: 0, durationMs: 100 },
        { stage: "output", startedMs: 850, durationMs: 150 },
      ],
      calls: [call(1, 110, 200), call(2, 599, 251)],
      tools: [tool("a", 310, 290, "sandbox: chat-x (created)\nexit_code: 0")],
    }));
    assert.deepEqual(
      got.trips.map((t) => [t.label, t.startMs, t.endMs, t.spans.map((s) => s.label)]),
      [
        ["Guardrails", 0, 100, ["Message check"]],
        ["Trip 1", 110, 600, ["LLM call 1", "shell (new sandbox)"]],
        ["Trip 2", 599, 850, ["LLM call 2"]],
        ["Guardrails", 850, 1000, ["Answer check"]],
      ],
    );
    assert.equal(got.lanes, 1);
    assert.equal(got.otherMs, 10);
  });

  test("puts overlapping steps on their own lanes, and counts their time once", () => {
    const got = latencyOf(trace({
      durationMs: 500,
      calls: [call(1, 0, 100), call(2, 200, 100)], // Call 2 runs inside tool a.
      tools: [tool("a", 100, 300), tool("b", 100, 50)],
    }));
    assert.equal(got.trips.length, 1);
    assert.deepEqual(got.trips[0].spans.map((s) => [s.id, s.lane]), [
      ["llm-1", 0], ["tool-a", 0], ["tool-b", 1], ["llm-2", 1],
    ]);
    assert.deepEqual([got.lanes, got.otherMs], [2, 100]);
  });

  test("extends a running step to now", () => {
    const got = latencyOf(trace({ status: "running", calls: [call(1, 50)] }), 900);
    assert.deepEqual([got.totalMs, got.trips[0].endMs, got.trips[0].spans[0].open], [900, 900, true]);
  });

  test("handles a stopped turn and a turn with no steps", () => {
    const stopped = latencyOf(trace({ status: "stopped", calls: [call(1, 0, 40), call(2, 60)] }), 9999);
    assert.deepEqual([stopped.totalMs, stopped.trips[1].spans[0].endMs], [60, 60]);
    assert.deepEqual(latencyOf(trace({})), { totalMs: 0, trips: [], lanes: 0, otherMs: 0 });
  });
});

test("axisTicks picks round steps", () => {
  assert.deepEqual(axisTicks(3500), [0, 1000, 2000, 3000]);
  assert.deepEqual(axisTicks(0), [0]);
  for (const ms of [1, 7, 99, 100, 640, 1000, 4999, 5000, 12345, 90000]) {
    const n = axisTicks(ms).length;
    assert.ok(n >= 2 && n <= 5, `${ms}: ${n}`);
  }
});

test("formats times and shares", () => {
  assert.deepEqual([0, 640, 999.6, 1234, 9999, 12345].map(formatMs), ["0 ms", "640 ms", "1.00 s", "1.23 s", "10.0 s", "12.3 s"]);
  assert.deepEqual([formatShare(1, 1000), formatShare(250, 1000), formatShare(0, 1000), formatShare(1, 0)], ["<1%", "25%", "0%", "-"]);
});
