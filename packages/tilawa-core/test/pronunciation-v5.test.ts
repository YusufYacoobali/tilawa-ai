import { describe, it, expect } from "vitest";
import { fileURLToPath } from "node:url";
import { readFileSync } from "node:fs";
import { loadReferenceIndex } from "../src/engine/reference.js";
import {
  openingWordVisits,
  locatePronunciation,
} from "../src/engine/pronunciation-alignment.js";
import {
  RecentPcm,
  pronunciationReplay,
} from "../src/runtime/pronunciation-replay.js";
import { loadNodeModel } from "../src/runtime/node.js";
import { createListener } from "../src/runtime/listener.js";
import {
  vowelDecisions,
  type VowelEvidence,
} from "../src/engine/checker-harakah.js";

const fixture = () =>
  loadNodeModel(fileURLToPath(new URL("./fixtures/tiny-v2", import.meta.url)));
const sample: VowelEvidence = {
  word: { surah: 2, ayah: 4, word: 4 },
  site: 1,
  expected: "u",
  heard: "a",
  wordIntervalMs: [1200, 1800],
  intervalMs: [1240, 1480],
  greedy: "",
  margin: 2,
  scores: [2, 1, 4, 5],
  earlyMargin: 3,
  timingMargin: 4,
  localized: true,
  voicedPeak: 0.7,
  coverage: "uncertain",
  result: "abstain",
};

describe("bounded pronunciation processing", () => {
  it("preserves exact sample intervals through wraparound, rate changes and session close", () => {
    const ring = new RecentPcm();
    for (let i = 0; i < 251; i++)
      ring.append(
        Float32Array.from({ length: 10 }, (_, j) => 10 * i + j),
        100,
      );
    expect(ring.clock).toBe(25100);
    expect(ring.slice(0, 1)).toBeNull();
    expect([...ring.slice(24900, 25020)!]).toEqual(
      Array.from({ length: 12 }, (_, i) => 2490 + i),
    );
    ring.append(new Float32Array(20).fill(7), 200);
    expect(ring.slice(25050, 25150)).toBeNull();
    expect(ring.slice(25100, 25200)).toHaveLength(20);
    ring.clear();
    expect(ring.slice(25100, 25200)).toBeNull();
  });
  it("localizes a weak greedy consonant and a long vowel without a fixed 24-frame flank window", () => {
    const ids = new Map(["ب", "a", "i", "u", "ت"].map((p, i) => [p, i + 1]));
    const rows = Array.from({ length: 42 }, (_, i) => {
      const row = new Float64Array(6).fill(-9);
      row[i === 0 ? 1 : i === 41 ? 5 : 3] = -0.05;
      return row;
    });
    const found = locatePronunciation("بaت", ids, rows, 7)!;
    expect(found.spans[1]).toEqual([8, 48]);
    expect(found.supported).toBe(2);
    expect(openingWordVisits(["بaت", "تنaب"], "بiتتنuب")).toMatchObject([
      { word: 0 },
      { word: 1 },
    ]);
    expect(openingWordVisits(["بaت", "تنaب"], "زززز")).toEqual([]);
  });
  it("does not turn a provisional-only correction into a historical confirmed error", () => {
    const d = vowelDecisions();
    d.assess(
      { ...sample, result: "candidate", reliable: false },
      true,
      1,
      2000,
    );
    const resolved = d.assess(
      {
        ...sample,
        result: "agreement",
        heard: "u",
        reliable: true,
        intervalMs: [3100, 3240],
      },
      true,
      2,
      3400,
    );
    expect(resolved[0].state).toBe("uncertain");
    expect(d.mistakes(true)).toEqual([]);
  });
  it("shares model weights across independent listeners and cancels busy, stale and superseded requests", async () => {
    const model = await fixture();
    try {
      const ref = loadReferenceIndex(
        JSON.parse(
          readFileSync(
            new URL("../assets/ref-v3.json", import.meta.url),
            "utf8",
          ),
        ),
      );
      const replay = pronunciationReplay(model, ref);
      const pcm = Float32Array.from(
        { length: 16000 },
        (_, i) => Math.sin(i * 0.13) * 0.1,
      );
      const live = createListener(model, { posteriors: true }),
        control = createListener(model, { posteriors: true });
      expect(await live.push(pcm, 16000)).toEqual(
        await control.push(pcm, 16000),
      );
      replay.append(pcm, 16000);
      replay.append(pcm, 16000);
      let certified = 0;
      const decide = () => {
        certified++;
        return [];
      };
      replay.observe(sample, 1, true, decide);
      expect(replay.pending).toBe(true);
      expect(await replay.step(false)).toEqual([]);
      expect(await live.push(pcm, 16000)).toEqual(
        await control.push(pcm, 16000),
      );
      replay.observe(
        { ...sample, result: "agreement", reliable: true, heard: "u" },
        2,
        true,
        decide,
      );
      expect(replay.pending).toBe(false);
      replay.append(pcm, 16000);
      replay.observe(
        { ...sample, wordIntervalMs: [2120, 2680] },
        3,
        true,
        decide,
      );
      expect(replay.pending).toBe(true);
      expect(await replay.step(true)).toEqual([]);
      expect(replay.pending).toBe(false);
      replay.close();
      replay.observe(sample, 4, true, decide);
      expect(replay.pending).toBe(false);
      expect(certified).toBe(0);
    } finally {
      await model.backend.release();
    }
  });
});
