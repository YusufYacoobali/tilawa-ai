import { describe, expect, it } from "vitest";
import { fileURLToPath } from "node:url";
import { readFileSync } from "node:fs";
import { loadReferenceIndex } from "../src/engine/reference.js";
import {
  vowelDecisions,
  type VowelEvidence,
} from "../src/engine/checker-harakah.js";
import { createEngine } from "../src/session.js";
import { loadNodeModel } from "../src/runtime/node.js";
import type { CheckerEvent } from "../src/engine/events.js";

const word = { surah: 2, ayah: 4, word: 9 };
const sample: VowelEvidence = {
  word,
  site: 4,
  expected: "i",
  heard: "u",
  intervalMs: [100, 240],
  greedy: "u",
  margin: 7,
  scores: [8, 6, 7, 0],
  earlyMargin: 4,
  result: "candidate",
  reliable: true,
  flankConfidence: 0.98,
};

describe("ordinary short vowel decisions", () => {
  it("separates sites, rechecks incomplete visits, and retains correction history", () => {
    const d = vowelDecisions();
    const [pending] = d.assess(sample, false, 1, 240);
    expect(pending.state).toBe("suspected");
    const [confirmed] = d.assess(sample, true, 1, 280);
    expect(confirmed).toMatchObject({
      state: "confirmed",
      id: pending.id,
      vowelSite: 4,
    });
    expect(d.assess(sample, true, 1, 320)).toEqual([]);
    expect(d.assess({ ...sample, site: 1 }, true, 1, 330).at(-1)?.id).not.toBe(
      pending.id,
    );
    const [resolved] = d.assess(
      { ...sample, intervalMs: [500, 620], result: "agreement", heard: "i" },
      true,
      2,
      640,
    );
    expect(resolved).toMatchObject({
      id: pending.id,
      state: "resolved",
      occurrence: 1,
    });
    const again = d.assess({ ...sample, intervalMs: [800, 940] }, true, 3, 960);
    expect(again.at(-1)).toMatchObject({ state: "confirmed", occurrence: 3 });
    expect(again[0].id).not.toBe(pending.id);
    expect(d.mistakes(false)).toHaveLength(2);
    expect(d.mistakes(true)).toHaveLength(3);
  });
  it("does not confirm uncertain candidates on stop or silence", () => {
    const d = vowelDecisions();
    const [p] = d.assess({ ...sample, reliable: false }, true, 1, 240);
    expect(d.finish(12000)).toMatchObject([{ id: p.id, state: "uncertain" }]);
    expect(d.mistakes(true)).toEqual([]);
  });
  it("emits on the final spoken word in the standard session, identically with and without the diagnostic tap", async () => {
    const index = loadReferenceIndex(
      JSON.parse(
        readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8"),
      ),
    );
    const model = await loadNodeModel(
      fileURLToPath(new URL("./fixtures/tiny-v2", import.meta.url)),
    );
    const engine = createEngine({ reference: index, model });
    try {
      const replay = (trace: boolean) => {
        const log: VowelEvidence[] = [];
        const s = engine.startFreeRecitation({
          hint: { ...word, word: 1 },
          ...(trace && { onVowelEvidence: (e: VowelEvidence) => log.push(e) }),
        });
        expect(s.capabilities.checkerSupported).toContain("short_vowel");
        const events: CheckerEvent[] = [];
        s.subscribe((e) => {
          if (e.type === "checker" && e.errorClass === "short_vowel")
            events.push(e);
        });
        const tokens = [...index.tokens],
          size = tokens.length + 1;
        let n = 0;
        for (const w of index.words.filter(
          (w) => w.surah === 2 && w.ayah === 4 && w.word <= word.word,
        )) {
          const form = index.phonemes.slice(w.start, w.end);
          for (const p of [...form].map((p, i) =>
            w.word === word.word && i === 4 ? "u" : p,
          )) {
            const id = tokens.indexOf(p) + 1;
            const rank = Array.from({ length: size }, (_, i) => i).sort(
              (a, b) => Number(b === id) - Number(a === id),
            );
            const prob = (i: number) => (i === id ? 0.999 : 0.001 / (size - 1));
            const row = Array.from({ length: size }, (_, i) =>
              Math.log(prob(i)),
            );
            s.pushEvidence({
              inventory: index.inventoryId,
              frameMs: 40,
              decodedTo: n + 1,
              phonemes: [{ p, start: n, end: n, conf: 0.999 }],
              posteriors: {
                k: size,
                nFrames: 1,
                startFrame: n,
                ids: rank,
                probs: rank.map(prob),
              },
              heads: {
                startFrame: n,
                nFrames: 1,
                vocab: size,
                inter1: row,
                snr: [24],
              },
            });
            n++;
          }
        }
        s.endEvidence();
        expect(events.filter((e) => e.state === "confirmed")).toMatchObject([
          { location: word, vowelSite: 4, expected: "i", observed: "u" },
        ]);
        expect(log.length > 0).toBe(trace);
        s.dispose();
        return events;
      };
      expect(replay(false)).toEqual(replay(true));
    } finally {
      await model.backend.release?.();
    }
  });
});

it("does not reopen an earlier occurrence after its independently spoken correction", () => {
  const d = vowelDecisions();
  d.assess(sample, true, 1, 240);
  d.assess(
    { ...sample, heard: "i", result: "agreement", intervalMs: [460, 620] },
    true,
    2,
    640,
  );
  expect(d.assess(sample, true, 1, 680)).toEqual([]);
  for (let i = 0; i < 1200; i++) {
    const t = 700 + i * 160;
    expect(
      d.assess(
        {
          ...sample,
          heard: "i",
          result: "agreement",
          intervalMs: [t, t + 120],
        },
        true,
        2,
        t + 120,
      ),
    ).toEqual([]);
  }
  expect(d.mistakes(false)).toEqual([]);
  expect(d.mistakes(true)).toHaveLength(1);
});
