import { describe, expect, it } from "vitest";
import {
  assessHarakah,
  boundaryBasmala,
  createHifdhSequence,
  HeadFrames,
  loadReferenceIndex,
  PosteriorFrames,
} from "../src/engine/index.js";
import type { PositionEvent, WordRef } from "../src/engine/events.js";
import { createEngine } from "../src/runtime/session.js";
import { loadNodeModel } from "../src/runtime/node.js";
import { fileURLToPath } from "node:url";
import { syntheticFixture } from "./fixtures/synthetic.js";
import type { EngineEvent } from "../src/engine/events.js";
import { readFileSync } from "node:fs";

const index = loadReferenceIndex(
  JSON.parse(
    readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8"),
  ),
);
const w = (surah: number, ayah: number, word: number) => ({
  surah,
  ayah,
  word,
});
function lock(start: WordRef, end = start, timeMs = 800): PositionEvent {
  return {
    type: "position",
    v: 1,
    state: "locked",
    timeMs,
    referenceVersion: index.version,
    expected: end,
    observed: [
      {
        word: end,
        span: { start, end },
        confidence: 0.94,
        per: 0.02,
        cost: 0.01,
      },
    ],
  };
}
describe("strict Hifdh sequence", () => {
  for (const distant of [w(3, 3, 1), w(2, 200, 1)])
    it("keeps the original sequence at " + JSON.stringify(distant), () => {
      const s = createHifdhSequence(index),
        first = w(2, 4, 1),
        last = w(2, 4, 3);
      expect(
        s.push({ ...lock(first), state: "ambiguous" }).at(-1),
      ).toMatchObject({ hifdh: { anchor: null, accepted: false } });
      expect(s.push(lock(first, last)).at(-1)).toMatchObject({
        hifdh: { anchor: first, last, next: w(2, 4, 4) },
      });
      expect(s.push(lock(distant)).at(-1)).toMatchObject({
        hifdh: { accepted: false, observed: distant },
      });
      const second = { ...distant, word: 2 };
      const errors = s.push(lock(distant, second));
      expect(errors[0]).toMatchObject({
        state: "confirmed",
        subtype: "passage_deviation",
        location: w(2, 4, 4),
      });
      expect(s.push(lock(distant, { ...distant, word: 3 }))).toHaveLength(1);
      expect(
        s.push({ ...lock(distant), state: "lost", observed: [] }).at(-1),
      ).toMatchObject({ hifdh: { anchor: first, next: w(2, 4, 4) } });
      const back = s.push(lock(w(2, 4, 4), w(2, 4, 5)));
      expect(back[0]).toMatchObject({ state: "resolved" });
      expect(back.at(-1)).toMatchObject({
        hifdh: { anchor: first, accepted: true, last: w(2, 4, 5) },
      });
      expect(s.push(lock(first, w(2, 4, 2))).at(-1)).toMatchObject({
        hifdh: { occurrence: 2, accepted: true },
      });
      expect(s.end().at(-1)).toMatchObject({ hifdh: { state: "finished" } });
      expect(
        createHifdhSequence(index).push(lock(distant)).at(-1),
      ).toMatchObject({ hifdh: { anchor: distant } });
    });
  it("reports a nearby whole-ayah omission and keeps the missing ayah concealed", () => {
    const sequence = createHifdhSequence(index);
    sequence.push(lock(w(36, 1, 1), w(36, 2, 2)));
    const later = syntheticFixture(index, {
      id: "skip",
      from: w(36, 5, 1),
      to: w(36, 5, 3),
    });
    for (const cell of later.evidence) sequence.hear(cell);
    const result = sequence.push(lock(w(36, 5, 1), w(36, 5, 3)));
    expect(result).toContainEqual(
      expect.objectContaining({
        state: "confirmed",
        errorClass: "skipped_passage",
        location: w(36, 3, 1),
      }),
    );
    expect(result.at(-1)).toMatchObject({
      hifdh: { accepted: false, last: w(36, 2, 2), next: w(36, 3, 1) },
    });
  });
  it("allows a local skip without crediting the intervening word", () => {
    const s = createHifdhSequence(index);
    s.push(lock(w(2, 4, 1), w(2, 4, 3)));
    expect(s.push(lock(w(2, 4, 5)))).toMatchObject([
      { hifdh: { accepted: true, last: w(2, 4, 5) } },
    ]);
  });
  it("consumes a whole Basmala only at an eligible seam and replays an incomplete prefix", () => {
    const seam = boundaryBasmala(index),
      words = index.words.filter((x) => x.surah === 1 && x.ayah === 1);
    const form = index.phonemes.slice(words[0].start, words.at(-1)!.end);
    const data = [...form].map((p, i) => ({
      inventory: index.inventoryId,
      frameMs: 40,
      phonemes: [{ p, start: i, end: i, conf: 0.99 }],
    }));
    expect(data.flatMap((e) => seam.push(e, false))).toEqual(data);
    expect(
      data.flatMap((e) => seam.push(e, true)).flatMap((e) => e.phonemes),
    ).toEqual([]);
    expect(seam.push(data[0], true)).toEqual([]);
    expect(seam.flush()).toEqual([data[0]]);
    const tawbah = createHifdhSequence(index);
    const last = index.words.filter((x) => x.surah === 8).at(-1)!;
    tawbah.push(lock(last));
    expect(tawbah.atSurahSeam).toBe(false);
  });
});

describe("strict SDK sessions with injected, time-ordered phonemes", () => {
  for (const foreign of [w(3, 3, 1), w(2, 120, 1)])
    it(
      "judges a distant continuation and reacquires locally " +
        JSON.stringify(foreign),
      async () => {
        const tiny = fileURLToPath(
          new URL("./fixtures/tiny-v2", import.meta.url),
        );
        const engine = createEngine({
          reference: index,
          model: await loadNodeModel(tiny),
        });
        const session = engine.startFreeRecitation({ hint: w(36, 1, 1) });
        let base = 0;
        function feed(from: WordRef, to: WordRef) {
          const out: EngineEvent[] = [];
          let next = base;
          for (const chunk of syntheticFixture(index, {
            id: "strict",
            from,
            to,
            chunkSize: 3,
          }).evidence) {
            const ph = chunk.phonemes.map((p) => ({
              ...p,
              start: p.start + base,
              end: p.end + base,
            }));
            next = Math.max(next, (ph.at(-1)?.end ?? base) + 3);
            out.push(...session.pushEvidence({ ...chunk, phonemes: ph }));
          }
          base = next;
          return out;
        }
        const accepted = (events: EngineEvent[]) =>
          events.filter(
            (e): e is PositionEvent =>
              e.type === "position" && !!e.hifdh?.accepted,
          );
        const opening = accepted(feed(w(2, 4, 1), w(2, 5, 8)));
        expect(opening[0]?.hifdh?.anchor).toEqual(w(2, 4, 1));
        const excursion = feed(foreign, {
          ...foreign,
          ayah: foreign.ayah + 1,
          word: 4,
        });
        expect(
          accepted(excursion).every(
            (e) => e.hifdh!.last!.surah === 2 && e.hifdh!.last!.ayah <= 5,
          ),
        ).toBe(true);
        const deviation = excursion.find(
          (e) =>
            e.type === "checker" &&
            e.subtype === "passage_deviation" &&
            e.state === "confirmed",
        );
        expect(deviation).toMatchObject({ location: w(2, 6, 1) });
        const back = [
          ...feed(w(2, 6, 1), w(2, 7, 12)),
          ...session.endEvidence(),
        ];
        expect(
          back.some(
            (e) =>
              e.type === "checker" &&
              e.subtype === "passage_deviation" &&
              e.state === "resolved",
          ),
        ).toBe(true);
        expect(accepted(back).at(-1)?.hifdh).toMatchObject({
          anchor: w(2, 4, 1),
          last: w(2, 7, 12),
        });
      },
    );
});

function acoustic(
  expected: string,
  heard: string,
  snr = 18,
  forms?: string[],
  truncate = false,
  width = 1,
  confidence = 0.99,
  conflictingHead = false,
) {
  const tokens = ["ب", "ت", "ر", "a", "i", "u"],
    ids = new Map(tokens.map((p, i) => [p, i + 1]));
  const sequence = [...heard].flatMap((p) => Array(width).fill(ids.get(p)!));
  const vocab = tokens.length + 1,
    post = new PosteriorFrames(tokens.length);
  const rows = sequence.flatMap((id) =>
    Array.from({ length: vocab }, (_, i) => (i === id ? 0.994 : 0.001)),
  );
  post.append({
    startFrame: 0,
    nFrames: sequence.length,
    k: truncate ? 1 : vocab,
    ids: truncate
      ? sequence
      : sequence.flatMap(() => Array.from({ length: vocab }, (_, i) => i)),
    probs: truncate ? sequence.map(() => 0.99) : rows,
  });
  const heads = new HeadFrames();
  heads.append({
    startFrame: 0,
    nFrames: sequence.length,
    vocab,
    inter1: (conflictingHead
      ? rows.map((v, i) => (i % vocab === ids.get("a") ? 0.998 : 0.001))
      : rows
    ).map(Math.log),
    snr: sequence.map(() => snr),
  });
  return assessHarakah({
    word: w(2, 4, 1),
    connected: expected,
    legal: forms ?? [expected],
    frames: post,
    heads,
    ids,
    frameMs: 40,
    phones: [...heard].map((p, i) => ({
      p,
      start: i * width,
      end: (i + 1) * width - 1,
      conf: confidence,
    })),
  });
}
describe("short-vowel likelihoods on synthetic posterior rows", () => {
  for (const a of ["a", "i", "u"])
    for (const b of ["a", "i", "u"])
      if (a !== b)
        it(a + " heard as " + b, () => {
          expect(acoustic("ب" + a + "ت", "ب" + b + "ت")[0]).toMatchObject({
            expected: a,
            heard: b,
            result: "candidate",
          });
        });
  it("scores an extra or omitted vowel between stable consonants", () => {
    expect(acoustic("بت", "بiت")[0]).toMatchObject({
      expected: "",
      heard: "i",
      result: "candidate",
    });
    expect(acoustic("بaت", "بت")[0]).toMatchObject({
      expected: "a",
      heard: "",
      result: "candidate",
    });
  });
  it("abstains on noisy evidence, a legal alternative, missing rows and a word ending", () => {
    expect(acoustic("بaت", "بiت", 1)[0].result).toBe("abstain");
    expect(acoustic("بaت", "بiت", 18, ["بaت", "بiت"])[0].result).toBe(
      "agreement",
    );
    expect(acoustic("بaت", "بiت", 18, undefined, true)).toEqual([]);
    expect(acoustic("بتa", "بت")).not.toContainEqual(
      expect.objectContaining({ expected: "a", result: "candidate" }),
    );
    expect(acoustic("بaت", "بaت")[0].result).toBe("agreement");
  });
  it("requires reliable consonants and corroborating heads across different phone durations", () => {
    expect(acoustic("بaت", "بiت", 18, undefined, false, 3)[0].result).toBe(
      "candidate",
    );
    expect(acoustic("بaت", "بiت", 18, undefined, false, 1, 0.3)).toEqual([]);
    expect(
      acoustic("بaت", "بiت", 18, undefined, false, 1, 0.99, true)[0].result,
    ).toBe("abstain");
  });
  it("keeps two distinct vowel sites in one word", () => {
    expect(
      acoustic("بaتiر", "بuتaر")
        .filter((s) => s.result === "candidate")
        .map((s) => s.site),
    ).toEqual([1, 3]);
  });
});
