// Hafs short-vowel research channel. An independently labelled accuracy gate is
// required before candidates from this module may become production mistakes.
import { align } from "./align.js";
import type { PosteriorFrames } from "./ctc.js";
import type { DecodedPhoneme } from "./evidence.js";
import type { WordRef } from "./events.js";
import type { HeadFrames } from "./multihead.js";

const vowels = ["", "a", "i", "u"] as const;
export type ShortVowel = (typeof vowels)[number];
export interface VowelEvidence {
  word: WordRef;
  site: number;
  expected: ShortVowel;
  heard: ShortVowel;
  intervalMs: [number, number];
  greedy: string;
  /** Natural-log likelihood advantage over the best legal form on identical frames. */
  margin: number;
  scores: number[];
  earlyMargin: number | null;
  result: "agreement" | "candidate" | "abstain";
}
type Input = {
  word: WordRef;
  connected: string;
  legal: readonly string[];
  phones: readonly DecodedPhoneme[];
  ids: ReadonlyMap<string, number>;
  frames: PosteriorFrames;
  heads: HeadFrames;
  frameMs: number;
};
const consonant = (p: string) => !!p && !"aiuAIU|".includes(p);

export function assessHarakah(input: Input): VowelEvidence[] {
  const { word, connected, legal, phones, ids, frames, heads, frameMs } = input;
  if (!frames.completeInventory || !phones.length) return [];
  const heard = phones.map((p) => p.p).join("");
  const mapping = new Map(
    align(connected, heard).flatMap((op) =>
      op.op === "match" ? [[op.refAt, op.obsAt] as const] : [],
    ),
  );
  const result: VowelEvidence[] = [];
  for (let left = 0; left + 1 < connected.length; left++) {
    if (!consonant(connected[left])) continue;
    const next = vowels.includes(connected[left + 1] as ShortVowel)
      ? left + 2
      : left + 1;
    if (!consonant(connected[next]) || connected[left] === connected[next])
      continue;
    const a = mapping.get(left),
      b = mapping.get(next);
    if (a === undefined || b === undefined || b <= a || b - a > 2) continue;
    const l = phones[a],
      r = phones[b],
      from = l.start,
      to = r.end + 1;
    if (
      l.conf < 0.7 ||
      r.conf < 0.7 ||
      from < frames.startFrame ||
      to > frames.endFrame ||
      to - from > 24
    )
      continue;
    const greedy = heard.slice(a + 1, b);
    if (!vowels.includes(greedy as ShortVowel)) continue;
    const expected = connected.slice(left + 1, next) as ShortVowel;
    const scores: number[] = [],
      early: (number | null)[] = [];
    for (const v of vowels) {
      const seq = [...(l.p + v + r.p)].map((p) => ids.get(p)!);
      scores.push(frames.nll(seq, from, to));
      early.push(heads.inter1Nll(seq, from, to));
    }
    const rank = vowels.map((_, i) => i).sort((x, y) => scores[x] - scores[y]);
    const h = rank[0],
      heardVowel = vowels[h];
    if (!Number.isFinite(scores[h])) continue;
    const legalIds = vowels
      .map((v, i) =>
        legal.includes(
          connected.slice(0, left + 1) + v + connected.slice(next),
        ) || v === expected
          ? i
          : -1,
      )
      .filter((i) => i >= 0);
    const margin = Math.min(...legalIds.map((i) => scores[i])) - scores[h];
    const earlyMargin =
      early[h] == null || legalIds.some((i) => early[i] == null)
        ? null
        : Math.min(...legalIds.map((i) => early[i]!)) - early[h]!;
    // Variable boundary forms may change more than this vowel. Defer
    // contextual sites to a labelled wasl/waqf evaluation.
    const stable = legal.every((form) =>
      form.includes(connected.slice(left, next + 1)),
    );
    const clean = (heads.stats(from, to).snr ?? -Infinity) >= 8;
    const resultKind = legalIds.includes(h)
      ? "agreement"
      : stable &&
          clean &&
          margin >= 3 &&
          scores[rank[1]] - scores[h] >= 2 &&
          earlyMargin !== null &&
          earlyMargin > 0 &&
          (heardVowel === greedy || (heardVowel && margin >= 5))
        ? "candidate"
        : "abstain";
    result.push({
      word,
      site: left + 1,
      expected,
      heard: heardVowel,
      greedy,
      intervalMs: [from * frameMs, to * frameMs],
      margin,
      scores,
      earlyMargin,
      result: resultKind,
    });
  }
  return result;
}
