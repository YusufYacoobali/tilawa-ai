// Hafs internal short vowels. All competing pronunciations use the same acoustic interval.
import { align } from "./align.js";
import { ctcNll, type PosteriorFrames } from "./ctc.js";
import type { DecodedPhoneme } from "./evidence.js";
import type { CheckerEvent, WordRef } from "./events.js";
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
  timingMargin?: number | null;
  timingVsAbsence?: number | null;
  separation?: number;
  flankConfidence?: number;
  reliable?: boolean;
  reasons?: string[];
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
  reject?: (site: number, reason: string) => void;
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
    if (!consonant(connected[next])) continue;
    const a = mapping.get(left),
      b = mapping.get(next);
    if (a === undefined || b === undefined || b <= a || b - a > 2) {
      input.reject?.(left + 1, "consonant alignment");
      continue;
    }
    const l = phones[a],
      r = phones[b],
      from = l.start,
      to = r.end + 1;
    if (from < frames.startFrame || to > frames.endFrame || to - from > 24) {
      input.reject?.(left + 1, "incomplete or wide frame window");
      continue;
    }
    const flank = Math.min(l.conf, r.conf);
    // A lower-confidence greedy consonant can still be localized by its timing spike.
    const timingPeak = (p: DecodedPhoneme) => {
      let peak = 0;
      for (let f = 2 * p.start; f < 2 * (p.end + 1); f++)
        peak = Math.max(
          peak,
          Math.exp(heads.timingRow(f)?.[ids.get(p.p)!] ?? -Infinity),
        );
      return peak;
    };
    if (
      flank < 0.7 &&
      !(
        flank >= 0.45 &&
        [l, r].every((p) => p.conf >= 0.7 || timingPeak(p) >= 0.8)
      )
    ) {
      input.reject?.(left + 1, "weak consonant flanks");
      continue;
    }
    const greedy = heard.slice(a + 1, b);
    if (!vowels.includes(greedy as ShortVowel)) {
      input.reject?.(left + 1, "unlocalized intervening phonemes");
      continue;
    }
    const expected = connected.slice(left + 1, next) as ShortVowel;
    // Identical consonants need two distinct acoustic spikes with an intervening vowel.
    if (l.p === r.p && (!greedy || !expected || b !== a + 2)) continue;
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
    const stable = legal.every((form) => {
      if (form === connected) return true;
      const ops = align(connected, form).filter(
        (op) => op.op !== "ins" && op.refAt >= left && op.refAt <= next,
      );
      return (
        ops.length === next - left + 1 &&
        ops.every(
          (op, i) =>
            op.op === "match" &&
            ops[0].op === "match" &&
            op.obsAt === ops[0].obsAt + i,
        )
      );
    });
    const clean = (heads.stats(from, to).snr ?? -Infinity) >= 8;
    const separation = scores[rank[1]] - scores[h];
    const agrees = legalIds.includes(h);
    let timingMargin: number | null = null;
    let timingBest: number | null = null,
      timingLead = 0,
      timingVsAbsence: number | null = null;
    if (
      (!agrees || separation < 2) &&
      heads.timingRow(2 * from) &&
      heads.timingRow(2 * to - 1)
    ) {
      const timingScores = vowels.map((v) =>
        ctcNll(
          (f) => heads.timingRow(f)!,
          [...(l.p + v + r.p)].map((p) => ids.get(p)!),
          2 * from,
          2 * to,
        ),
      );
      timingVsAbsence = timingScores[0] - timingScores[h];
      timingBest = timingScores.indexOf(Math.min(...timingScores));
      timingLead =
        Math.min(...legalIds.map((i) => timingScores[i])) -
        timingScores[timingBest];
      timingMargin =
        Math.min(...legalIds.map((i) => timingScores[i])) - timingScores[h];
    }
    const legacy =
      margin >= 3 &&
      separation >= 2 &&
      (earlyMargin ?? 0) > 0 &&
      (heardVowel === greedy || (!!heardVowel && margin >= 5));
    const corroborated =
      !!expected &&
      !!heardVowel &&
      heardVowel === greedy &&
      margin >= 2 &&
      separation >= 1.8 &&
      (timingMargin ?? 0) >= 3;
    const alternate =
      agrees &&
      expected &&
      stable &&
      clean &&
      timingBest !== null &&
      vowels[timingBest] &&
      !legalIds.includes(timingBest) &&
      timingLead >= 4 &&
      scores[timingBest] - scores[h] <= 1.5 &&
      early[timingBest] !== null &&
      legalIds.every(
        (i) => early[i] !== null && early[i]! - early[timingBest!]! >= 2,
      )
        ? timingBest
        : null;
    // An explicit nonblank vowel spike with matching duration-head support can distinguish
    // an actually voiced vowel from deletion, even when the blank-heavy final CTC head cannot.
    const voiced =
      !!expected &&
      !!heardVowel &&
      greedy === heardVowel &&
      rank[1] === 0 &&
      b === a + 2 &&
      phones[a + 1].conf >= 0.7 &&
      (timingVsAbsence ?? 0) >= 4 &&
      Math.min(
        ...rank
          .filter((i) => i !== 0 && i !== h)
          .map((i) => scores[i] - scores[h]),
      ) >= 3 &&
      (timingMargin ?? 0) >= 4 &&
      separation >= 1;
    const resultKind =
      alternate !== null
        ? "candidate"
        : agrees
          ? "agreement"
          : stable && clean && (legacy || corroborated || voiced)
            ? "candidate"
            : "abstain";
    const reasons = [];
    if (!stable) reasons.push("context-sensitive legal forms");
    if (!clean) reasons.push("low signal");
    if (!agrees && margin < 3) reasons.push("final margin");
    if (separation < 2) reasons.push("runner-up separation");
    if (!agrees && (earlyMargin ?? 0) <= 0)
      reasons.push("intermediate disagreement");
    if (flank < 0.7) reasons.push("weak greedy flank");
    // These heads share an encoder. Use agreement as a veto, never multiply them as independent probabilities.
    const reliable =
      alternate === null &&
      stable &&
      clean &&
      flank >= 0.7 &&
      greedy === heardVowel &&
      (agrees
        ? separation >= 2
        : !!expected &&
          !!heardVowel &&
          margin >= 4 &&
          (earlyMargin ?? 0) >= 1 &&
          ((separation >= 3 && (timingMargin === null || timingMargin >= 1)) ||
            (separation >= 2 && (timingMargin ?? 0) >= 5) ||
            voiced));
    result.push({
      word,
      site: left + 1,
      expected,
      heard: alternate === null ? heardVowel : vowels[alternate],
      greedy,
      intervalMs: [from * frameMs, to * frameMs],
      margin: alternate === null ? margin : scores[h] - scores[alternate],
      scores,
      earlyMargin:
        alternate === null
          ? earlyMargin
          : Math.min(...legalIds.map((i) => early[i]!)) - early[alternate]!,
      result: resultKind,
      timingVsAbsence,
      timingMargin: alternate === null ? timingMargin : timingLead,
      separation,
      flankConfidence: flank,
      reliable,
      reasons,
    });
  }
  return result;
}

// The acoustic interval distinguishes two recitations of the same site even when
// a streaming alignment moves a flank by a frame. Only a separate visit can correct it.
export function vowelDecisions() {
  const sites = new Map<
    string,
    { interval: [number, number]; event: CheckerEvent }
  >();
  const latest = new Map<string, CheckerEvent>();
  const retired = new Map<string, number>();
  let serial = 0;
  function assess(
    sample: VowelEvidence,
    complete: boolean,
    occurrence: number,
    timeMs: number,
  ): CheckerEvent[] {
    const { word, site, expected, heard, intervalMs } = sample;
    const key = [word.surah, word.ayah, word.word, site].join("/");
    if (intervalMs[0] < (retired.get(key) ?? -1)) return [];
    const previous = sites.get(key);
    const same =
      previous &&
      intervalMs[0] < previous.interval[1] &&
      previous.interval[0] < intervalMs[1];
    const out: CheckerEvent[] = [];
    const change = (event: CheckerEvent, state: CheckerEvent["state"]) => {
      const next = { ...event, state, timeMs };
      latest.set(next.id, next);
      out.push(next);
      return next;
    };
    if (
      sample.result === "agreement" &&
      complete &&
      sample.reliable &&
      previous &&
      (!same || previous.event.state === "suspected") &&
      intervalMs[1] >= previous.interval[1]
    ) {
      change(previous.event, same ? "uncertain" : "resolved");
      retired.set(key, previous.interval[1]);
      if (retired.size > 256) retired.delete(retired.keys().next().value!);
      sites.delete(key);
    }
    if (sample.result !== "candidate") return out;
    if (previous && !same && intervalMs[0] < previous.interval[1]) return out;
    if (previous && same && previous.event.state === "confirmed") return out;
    if (
      previous &&
      (!same || previous.event.observed !== heard) &&
      previous.event.state === "suspected"
    )
      change(previous.event, "uncertain");
    let event =
      previous && same && previous.event.observed === heard
        ? previous.event
        : undefined;
    if (!event) {
      event = change(
        {
          type: "checker",
          v: 1,
          id: "harakah-" + ++serial,
          location: word,
          timeMs,
          state: "suspected",
          errorClass: "short_vowel",
          vowelSite: site,
          occurrence,
          subtype: !expected
            ? "vowel_insertion"
            : !heard
              ? "vowel_omission"
              : "vowel_substitution",
          expected,
          observed: heard,
          evidenceIntervalMs: intervalMs,
          confidence: sample.flankConfidence ?? 0,
          decisionMargin: sample.margin,
        },
        "suspected",
      );
    }
    if (complete && sample.reliable) event = change(event, "confirmed");
    sites.set(key, { interval: intervalMs, event });
    return out;
  }
  return {
    assess,
    finish(timeMs: number) {
      const out: CheckerEvent[] = [];
      for (const { event } of sites.values())
        if (event.state === "suspected") {
          const e = { ...event, timeMs, state: "uncertain" as const };
          latest.set(e.id, e);
          out.push(e);
        }
      sites.clear();
      return out;
    },
    mistakes(countResolved: boolean) {
      return [...latest.values()].filter(
        (e) =>
          e.state === "confirmed" || (countResolved && e.state === "resolved"),
      );
    },
  };
}
