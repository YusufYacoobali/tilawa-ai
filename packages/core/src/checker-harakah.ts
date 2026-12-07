import { scorePronunciation } from "./pronunciation.js";
// Hafs internal short vowels. All competing pronunciations use the same acoustic interval.
import { type PosteriorFrames } from "./ctc.js";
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
  coverage?:
    | "supported"
    | "incorrect"
    | "uncertain"
    | "insufficient_audio"
    | "unsupported_context"
    | "alignment_failed";
  provenance?: "whole_word_ctc" | "local_replay";
  wordIntervalMs?: [number, number];
  hypotheses?: number;
  intermediateScores?: number[];
  timingScores?: number[];
  voicedPeak?: number;
  localized?: boolean;
  result: "agreement" | "candidate" | "abstain";
}
export type PronunciationInput = {
  trace?: import("./diagnostic.js").DiagnosticTrace;
  context?: { onset: boolean; continuation: boolean };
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
export function assessHarakah(input: PronunciationInput): VowelEvidence[] {
  return scorePronunciation(input);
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
      change(
        previous.event,
        previous.event.state === "suspected" ? "uncertain" : "resolved",
      );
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
          pronunciationSource: sample.provenance,
        },
        "suspected",
      );
    }
    if (complete && sample.reliable)
      event = change(
        {
          ...event,
          pronunciationSource: sample.provenance,
          decisionMargin: sample.margin,
          confidence: sample.flankConfidence ?? event.confidence,
        },
        "confirmed",
      );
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
