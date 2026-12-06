// The acoustic locator may identify what was spoken anywhere. Only this sequence
// admits positions to the live checker, the bookmark and the reader.
import type {
  CheckerEvent,
  EngineEvent,
  HifdhPosition,
  PositionEvent,
  WordRef,
} from "./events.js";
import type { PhonemeEvidence, DecodedPhoneme } from "./evidence.js";
import { alignSubstring, UNIT } from "./fuzzy.js";
import type { ReferenceIndex } from "./reference.js";

export function referenceWord(index: ReferenceIndex, key: WordRef): number {
  let lo = 0,
    hi = index.words.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1,
      w = index.words[mid];
    const order = w.surah - key.surah || w.ayah - key.ayah || w.word - key.word;
    if (!order) return mid;
    if (order < 0) lo = mid + 1;
    else hi = mid;
  }
  return -1;
}

export function createHifdhSequence(
  index: ReferenceIndex,
  declared?: { from: WordRef; to: WordRef } | null,
) {
  const words = index.words;
  const first = declared ? referenceWord(index, declared.from) : -1;
  const limit = declared ? referenceWord(index, declared.to) : words.length - 1;
  let anchor = -1,
    cursor = -1,
    occurrence = 1,
    serial = 0;
  let pending: {
    issue: CheckerEvent;
    last: number;
    confirmed: boolean;
  } | null = null;
  let state: HifdhPosition["state"] = "acquiring";
  let latest: PositionEvent | undefined;
  let advancedAt = 0,
    probedAt = 0;
  const tail: DecodedPhoneme[] = [];
  let heard = "";
  let opening = "";
  let omittedOpening: CheckerEvent | undefined;
  let openingOwed = -1;
  let waiting: PositionEvent | null = null;
  const entersAyah = (end: number) =>
    cursor >= 0 &&
    end > cursor &&
    (words[end].ayah !== words[cursor].ayah ||
      words[end].surah !== words[cursor].surah);
  // A weak local alignment can drift into the expected next ayah while the
  // speaker is actually somewhere else. Corroborate the new ayah itself.
  function fitsNewAyah(end: number) {
    const w = words[end];
    let start = end;
    while (
      start > 0 &&
      words[start - 1].surah === w.surah &&
      words[start - 1].ayah === w.ayah
    )
      start--;
    for (let wi = start; wi <= Math.min(start + 2, end); wi++) {
      if (fitsWord(wi)) return true;
      // At the immediately expected boundary, a fresh distinctive onset is
      // enough for progress. Older speech in the window cannot satisfy this check.
      if (!pending && wi === end && end === cursor + 1) {
        const offset = words[wi].start,
          onset = index.phonemes.slice(
            offset,
            Math.min(words[wi].end, offset + 4),
          );
        if (
          onset.length === 4 &&
          new Set(onset.replace(/[aiuAIU]/g, "")).size >= 2 &&
          heard.slice(-7).includes(onset)
        )
          return true;
      }
    }
    return false;
  }
  function fitsWord(wi: number) {
    const offset = words[wi].start;
    const count = Math.min(8, Math.max(6, words[wi].end - offset));
    const target = index.phonemes.slice(offset, offset + count);
    if (target.length < 4) return false;
    if (heard.includes(target)) return true;
    if (count < 7) return false;
    for (let at = 0; at + count <= heard.length; at++) {
      let differences = 0;
      for (let j = 0; j < count; j++)
        if (target[j] !== heard[at + j]) differences++;
      if (differences <= 1) return true;
    }
    return false;
  }
  // A restart inferred from a shared onset can move several words backwards.
  // Wait until the repeated word itself is acoustically supported.
  const corroborated = (end: number) =>
    !heard ||
    (end < cursor - 1 ? fitsWord(end) : !entersAyah(end) || fitsNewAyah(end));
  // A short, recognisable skip over whole ayahs can first appear as a
  // single global lock at the end of an utterance. Require evidence for two
  // words of that nearby ayah and retain the skipped sequence for correction.
  function skippedAyahs(end: number) {
    if (cursor < 0 || end <= cursor + 4 || end > cursor + 16) return false;
    const before = words[cursor],
      after = words[end],
      nextWord = words[cursor + 1];
    if (
      !nextWord ||
      after.surah !== before.surah ||
      nextWord.ayah === before.ayah ||
      after.ayah <= nextWord.ayah ||
      after.ayah > nextWord.ayah + 2
    )
      return false;
    let supported = 0;
    for (let i = end; i > cursor && words[i].ayah === after.ayah; i--) {
      if (fitsWord(i) && ++supported >= 2) return true;
    }
    return false;
  }
  const ref = (n: number): WordRef | null => {
    const w = words[n];
    return w ? { surah: w.surah, ayah: w.ayah, word: w.word } : null;
  };
  const next = () => {
    let n = cursor < 0 ? first : cursor + 1;
    while (n >= 0 && n <= limit && words[n].start === words[n].end) n++;
    return n <= limit ? ref(n) : null;
  };
  const position = (p: PositionEvent, accepted: boolean): PositionEvent => ({
    ...p,
    expected: accepted ? ref(cursor) : next(),
    relocated: undefined,
    ...(!accepted &&
      p.state === "locked" && { state: "ambiguous" as const, observed: [] }),
    hifdh: {
      state,
      anchor: ref(anchor),
      last: ref(cursor),
      next: next(),
      observed: p.observed[0]?.word ?? null,
      confidence: p.observed[0]?.confidence ?? 0,
      accepted,
      occurrence,
      deviationId: pending?.issue.id,
    },
  });
  const push = (p: PositionEvent): EngineEvent[] => {
    latest = p;
    const c = p.observed[0],
      out: EngineEvent[] = [];
    if (!c || p.hold || p.spanHold || p.state !== "locked") {
      state =
        anchor < 0
          ? "acquiring"
          : pending?.confirmed
            ? "awaiting_correction"
            : "reacquiring";
      return [position(p, false)];
    }
    const start = referenceWord(index, c.span.start),
      end = referenceWord(index, c.word);
    if (start < 0 || end < start) return [position(p, false)];
    if (anchor < 0 && (first < 0 || (start >= first && end <= limit))) {
      anchor = start;
      cursor = end;
      advancedAt = p.timeMs;
      state = "following";
      const acquired = position(p, true);
      if (c.verifiedWords?.length)
        acquired.hifdh!.verifiedWords = c.verifiedWords;
      // For an exact declared range, we can locate an opening omission only when the
      // FIRST acoustic phones already spell the later passage. A late lock alone proves nothing.
      if (
        first >= 0 &&
        start > first &&
        start - first <= 24 &&
        end > start &&
        c.per <= 0.12 &&
        opening.length >= 8 &&
        index.phonemes.startsWith(opening.slice(0, 8), words[start].start) &&
        !index.phonemes.startsWith(opening.slice(0, 8), words[first].start)
      ) {
        openingOwed = first;
        omittedOpening = {
          type: "checker",
          v: 1,
          errorClass: start - first === 1 ? "omitted_word" : "skipped_passage",
          subtype: "declared_opening",
          id: "declared-opening",
          location: ref(first)!,
          occurrence,
          timeMs: p.timeMs,
          confidence: c.confidence,
          state: "confirmed",
        };
        return [
          { ...omittedOpening, state: "suspected" },
          omittedOpening,
          acquired,
        ];
      }
      return [acquired];
    }
    // An exact declared start supplies intent even when the first acoustic match is elsewhere.
    if (anchor < 0) anchor = first;
    const at = Math.max(anchor, cursor);
    const repeatFloor = Math.max(omittedOpening ? first : anchor, at - 24);
    const local = end >= repeatFloor && end <= Math.min(limit, at + 4);
    // A global re-lock can span several already-spoken local words after an interruption.
    const recovery =
      !!pending &&
      start >= repeatFloor &&
      start <= at + 3 &&
      end >= at &&
      end <= Math.min(at + 10, limit);
    if (local || recovery) {
      if (!corroborated(end)) {
        waiting = p;
        state = pending?.confirmed ? "awaiting_correction" : "reacquiring";
        return [position(p, false)];
      }
      waiting = null;
      if (pending) {
        // A single coincidental word during a confirmed departure is not a correction.
        if (
          pending.confirmed &&
          (c.confidence < 0.15 || (end === start && end !== at + 1))
        ) {
          state = "reacquiring";
          return [position(p, false)];
        }
        out.push({ ...pending.issue, state: "resolved", timeMs: p.timeMs });
        pending = null;
      }
      if (omittedOpening && end === openingOwed && fitsWord(end)) {
        openingOwed++;
        while (
          openingOwed < anchor &&
          words[openingOwed].start === words[openingOwed].end
        )
          openingOwed++;
        if (openingOwed >= anchor) {
          out.push({ ...omittedOpening, state: "resolved", timeMs: p.timeMs });
          omittedOpening = undefined;
        }
      }
      if (end < cursor) occurrence++;
      if (end !== cursor) advancedAt = p.timeMs;
      cursor = end;
      state = "following";
      return [...out, position(p, true)];
    }
    // Reaching the end of a selected range is not an unrelated passage deviation.
    if (cursor === limit && start <= limit + 1 && end <= limit + 1)
      return [position(p, false)];
    // Only distinct words from one acoustically coherent remote run can confirm a deviation.
    waiting = null;
    const where = next();
    if (!where || c.confidence < 0.12 || c.per > 0.32 || c.cost > 0.32) {
      state = pending?.confirmed ? "awaiting_correction" : "reacquiring";
      return [position(p, false)];
    }
    if (pending?.confirmed) {
      state = "awaiting_correction";
    } else if (!pending || end < pending.last || end > pending.last + 4) {
      if (pending)
        out.push({ ...pending.issue, state: "uncertain", timeMs: p.timeMs });
      const skip = skippedAyahs(end);
      const issue: CheckerEvent = {
        type: "checker",
        v: 1,
        errorClass: skip ? "skipped_passage" : "wrong_word",
        subtype: "passage_deviation",
        id: "deviation-" + ++serial,
        state: "suspected",
        location: where,
        timeMs: p.timeMs,
        confidence: c.confidence,
        occurrence,
        heardAt: c.word,
      };
      pending = { issue, last: end, confirmed: skip };
      state = skip ? "confirmed_deviation" : "possible_mistake";
      out.push(issue);
      if (skip) out.push({ ...issue, state: "confirmed" });
    } else if (end > pending.last) {
      pending.confirmed = true;
      state = "confirmed_deviation";
      out.push({
        ...pending.issue,
        heardAt: c.word,
        confidence: c.confidence,
        timeMs: p.timeMs,
        state: "confirmed",
      });
    }
    return [...out, position(p, false)];
  };
  return {
    push,
    end(): EngineEvent[] {
      state = "finished";
      const out: EngineEvent[] = [];
      if (pending && !pending.confirmed)
        out.push({
          ...pending.issue,
          state: "uncertain",
          timeMs: latest!.timeMs,
        });
      if (latest) out.push(position(latest, false));
      return out;
    },
    hear(e: PhonemeEvidence) {
      if (anchor < 0 && opening.length < 12)
        opening = (
          opening +
          e.phonemes
            .filter((p) => p.p !== index.boundary)
            .map((p) => p.p)
            .join("")
        ).slice(0, 12);
      heard = (
        heard +
        e.phonemes
          .map((p) => p.p)
          .filter((p) => p !== index.boundary)
          .join("")
      ).slice(-36);
      if (!waiting || !heard || !e.phonemes.length) return [];
      const end = referenceWord(index, waiting.observed[0].word);
      if (!corroborated(end)) return [];
      return push({
        ...waiting,
        timeMs: (e.phonemes.at(-1)!.end + 1) * e.frameMs,
      });
    },
    // When the expected sequence stalls, test a short, *unique* remote phrase.
    // This diagnostic has no authority to move either the local search or the checker.
    inspect(e: PhonemeEvidence): EngineEvent[] {
      if (
        !index.boundary ||
        cursor < 0 ||
        pending?.confirmed ||
        this.atSurahSeam
      )
        return [];
      for (const ph of e.phonemes)
        if (ph.p !== index.boundary) {
          if (tail.length && ph.start - tail[tail.length - 1].end > 20)
            tail.length = 0;
          tail.push(ph);
          if (tail.length > 22) tail.shift();
        }
      const ph = tail.at(-1),
        time = ph ? (ph.end + 1) * e.frameMs : 0;
      if (
        !ph ||
        time - advancedAt < 600 ||
        time - probedAt < 240 ||
        tail.length < 8
      )
        return [];
      probedAt = time;
      for (let cut = 0; cut <= tail.length - 8; cut++) {
        const run = tail.slice(cut);
        if (run.some((p) => p.conf < 0.57)) continue;
        const heard = run.map((p) => p.p).join("");
        const occurrences =
          index.grams.get(heard.slice(0, index.gramSize)) ?? [];
        const matches = occurrences.filter((o) =>
          index.phonemes.startsWith(heard, o),
        );
        if (matches.length !== 1) continue;
        const at = matches[0],
          start = index.wordAt(at),
          end = index.wordAt(at + heard.length - 1);
        if (
          // The first consonant of a departure is sometimes lost. A unique interior
          // run spanning two boundaries still identifies it without moving the anchor.
          (index.words[start].start !== at &&
            (end - start < 2 || run.length < 10)) ||
          start === end ||
          (end >= cursor - 24 && start <= cursor + 4)
        )
          continue;
        const lo = words[Math.max(anchor, cursor - 3)].start,
          hi = words[Math.min(limit, cursor + 4)].end;
        const local = alignSubstring(
          index.phonemes,
          lo,
          hi,
          heard,
          (o) => words[index.wordAt(o)].start === o,
        );
        if (local && (local.cost < 2.5 * UNIT || local.per < 0.28)) continue;
        const w = ref(end)!;
        const events = push({
          type: "position",
          v: 1,
          referenceVersion: index.version,
          timeMs: time,
          state: "locked",
          expected: null,
          observed: [
            {
              word: w,
              span: { start: ref(start)!, end: w },
              confidence: Math.min(...run.map((p) => p.conf)),
              cost: 0,
              per: 0,
            },
          ],
        });
        // Both complete remote words are already distinguishable from the expected local window.
        if (
          pending &&
          !pending.confirmed &&
          at + heard.length >= words[end].end &&
          run.length >= 10 &&
          run.every((p) => p.conf >= 0.65)
        ) {
          pending.confirmed = true;
          state = "confirmed_deviation";
          const positionEvent = events.pop();
          events.push({ ...pending.issue, state: "confirmed", timeMs: time });
          if (positionEvent?.type === "position")
            events.push(position(positionEvent, false));
        }
        return events;
      }
      return [];
    },
    recoveryWindow() {
      return anchor >= 0 && (pending || state === "reacquiring")
        ? {
            from: Math.max(anchor, cursor - 24),
            to: Math.min(limit, Math.max(anchor, cursor) + 4),
            ...(pending?.confirmed && {
              expected: cursor + 1,
              foreign: pending.last,
            }),
          }
        : null;
    },
    get atSurahSeam() {
      const following = next();
      return (
        cursor >= 0 &&
        !!following &&
        following.surah === words[cursor].surah + 1 &&
        following.surah !== 9
      );
    },
    get suspended() {
      return !!pending;
    },
  };
}
