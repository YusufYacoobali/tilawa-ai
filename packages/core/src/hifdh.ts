// The acoustic locator may identify what was spoken anywhere. Only this sequence
// admits positions to the live checker, the bookmark and the reader.
import type { CheckerEvent, EngineEvent, HifdhPosition, PositionEvent, WordRef } from "./events.js";
import type { ReferenceIndex } from "./reference.js";

export function referenceWord(index: ReferenceIndex, key: WordRef): number {
  let lo = 0, hi = index.words.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1, w = index.words[mid];
    const order = w.surah - key.surah || w.ayah - key.ayah || w.word - key.word;
    if (!order) return mid;
    if (order < 0) lo = mid + 1;
    else hi = mid;
  }
  return -1;
}

export function createHifdhSequence(index: ReferenceIndex, declared?: { from: WordRef; to: WordRef } | null) {
  const words = index.words;
  const first = declared ? referenceWord(index, declared.from) : -1;
  const limit = declared ? referenceWord(index, declared.to) : words.length - 1;
  let anchor = -1, cursor = -1, occurrence = 1, serial = 0;
  let pending: { issue: CheckerEvent; last: number; confirmed: boolean } | null = null;
  let state: HifdhPosition["state"] = "acquiring";
  let latest: PositionEvent | undefined;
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
    ...p, expected: accepted ? ref(cursor) : next(), relocated: undefined,
    ...(!accepted && p.state === "locked" && { state: "ambiguous" as const, observed: [] }),
    hifdh: { state, anchor: ref(anchor), last: ref(cursor), next: next(), observed: p.observed[0]?.word ?? null,
      confidence: p.observed[0]?.confidence ?? 0, accepted, occurrence, deviationId: pending?.issue.id },
  });
  const push = (p: PositionEvent): EngineEvent[] => {
    latest = p;
    const c = p.observed[0], out: EngineEvent[] = [];
    if (!c || p.hold || p.spanHold || p.state !== "locked") {
      state = anchor < 0 ? "acquiring" : pending?.confirmed ? "awaiting_correction" : "reacquiring";
      return [position(p, false)];
    }
    const start = referenceWord(index, c.span.start), end = referenceWord(index, c.word);
    if (start < 0 || end < start) return [position(p, false)];
    if (anchor < 0 && (first < 0 || (start >= first && start <= first + 3 && end <= limit))) {
      anchor = first < 0 ? start : first;
      cursor = end;
      state = "following";
      return [position(p, true)];
    }
    // An exact declared start supplies intent even when the first acoustic match is elsewhere.
    if (anchor < 0) anchor = first;
    const at = Math.max(anchor, cursor);
    const repeatFloor = Math.max(anchor, at - 24);
    const local = end >= repeatFloor && end <= Math.min(limit, at + 4);
    // A global re-lock can span several already-spoken local words after an interruption.
    const recovery = !!pending && start >= repeatFloor && start <= at + 3 && end >= at && end <= Math.min(at + 10, limit);
    if (local || recovery) {
      if (pending) {
        // A single coincidental word during a confirmed departure is not a correction.
        if (pending.confirmed && (c.confidence < 0.15 || (end === start && end !== at + 1))) {
          state = "reacquiring";
          return [position(p, false)];
        }
        out.push({ ...pending.issue, state: "resolved", timeMs: p.timeMs });
        pending = null;
      }
      if (end < cursor) occurrence++;
      cursor = end;
      state = "following";
      return [...out, position(p, true)];
    }
    // Reaching the end of a selected range is not an unrelated passage deviation.
    if (cursor === limit && start <= limit + 1 && end <= limit + 1) return [position(p, false)];
    // Only distinct words from one acoustically coherent remote run can confirm a deviation.
    const where = next();
    if (!where || c.confidence < 0.12 || c.per > 0.32 || c.cost > 0.32) {
      state = pending?.confirmed ? "awaiting_correction" : "reacquiring";
      return [position(p, false)];
    }
    if (pending?.confirmed) {
      state = "awaiting_correction";
    } else if (!pending || end < pending.last || end > pending.last + 4) {
      if (pending) out.push({ ...pending.issue, state: "uncertain", timeMs: p.timeMs });
      const issue: CheckerEvent = { type: "checker", v: 1, errorClass: "wrong_word", subtype: "passage_deviation",
        id: "deviation-" + ++serial, state: "suspected", location: where, timeMs: p.timeMs, confidence: c.confidence, occurrence, heardAt: c.word };
      pending = { issue, last: end, confirmed: false };
      state = "possible_mistake";
      out.push(issue);
    } else if (end > pending.last) {
      pending.confirmed = true;
      state = "confirmed_deviation";
      out.push({ ...pending.issue, heardAt: c.word, confidence: c.confidence, timeMs: p.timeMs, state: "confirmed" });
    }
    return [...out, position(p, false)];
  };
  return {
    push,
    end(): EngineEvent[] {
      state = "finished";
      const out: EngineEvent[] = [];
      if (pending && !pending.confirmed) out.push({ ...pending.issue, state: "uncertain", timeMs: latest!.timeMs });
      if (latest) out.push(position(latest, false));
      return out;
    },
    recoveryWindow() {
      return anchor >= 0 && (pending || state === "reacquiring") ?
        {from: Math.max(anchor, cursor-24), to: Math.min(limit, Math.max(anchor,cursor)+4)} : null;
    },
    get atSurahSeam() {
      const following = next();
      return cursor >= 0 && !!following && following.surah === words[cursor].surah + 1 && following.surah !== 9;
    },
    get suspended() { return !!pending; },
  };
}
