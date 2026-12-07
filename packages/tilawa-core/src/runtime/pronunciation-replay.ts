// One optional acoustic second pass. The normal session explicitly lends one idle
// model step at a time, after it has delivered the live events for that audio block.
import {
  assessHarakah,
  HeadFrames,
  PosteriorFrames,
  referenceWord,
} from "../engine/index.js";
import type {
  CheckerEvent,
  DecodedPhoneme,
  PhonemeEvidence,
  ReferenceIndex,
  VowelEvidence,
} from "../engine/index.js";
import type { DiagnosticTrace } from "../engine/index.js";
import type { AcousticWindow } from "./listener.js";
import { createListener } from "./listener.js";
import type { LoadedModel } from "./model.js";

export class RecentPcm {
  private pcm = new Float32Array(0);
  private offsetMs = 0;
  private end = 0;
  rate = 0;
  get clock() {
    return this.offsetMs + (this.rate ? (this.end * 1000) / this.rate : 0);
  }
  append(block: Float32Array, rate: number) {
    if (rate !== this.rate) {
      this.offsetMs = this.clock;
      this.end = 0;
      this.rate = rate;
      this.pcm = new Float32Array(rate * 12);
    }
    for (
      let i = Math.max(0, block.length - this.pcm.length);
      i < block.length;
    ) {
      const at = (this.end + i) % this.pcm.length,
        n = Math.min(block.length - i, this.pcm.length - at);
      this.pcm.set(block.subarray(i, i + n), at);
      i += n;
    }
    this.end += block.length;
  }
  slice(fromMs: number, toMs: number): Float32Array | null {
    const from = Math.round(((fromMs - this.offsetMs) * this.rate) / 1000),
      to = Math.round(((toMs - this.offsetMs) * this.rate) / 1000);
    if (
      !this.rate ||
      from < Math.max(0, this.end - this.pcm.length) ||
      to > this.end ||
      to <= from
    )
      return null;
    const clip = new Float32Array(to - from),
      at = from % this.pcm.length,
      n = Math.min(clip.length, this.pcm.length - at);
    clip.set(this.pcm.subarray(at, at + n));
    if (n < clip.length) clip.set(this.pcm.subarray(0, clip.length - n), n);
    return clip;
  }
  clear() {
    this.pcm.fill(0);
    this.pcm = new Float32Array(0);
    this.rate = 0;
    this.end = 0;
    this.offsetMs = 0;
  }
}

interface Job {
  key: string;
  source: VowelEvidence;
  occurrence: number;
  from: number;
  until: number;
  decide: (s: VowelEvidence) => CheckerEvent[];
}
export function pronunciationReplay(model: LoadedModel, index: ReferenceIndex, trace?: DiagnosticTrace, onWindow?: (w: AcousticWindow) => void) {
  const ring = new RecentPcm();
  const ids = new Map([...model.manifest.tokens].map((p, i) => [p, i + 1]));
  let current: Job | null = null;
  let active: ReturnType<typeof start> | null = null;
  let lastOffer = -Infinity,
    closed = false;
  const tried = new Map<string, number>();
  const clear = (reason?: string) => {
    if (reason && current) trace?.("replay","cancelled",{key:current.key,occurrence:current.occurrence,reason,clockMs:ring.clock});
    current = null;
    active = null;
  };
  function start(job: Job, pcm: Float32Array) {
    const listener = createListener(model, {
      ...(onWindow && {onAcousticWindow:(window: AcousticWindow)=>onWindow({...window,replayOffsetMs:job.from})}),
      heads: true,
      posteriors: true,
      topK: ids.size + 1,
    });
    const frames = new PosteriorFrames(ids.size, ids.get("|")),
      heads = new HeadFrames(ids.get("|")),
      phones: DecodedPhoneme[] = [];
    const [a, b] = job.source.wordIntervalMs!;
    let offset = 0;
    function append(e: PhonemeEvidence | null) {
      if (!e) return;
      if (e.heads) heads.append(e.heads);
      if (e.posteriors) frames.append(e.posteriors);
      for (const p of e.phonemes) {
        const middle =
          job.from + ((p.start + p.end + 1) * model.manifest.frameMs) / 2;
        if (p.p !== "|" && middle >= a - 40 && middle < b + 40) phones.push(p);
      }
    }
    return async () => {
      if (offset < pcm.length) {
        const end = Math.min(
          pcm.length,
          offset + Math.max(1, Math.floor(ring.rate * 0.32)),
        );
        append(await listener.push(pcm.subarray(offset, end), ring.rate));
        offset = end;
        return null;
      }
      append(await listener.end());
      const wi = referenceWord(index, job.source.word),
        w = index.words[wi];
      if (!w || current !== job) return [];
      const connected = index.phonemes.slice(w.start, w.end);
      const result = assessHarakah({
        word: job.source.word,
        connected,
        legal: index.wordForms?.[wi] ?? [connected],
        ids,
        phones,
        heads,
        frames,
        frameMs: model.manifest.frameMs,
        trace: trace && ((_,kind,data)=>trace("replay",kind,{...data,key:job.key,replayOffsetMs:job.from})),
      }).find((s) => s.site === job.source.site);
      trace?.("replay","rescored",{key:job.key,occurrence:job.occurrence,from:job.from,until:job.until,phones,original:job.source,result});
      if (
        result?.result !== "candidate" ||
        !result.reliable ||
        result.heard !== job.source.heard
      )
        return [];
      return job.decide({
        ...result,
        wordIntervalMs: job.source.wordIntervalMs,
        intervalMs: job.source.intervalMs,
        provenance: "local_replay",
      });
    };
  }
  return {
    append(pcm: Float32Array, rate: number) {
      if (closed) return;
      if (!Number.isFinite(rate) || rate < 8000 || rate > 192000) {
        closed = true;
        clear("unsupported sample rate");
        ring.clear();
        return;
      }
      if (ring.rate && rate !== ring.rate) clear("sample rate changed");
      ring.append(pcm, rate);
    },
    observe(
      s: VowelEvidence,
      occurrence: number,
      eligible: boolean,
      decide: Job["decide"],
    ) {
      if (closed || !ring.rate || !s.wordIntervalMs) {
        trace?.("replay","ineligible",{word:s.word,site:s.site,reason:closed?"closed":!ring.rate?"no PCM":"missing word interval"}); return;
      }
      const key = [s.word.surah, s.word.ayah, s.word.word, s.site].join("/");
      if (
        current?.key === key &&
        (current.occurrence !== occurrence ||
          s.reliable ||
          s.result === "agreement" ||
          current.source.heard !== s.heard ||
          s.wordIntervalMs[0] >= current.source.wordIntervalMs![1])
      )
        clear("superseded visit");
      if (
        current ||
        !eligible ||
        !s.expected ||
        !s.heard ||
        s.expected === s.heard ||
        s.reliable ||
        !s.localized ||
        s.coverage !== "uncertain" ||
        (s.voicedPeak ?? 0) < 0.15 ||
        Math.max(s.margin, s.earlyMargin ?? 0, (s.timingMargin ?? 0) / 2) < 1.5
      ) {
        trace?.("replay","ineligible",{key,occurrence,eligible,reason:current?"job pending":!eligible?"immature visit":
          !s.expected||!s.heard?"absence":s.expected===s.heard?"agreement":s.reliable?"already reliable":
          !s.localized?"unlocalized":s.coverage!=="uncertain"?"coverage":(s.voicedPeak??0)<.15?"weak voiced peak":"weak head margin"});
        return;
      }
      const [a, b] = s.wordIntervalMs;
      if (
        ring.clock - b > 1800 ||
        b - a > 2500 ||
        ring.clock - lastOffer < 1000 ||
        (tried.get(key) ?? -1) > a
      ) {
        trace?.("replay","ineligible",{key,occurrence,reason:ring.clock-b>1800?"stale evidence":b-a>2500?"word too long":
          ring.clock-lastOffer<1000?"rate limited":"already tried",clockMs:ring.clock,interval:[a,b]}); return;
      }
      lastOffer = ring.clock;
      tried.set(key, b);
      if (tried.size > 128) tried.delete(tried.keys().next().value!);
      current = {
        key,
        occurrence,
        source: s,
        decide,
        from: Math.max(0, a - 1000),
        until: b + 160,
      };
      trace?.("replay","scheduled",{key,occurrence,from:current.from,until:current.until,original:s,clockMs:ring.clock});
    },
    async step(busy: boolean): Promise<CheckerEvent[]> {
      const job = current;
      if (!job) return [];
      if (busy || ring.clock - job.until > 2400) {
        clear(busy?"live backlog":"job expired");
        return [];
      }
      if (ring.clock < job.until) return [];
      if (!active) {
        const pcm = ring.slice(job.from, job.until);
        if (!pcm) {
          clear("PCM outside ring");
          return [];
        }
        active = start(job, pcm);
      }
      let events: CheckerEvent[] | null;
      try {
        events = await active();
      } catch {
        // An optional replay failure must not terminate the primary listener.
        clear("inference failure");
        return [];
      }
      if (current !== job) return [];
      if (events !== null) {
        trace?.("replay","finished",{key:job.key,occurrence:job.occurrence,recovered:events.some(e=>e.state==="confirmed"),events});
        clear();
      }
      return events ?? [];
    },
    get pending() {
      return !!current;
    },
    cancel: () => clear("passage suspended"),
    close() {
      closed = true;
      clear("session ended");
      tried.clear();
      ring.clear();
    },
  };
}
