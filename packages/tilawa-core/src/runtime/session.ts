import { EVENT_SCHEMA_VERSION, HeadsBuffer, TRACKER_ACQUIRE_MS, createHifdhSequence, boundaryBasmala, referenceWord, createChecker, createTracker, trackerInput } from "../engine/index.js";
import type {
  CapabilityEvent,
  CheckerRefinements,
  CheckerEvent,
  CheckerPolicy,
  DecodedPhoneme,
  EngineEvent,
  PhonemeEvidence,
  PhraseAsset,
  ReferenceIndex,
  TrackerRefinements,
  WordRef,
  VowelEvidence,
  DiagnosticTrace,
  PositionEvent,
} from "../engine/index.js";
import { Resampler } from "./audio.js";
import { capabilities } from "./capabilities.js";
import { addInsertionEvidence, insertionCells } from "./seam-insertion.js";
import { spliceContextFreeGaps } from "./gap-decode.js";
import { pronunciationReplay } from "./pronunciation-replay.js";
import { createListener } from "./listener.js";
import type { ListenerOptions } from "./listener.js";
import type { LoadedModel } from "./model.js";

export interface SessionPolicy {
  onDiagnostic?: DiagnosticTrace;
  onAcousticWindow?: ListenerOptions["onAcousticWindow"];
  /** Actual listener/checker transport, including its production quantization. */
  onListenerEvidence?: (e: PhonemeEvidence, final: boolean) => void;
  /** A visible word suggests a search neighbourhood. It never declares intent. */
  hint?: WordRef;
  /** Current microphone backlog in milliseconds. Optional secondary work yields to capture. */
  audioBacklogMs?: () => number;
  /** Observes local scores already computed by normal v2 sessions. */
  onVowelEvidence?: (sample: VowelEvidence) => void;
  /** Local developer instrumentation. Durations use a monotonic wall clock. */
  onTiming?: (sample: { stage: "listener" | "tracker" | "checker" | "harakah" | "onnx" | "features" | "decode" | "replay" | "pronunciationWord"; ms: number }) => void;
  /** Decision 5: a self-correction (or a recovered skip) goes `suspected` then `resolved`; count it as a mistake? Default false. */
  countSelfCorrections?: boolean;
  /** When a suspected wrong or added word is confirmed. Default 2.5 s after it. */
  confirm?: CheckerPolicy["confirm"];
  /** Below this mean decoder confidence an error ends `uncertain`. Default 0.6. */
  minConfidence?: number;
  /**
   * The tracker and checker see evidence in cells of this much audio on a fixed grid, so their events don't depend on
   * how the caller chunks audio or evidence. Default: one CTC frame (40 ms), so a cell is passed on as soon as it is decoded.
   */
  evidenceMs?: number;
  /**
   * Refinements of the 1.0.0-rc.1 engine's rules ({@link Refinements}): all on by default unless set `false`.
   */
  refinements?: Refinements;
}

/**
 * Refinements of the 1.0.0-rc.1 engine's rules: how it follows a reciter and what it marks. All on by default (set
 * `false` to turn off):
 * - Tracker declared-start (memorization): `declaredStart`, `declaredLeadIn`, `declaredMove`, `noLostBeforeLock`,
 *   `passageWindow`.
 * - Tracker lock: `consonantConfirm`, `rivalHold`, `restartNoEntry`.
 * - Checker: `omissionDue`.
 *
 * The checker's fields are {@link CheckerRefinements}'s, the tracker's {@link TrackerRefinements}'s.
 */
export interface Refinements extends CheckerRefinements, TrackerRefinements {}

export type MemorizationPassage = { from: WordRef; to: WordRef } | {
  surah: number;
  fromAyah: number;
  toAyah: number;
}

export interface EngineOptions {
  reference: ReferenceIndex;
  phrases?: PhraseAsset;
  model: LoadedModel;
  listener?: ListenerOptions;
  /** Keep every evidence chunk the listener produced, for `Session.evidence()` (benchmarks, bug reports). */
  recordEvidence?: boolean;
}

export interface Session {
  readonly mode: "memorization" | "free";
  /** The declared passage's first and last words; null in free recitation. */
  readonly passage: { from: WordRef; to: WordRef } | null;
  readonly capabilities: CapabilityEvent;
  /** Called with every event, starting with `capabilities`. Returns an unsubscribe function. */
  subscribe(listener: (event: EngineEvent) => void): () => void;
  /** Microphone or file audio at any sample rate. */
  pushAudio(samples: Float32Array, sampleRate: number): Promise<EngineEvent[]>;
  /** Drains the listener and decides every open error, including warm-crop seam judgments when a teacher is installed. */
  end(): Promise<EngineEvent[]>;
  /** Evidence from another listener, bypassing the model; use `endEvidence` to finish. */
  pushEvidence(evidence: PhonemeEvidence): EngineEvent[];
  endEvidence(tail?: PhonemeEvidence): EngineEvent[];
  /** Confirmed errors, plus resolved ones when the policy counts self-corrections. */
  mistakes(): CheckerEvent[];
  /** Release optional in-memory PCM and invalidate any pending secondary pass. */
  clearAudio?(): void;
  /** The evidence so far, when the engine records it; otherwise empty. */
  evidence(): PhonemeEvidence[];
}

export interface Engine {
  startMemorization(passage: MemorizationPassage, policy?: SessionPolicy): Session;
  startFreeRecitation(policy?: SessionPolicy): Session;
}

export function createEngine(options: EngineOptions): Engine {
  const { reference: index, phrases, model } = options;
  if (model.manifest.inventory !== index.inventoryId)
    throw new Error(`Model inventory ${model.manifest.inventory} does not match reference ${index.inventoryId}`);
  const harakah = model.manifest.arch === "zipformer2-streaming-v2-multihead" && !!index.boundary;
  const caps: CapabilityEvent = {
    type: "capabilities",
    v: EVENT_SCHEMA_VERSION,
    modelVersion: model.manifest.id,
    referenceVersion: index.version,
    ...capabilities(harakah ? [...model.supported, "short_vowel"] : model.supported),
    ...(harakah && { checkerSupported: ["short_vowel"] }),
  };

  function declare(p: MemorizationPassage) {
    if ("from" in p) {
      const resolve = (ref: WordRef) => index.words.findIndex(w => w.surah === ref.surah && w.ayah === ref.ayah && w.word === ref.word && w.end > w.start);
      const first = resolve(p.from), last = resolve(p.to);
      if (first < 0 || last < first) throw new RangeError("Expected ordered, spoken Quran word boundaries");
      return { from: { ...p.from }, to: { ...p.to } };
    }
    const words = (ayah: number) => index.words.filter((w) => w.surah === p.surah && w.ayah === ayah && w.end > w.start);
    const first = words(p.fromAyah)[0];
    const last = words(p.toAyah).at(-1);
    if (!first || !last || p.toAyah < p.fromAyah) throw new RangeError(`No passage ${p.surah}:${p.fromAyah}-${p.toAyah}`);
    const ref = (w: WordRef): WordRef => ({ surah: w.surah, ayah: w.ayah, word: w.word });
    return { from: ref(first), to: ref(last) };
  }

  function start(mode: Session["mode"], passage: Session["passage"], policy: SessionPolicy = {}): Session {
    const sequence = createHifdhSequence(index, passage);
    const hint = policy.hint ?? passage?.from;
    const trace = policy.onDiagnostic;
    // Quran indices bound this ledger regardless of session length. Capture only in a diagnostic session.
    const siteMasks = trace ? new Map<number, Set<number>>() : null;
    let firstAccepted = -1, lastAccepted = -1, furthestAccepted = -1;
    function recordPosition(e: PositionEvent) {
      const h = e.hifdh;
      if (!h?.accepted || !h.last || !trace) return;
      const wi = referenceWord(index,h.last);
      if (firstAccepted<0) firstAccepted=referenceWord(index,h.anchor??h.last);
      if(lastAccepted>=0 && wi!==lastAccepted) trace("tracking","progression",{
        from:index.words[lastAccepted],to:h.last,fromIndex:lastAccepted,toIndex:wi,
        wordDelta:wi-lastAccepted,occurrence:h.occurrence,timeMs:e.timeMs,verifiedWords:h.verifiedWords});
      lastAccepted=wi;furthestAccepted=Math.max(furthestAccepted,wi);
    }
    function reportCoverage() {
      if(!trace||!siteMasks)return;
      const from=passage?referenceWord(index,passage.from):firstAccepted;
      const to=passage?referenceWord(index,passage.to):furthestAccepted;
      if(from<0 || to<from)return;
      let start=-1, count=0;
      const flush=(last:number)=>{
        if(start>=0) trace("harakah","unreached-range",{from:index.words[start],to:index.words[last],sites:count,reason:"outside accepted recitation"});
        start=-1;count=0;
      };
      for(let wi=from;wi<=to;wi++){
        const w=index.words[wi], connected=index.phonemes.slice(w.start,w.end);
        const sites=[...connected].flatMap((v,i)=>"aiu".includes(v)?[i]:[]);
        const seen=siteMasks.get(wi);
        if(!seen && (firstAccepted<0 || wi<firstAccepted || wi>furthestAccepted)){
          if(start<0)start=wi;count+=sites.length;continue;
        }
        flush(wi-1);
        const missing=sites.filter(i=>!seen?.has(i));
        if(missing.length)trace("harakah","unassessed-sites",{word:w,arabic:index.wordText?.[wi],connected,sites:missing,
          reason:seen?"site never scored in aligned visits":"no eligible aligned visit"});
      }
      flush(to); siteMasks.clear();
    }
    const trackerOptions = {
      ...(trace && { onRecovery:(frame:number,window:{from:number;to:number},match:PositionEvent|null)=>
        trace("tracking","local-recovery",{frame,window,match}),onDecision: (event: PositionEvent, decision: unknown) =>
        trace("tracking","tracker",{event,decision}) }), mode: "free" as const, phrases, acquireMs: index.boundary ? 320 : TRACKER_ACQUIRE_MS,
      hint, recoveryWindow: sequence.recoveryWindow, refinements: policy.refinements };
    const basmala = boundaryBasmala(index);
    const passageIssues = new Map<string, CheckerEvent>();
    const sequenceEvents = (events: EngineEvent[]) => events.flatMap((event) =>
      event.type === "position" ? sequence.push(event) : [event]);
    const tracker = createTracker(index, trackerOptions);
    const recordLegacyGaps = options.recordEvidence && !index.boundary;
    const replay = harakah ? pronunciationReplay(model,index,trace,policy.onAcousticWindow) : undefined;
    const checkerOptions = {
      trace,
      onPronunciationAttempt: replay?.observe,
      strict: true, harakah,
      ...(policy.onTiming && {onPronunciationWordTiming:(ms:number)=>policy.onTiming!({stage:"pronunciationWord",ms}),onHarakahTiming:(ms:number)=>policy.onTiming!({stage:"harakah",ms})}),
      onVowelEvidence: siteMasks ? (sample:VowelEvidence)=>{
        const wi=referenceWord(index,sample.word);
        let seen=siteMasks.get(wi);
        if(!seen){seen=new Set();siteMasks.set(wi,seen);}
        seen.add(sample.site);policy.onVowelEvidence?.(sample);
      }:policy.onVowelEvidence,
      phrases,
      policy: {
        countResolved: policy.countSelfCorrections ?? false, confirm: policy.confirm, minConfidence: policy.minConfidence, refinements: policy.refinements,
      },
      ...(passage && { passage }),
    };
    const checker = createChecker(index, checkerOptions);
    const listener = createListener(model, { posteriors: true, ...options.listener, onAcousticWindow: policy.onAcousticWindow, onTiming: policy.onTiming, ...(harakah && { posteriors: true, heads: true, topK: index.tokens.size + 1 }) });
    const wordIndex = recordLegacyGaps ? new Map(index.words.map((w, i) => [`${w.surah}:${w.ayah}:${w.word}`, i])) : undefined;
    const locks: { wi: number; timeMs: number }[] = [];
    const noteLocks = (events: EngineEvent[]) => {
      for (const ev of events) {
        if (ev.type !== "position" || ev.state !== "locked" || !ev.expected) continue;
        const wi = wordIndex?.get(`${ev.expected.surah}:${ev.expected.ayah}:${ev.expected.word}`);
        if (wi !== undefined && locks.at(-1)?.wi !== wi) locks.push({ wi, timeMs: ev.timeMs });
      }
    };
    const rate = model.manifest.sampleRate;
    const pcmParts: Float32Array[] = [];
    let pcmResampler: Resampler | null = null;
    const keepAudio = (samples: Float32Array, sampleRate: number) => {
      if (!recordLegacyGaps && !model.insertionTeacher) return;
      let pcm = samples;
      if (sampleRate !== rate) {
        if (!pcmResampler || pcmResampler.from !== sampleRate) pcmResampler = new Resampler(sampleRate, rate);
        pcm = pcmResampler.push(samples);
      }
      if (pcm.length) pcmParts.push(Float32Array.from(pcm));
    };
    const subscribers = new Set<(e: EngineEvent) => void>();
    let queue = Promise.resolve();
    let queuedMs = 0;
    const emit = (events: EngineEvent[]) => {
      for (const e of events) {
        if (e.type === "checker" && (e.subtype === "passage_deviation" || e.subtype === "declared_opening")) passageIssues.set(e.id, e);
        if(trace && e.type==="position")recordPosition(e);
        trace?.(e.type === "position" ? "tracking" : "events","sdk-emitted",{event:e});
        for (const s of subscribers) s(e);
      }
      return events;
    };
    const recorded: PhonemeEvidence[] = [];
    const auxiliaryMistakes: CheckerEvent[] = [];
    const cells = evidenceGrid(policy.evidenceMs ?? model.manifest.frameMs);
    const feed = (ready: PhonemeEvidence[]) => ready.flatMap(cell => basmala.push(cell, sequence.atSurahSeam).flatMap(step));
    const step = (e: PhonemeEvidence) => {
      if (options.recordEvidence || model.insertionTeacher) recorded.push(e);
      // Posteriors feed the checker's local-window check only; the tracker runs on the decode.
      const time = policy.onTiming;
      const start = time ? performance.now() : 0;
      const recovered = sequence.hear(e);
      const out = [...recovered, ...sequenceEvents(tracker.push(trackerInput(e)))];
      out.push(...sequence.inspect(e));
      const tracked = time ? performance.now() : 0;
      time?.({ stage: "tracker", ms: tracked - start });
      if (recordLegacyGaps) noteLocks(out);
      if (sequence.suspended) replay?.cancel();
      const checked = checker.push(sequence.suspended ? { ...e, phonemes: [] } : e, out);
      time?.({ stage: "checker", ms: performance.now() - tracked });
      return emit([...out, ...checked]);
    };
    const finish = () => {
      const tail = basmala.flush().flatMap(step);
      const out = sequenceEvents(tracker.end());
      if (recordLegacyGaps) noteLocks(out);
      const events=[...tail, ...emit([...out, ...checker.end(out), ...sequence.end()])];
      reportCoverage();return events;
    };
    /** Audio calls run one at a time even when the caller doesn't await them (an AudioWorklet callback won't). */
    const serial = <T>(f: () => Promise<T>) => {
      const run = queue.then(f);
      queue = run.then(() => undefined, () => undefined);
      return run;
    };
    return {
      mode,
      passage,
      capabilities: caps,
      subscribe(fn) {
        subscribers.add(fn);
        fn(caps);
        return () => subscribers.delete(fn);
      },
      pushAudio: (samples, sampleRate) => {
        const ms=samples.length*1000/sampleRate;
        queuedMs+=ms;
        return serial(async () => {
          queuedMs-=ms;
          keepAudio(samples, sampleRate);
          replay?.append(samples,sampleRate);
          const start = policy.onTiming ? performance.now() : 0;
          const e = await listener.push(samples, sampleRate);
          policy.onTiming?.({ stage: "listener", ms: performance.now() - start });
          if (e) { policy.onListenerEvidence?.(e,false); cells.add(e); }
          const live=feed(cells.ready(listener.decoded));
          if (!replay?.pending)return live;
          const before=policy.onTiming?performance.now():0;
          const backlog = queuedMs > 240 ? queuedMs : (policy.audioBacklogMs?.() ?? 0);
          trace?.("replay","budget",{sdkQueueMs:queuedMs,backlogMs:backlog});
          const extra=await replay.step(queuedMs>240 || backlog>240);
          policy.onTiming?.({stage:"replay",ms:performance.now()-before});
          return extra.length ? [...live,...emit(extra)] : live;
        });
      },
      end: () =>
        serial(async () => {
          if (pcmResampler) {
            const tail = pcmResampler.flush();
            if (tail.length) pcmParts.push(Float32Array.from(tail));
          }
          const e = await listener.end();
          if (e) { policy.onListenerEvidence?.(e,true); cells.add(e); }
          const events = [...feed(cells.rest()), ...finish()];
          replay?.close();
          if (pcmParts.length) {
            const n = pcmParts.reduce((s, p) => s + p.length, 0);
            const audio = new Float32Array(n);
            let o = 0;
            for (const part of pcmParts) {
              audio.set(part, o);
              o += part.length;
            }
            const spliced = recordLegacyGaps && locks.length > 1
              ? await spliceContextFreeGaps(model, audio, rate, recorded, locks, index) : recorded;
            const enriched = await addInsertionEvidence(model, audio, spliced, index, phrases);
            recorded.splice(0, recorded.length, ...enriched);
            if (model.insertionTeacher) {
              // Auxiliary replay cannot replace primary events or change the live tracker.
              // Only newly certified seam additions are published at end().
              const reviewTracker = createTracker(index, trackerOptions);
              const review = createChecker(index, checkerOptions);
              const reviewSequence = createHifdhSequence(index, passage);
              for (const e of insertionCells(enriched)) {
                const events = reviewTracker.push(trackerInput(e)).flatMap(p => p.type === "position" ? reviewSequence.push(p) : [p]);
                review.push(reviewSequence.suspended ? { ...e, phonemes: [] } : e, events);
              }
              review.end(reviewTracker.end().flatMap(p => p.type === "position" ? reviewSequence.push(p) : [p]));
              const known = new Set(checker.mistakes().filter(e => e.errorClass === "added_word")
                .map(e => JSON.stringify(e.location)));
              const certificates = enriched.flatMap(e => e.phonemes.flatMap(p => p.seamInsertions ?? []));
              for (const e of review.mistakes()) {
                if (e.errorClass !== "added_word" || known.has(JSON.stringify(e.location)) ||
                  !certificates.some(c => c.marginal > 0.5 && c.observed === e.observed &&
                    c.word.surah === e.location.surah && c.word.ayah === e.location.ayah && c.word.word === e.location.word)) continue;
                auxiliaryMistakes.push(e);
                known.add(JSON.stringify(e.location));
              }
              events.push(...emit(auxiliaryMistakes));
            }
          }
          return events;
        }),
      pushEvidence: (e) => {
        cells.add(e);
        const decoded = e.posteriors && e.posteriors.startFrame + e.posteriors.nFrames;
        return feed(cells.ready(decoded));
      },
      clearAudio: () => replay?.close(),
      endEvidence: (tail) => { if (tail) cells.add(tail); replay?.close(); return [...feed(cells.rest()), ...finish()]; },
      mistakes: () => [...checker.mistakes(), ...[...passageIssues.values()].filter(e => e.state === "confirmed" || (e.state === "resolved" && policy.countSelfCorrections)), ...auxiliaryMistakes],
      evidence: () => options.recordEvidence ? recorded : [],
    };
  }

  return {
    startMemorization: (p, policy) => start("memorization", declare(p), policy),
    startFreeRecitation: (policy) => start("free", null, policy),
  };
}

/**
 * Cuts an evidence stream into cells of `ms` audio by phoneme start, whatever chunks it arrives in. A cell is ready once
 * a phoneme from a later cell arrives or decoding has passed its end.
 */
function evidenceGrid(ms: number) {
  let held: DecodedPhoneme[] = [];
  let frameMs = 0;
  let inventory = "";
  let post: { k: number; startFrame: number; ids: number[]; probs: number[] } | null = null;
  const heads = new HeadsBuffer();
  const cellOf = (frame: number) => Math.floor((frame * frameMs) / ms);
  const cut = (n: number, until: number, decodedTo?: number): PhonemeEvidence => {
    const e: PhonemeEvidence = { inventory, frameMs, phonemes: held.slice(0, n), ...(decodedTo !== undefined && { decodedTo }) };
    held = held.slice(n);
    if (post) {
      const take = Math.max(0, Math.min(until, post.startFrame + post.ids.length / post.k) - post.startFrame);
      e.posteriors = { k: post.k, startFrame: post.startFrame, nFrames: take, ids: post.ids.splice(0, take * post.k), probs: post.probs.splice(0, take * post.k) };
      post.startFrame += take;
      if (heads.length) {
        const h = heads.take(take);
        if (h) e.heads = h;
      }
    }
    return e;
  };
  return {
    add(e: PhonemeEvidence) {
      frameMs = e.frameMs;
      inventory = e.inventory;
      held.push(...e.phonemes);
      if (e.posteriors) {
        post ??= { k: e.posteriors.k, startFrame: e.posteriors.startFrame, ids: [], probs: [] };
        post.ids.push(...Array.from(e.posteriors.ids));
        post.probs.push(...Array.from(e.posteriors.probs));
      }
      if (e.heads) heads.add(e.heads);
    },
    /** Complete cells; `decoded`: the first frame whose phonemes may still be coming, when the source knows it. */
    ready(decoded?: number): PhonemeEvidence[] {
      const out: PhonemeEvidence[] = [];
      while (held.length) {
        const c = cellOf(held[0].start);
        const n = held.findIndex((p) => cellOf(p.start) > c);
        if (n < 0 && !(decoded !== undefined && cellOf(decoded) > c)) break;
        const end = Math.ceil(((c + 1) * ms) / frameMs);
        out.push(cut(n < 0 ? held.length : n, n < 0 ? end : held[n].start, end));
      }
      return out;
    },
    rest(): PhonemeEvidence[] {
      const out = this.ready();
      if (held.length || post?.ids.length) out.push(cut(held.length, Infinity));
      return out;
    },
  };
}
