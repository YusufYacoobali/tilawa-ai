// Compare complete Hafs pronunciations on one acoustic window. The lattice is bounded
// to one edit per site, with one additional jointly heard spelling for multiple errors.
import { align } from "./align.js";
import { ctcNll } from "./ctc.js";
import {
  consonant,
  locatePronunciation,
  short,
} from "./pronunciation-alignment.js";
import type {
  PronunciationInput,
  ShortVowel,
  VowelEvidence,
} from "./checker-harakah.js";

const values = ["", "a", "i", "u"] as const;
type Stage = "word" | "localized" | "heads" | "presence";
type Site = { site: number; expected: ShortVowel };
const sitesOf = (word: string): Site[] =>
  [...word].flatMap((v, site) =>
    short(v)
      ? [{ site, expected: v as ShortVowel }]
      : site && consonant(v) && consonant(word[site - 1])
        ? [{ site, expected: "" as ShortVowel }]
        : [],
  );
const best = (scores: number[], choices: readonly number[]) =>
  choices.reduce((a, b) => (scores[b] < scores[a] ? b : a));

// Map the connected-form site through an isolated/pausal variant. A deletion can
// represent a legal absent vowel; a consonant substitution cannot be graded as one.
function project(connected: string, form: string, site: Site) {
  if (form === connected) return { at: site.site, width: site.expected.length };
  const ops = align(connected, form);
  const op = ops.find((o) => o.op !== "ins" && o.refAt === site.site);
  if (!op || op.op === "ins") return null;
  if (!site.expected) {
    if (op.op !== "match") return null;
    const left = ops.find((o) => o.op !== "ins" && o.refAt === site.site - 1);
    if (left?.op !== "match") return null;
    const width = op.obsAt - left.obsAt - 1;
    return width === 0 || (width === 1 && short(form[left.obsAt + 1]))
      ? { at: left.obsAt + 1, width }
      : null;
  }
  if (op.op === "del") {
    const index = ops.indexOf(op);
    const right = ops.slice(index + 1).find((o) => o.op !== "del");
    return {
      at: right && "obsAt" in right ? right.obsAt : form.length,
      width: 0,
    };
  }
  return short(form[op.obsAt]) ? { at: op.obsAt, width: 1 } : null;
}

export function scorePronunciation(
  input: PronunciationInput,
  stage: Stage = "presence",
): VowelEvidence[] {
  const { word, connected, ids, frames, heads, frameMs } = input;
  let phones = input.phones;
  // Shared boundary alternatives correct a single neighbouring consonant leaking
  // into a visit. Vowel identities do not enter this choice.
  const skeleton = (s: string) => s.replace(/[aiuAIU]/g, "");
  if (stage !== "word" && phones.length >= 4) {
    const original = skeleton(phones.map((p) => p.p).join(""));
    const alternatives = input.legal.map(skeleton);
    if (!alternatives.includes(original)) {
      const trims = [phones.slice(1), phones.slice(0, -1)].filter((ps) =>
        alternatives.includes(skeleton(ps.map((p) => p.p).join(""))),
      );
      if (trims.length === 1) phones = trims[0];
    }
  }
  const sites = sitesOf(connected);
  const from = phones[0]?.start ?? frames.endFrame,
    to = (phones.at(-1)?.end ?? from - 1) + 1;
  const wordInterval: [number, number] = [from * frameMs, to * frameMs];
  const spoken = phones.map((p) => p.p).join("");
  function deferred(
    s: Site,
    coverage: VowelEvidence["coverage"],
    reason: string,
  ): VowelEvidence {
    input.trace?.("harakah","deferred",{word,site:s.site,expected:s.expected,connected,legal:input.legal,
      intervalMs:wordInterval,reason,coverage});
    input.reject?.(s.site, reason);
    return {
      ...s,
      word,
      heard: s.expected,
      greedy: spoken,
      intervalMs: wordInterval,
      wordIntervalMs: wordInterval,
      provenance: "whole_word_ctc",
      scores: [],
      earlyMargin: null,
      margin: 0,
      result: "abstain",
      coverage,
      reasons: [reason],
    };
  }
  if (!sites.length) return [];
  // Frame capacity follows reference length. Absolute bounds keep one malformed visit
  // from consuming the mobile inference budget. Never crop one hypothesis differently.
  const available =
    phones.length &&
    frames.completeInventory &&
    from >= frames.startFrame &&
    to <= frames.endFrame;
  if (
    !available ||
    to - from > Math.min(112, 18 + 12 * connected.length) ||
    connected.length > 27
  )
    return input.context
      ? sites.map((s) =>
          deferred(s, "insufficient_audio", "word frame coverage"),
        )
      : [];
  if (phones.every((p) => p.conf < 0.4))
    return input.context
      ? sites.map((s) =>
          deferred(s, "alignment_failed", "weak word localization"),
        )
      : [];

  const rows = Array.from({ length: to - from }, (_, n) =>
    frames.row(from + n),
  );
  const early = Array.from({ length: rows.length }, (_, n) =>
    heads.inter1Row(from + n),
  );
  const timing = Array.from({ length: rows.length * 2 }, (_, n) =>
    heads.timingRow(2 * from + n),
  );
  // A missing row is transport loss. It contributes no likelihood or vote.
  const availableEarly = early.every((r) => r !== null),
    availableTiming = timing.every((r) => r !== null);
  const cache = new Map<string, number[]>();
  function likelihood(form: string): number[] {
    const existing = cache.get(form);
    if (existing) return existing;
    const seq = Array.from(form, (p) => ids.get(p) ?? -1);
    const costs = [Infinity, Infinity, Infinity];
    if (!seq.includes(-1)) {
      costs[0] = frames.nll(seq, from, to);
      if (availableEarly)
        costs[1] = ctcNll((f) => early[f]!, seq, 0, rows.length);
      if (availableTiming)
        costs[2] = ctcNll((f) => timing[f]!, seq, 0, timing.length);
    }
    cache.set(form, costs);
    return costs;
  }
  const legal = [...new Set([connected, ...input.legal].filter(Boolean))];
  const base = legal.reduce((a, b) =>
    likelihood(a)[0] <= likelihood(b)[0] ? a : b,
  );
  const bestLegal = [0, 1, 2].map((h) =>
    Math.min(...legal.map((f) => likelihood(f)[h])),
  );
  // A second base permits simultaneous substitutions without enumerating 3^N variants.
  const bare = (s: string) => s.replace(/[aiu]/g, "");
  const joint =
    spoken !== base &&
    bare(spoken) === bare(base) &&
    spoken.length === base.length &&
    [...base].every((p, i) => p === spoken[i] || (short(p) && short(spoken[i])))
      ? spoken
      : null;
  const localization = locatePronunciation(base, ids, rows, from);
  const exact = legal.some((f) => skeleton(f) === skeleton(spoken));
  const supported = localization?.supported ?? 0,
    count = localization?.consonants ?? 0;
  const located =
    exact ||
    (stage !== "word" &&
      count >= 2 &&
      supported >= Math.max(2, count - 1) &&
      align(skeleton(base), skeleton(spoken)).filter((o) => o.op !== "match")
        .length <= 1);
  const clean = (heads.stats(from, to).snr ?? -Infinity) >= 8;
  const out: VowelEvidence[] = [];
  for (const site of sites) {
    const { expected } = site,
      pos = project(connected, base, site);
    const edge =
      site.site === 0 || site.site + expected.length === connected.length;
    if (
      !pos ||
      (edge &&
        !(site.site === 0 ? input.context?.onset : input.context?.continuation))
    ) {
      out.push(
        deferred(
          site,
          "unsupported_context",
          "unresolved boundary pronunciation",
        ),
      );
      continue;
    }
    const { at, width } = pos;
    const forms = values.map(
      (v) => base.slice(0, at) + v + base.slice(at + width),
    );
    // Score differences against the legal spelling with the *same* other sites.
    // This cancels unrelated errors without treating that joint spelling as legal.
    const cost = forms.map((f) => likelihood(f));
    const expectedIndex = values.indexOf(expected);
    const allowed = new Set<ShortVowel>([expected]);
    for (const form of legal) {
      const mapped = project(connected, form, site);
      if (mapped)
        allowed.add(
          form.slice(mapped.at, mapped.at + mapped.width) as ShortVowel,
        );
    }
    const legalAt = values
      .map((_, i) => i)
      .filter((i) => allowed.has(values[i]) || legal.includes(forms[i]));
    const contrasts = ([0, 1, 2] as const).map((h) => {
      const legalCost = Math.min(
        bestLegal[h],
        ...legalAt.map((i) => cost[i][h]),
      );
      return cost.map((c, i) => {
        let d = Number.isFinite(c[h])
          ? Math.min(
              40,
              (Number.isFinite(legalCost) ? legalCost : c[h] + 40) - c[h],
            )
          : -40;
        if (joint && width && stage !== "word") {
          const other =
            joint.slice(0, at) + values[i] + joint.slice(at + width);
          const same = joint.slice(0, at) + base[at] + joint.slice(at + width);
          const change = likelihood(same)[h] - likelihood(other)[h];
          if (Number.isFinite(change)) d = Math.min(d, change);
        }
        return Math.max(-40, d);
      });
    });
    const span = localization?.spans[at];
    const prev = localization?.spans[at - 1],
      next = localization?.spans[at + width];
    let start = Math.max(from, prev?.[1] ?? from),
      end = Math.min(to, next?.[0] ?? to);
    if (width && span) {
      start = Math.max(start, span[0] - 3);
      end = Math.min(end, span[1] + 3);
    }
    if (!localization || start >= end) {
      start = from;
      end = to;
    }
    const main = contrasts[0],
      mid = contrasts[1],
      fine = contrasts[2];
    const peak = values.map((v, i) => {
      if (!i) return 0;
      let p = -Infinity;
      for (let f = start; f < end; f++)
        p = Math.max(p, rows[f - from][ids.get(v)!]);
      return Math.exp(p);
    });
    const availableHeads: number[] = [
      0,
      ...(availableEarly ? [1] : []),
      ...(availableTiming ? [2] : []),
    ];
    const multi = stage === "heads" || stage === "presence";
    // Compare calibrated-in-scale preferences, never products of correlated heads.
    // Timing runs at twice the rate, and its likelihood differences can be much larger.
    const fused = values.map((_, i) => {
      const choices = multi ? availableHeads : [0];
      return (
        choices.reduce(
          (sum, h) =>
            sum +
            Math.max(-8, Math.min(8, contrasts[h][i] / (h === 2 ? 2 : 1))),
          0,
        ) / choices.length
      );
    });
    const rank = fused.map((v) => -v);
    const voiced = best(rank, [1, 2, 3]);
    const presence =
      peak[voiced] >= 0.55 ||
      (availableTiming && fine[voiced] - fine[0] >= 3 && peak[voiced] >= 0.15);
    const heardIndex =
      stage === "presence" && presence ? voiced : best(rank, [0, 1, 2, 3]);
    const heard = values[heardIndex],
      agreement = legalAt.includes(heardIndex);
    const runners = [1, 2, 3].filter((i) => i !== heardIndex);
    if (stage !== "presence" || !presence) runners.push(0);
    const lead =
      fused[heardIndex] -
      Math.max(...runners.filter((i) => i !== heardIndex).map((i) => fused[i]));
    const votingHeads = multi ? availableHeads : [0];
    const votes = votingHeads.filter(
      (h) => contrasts[h][heardIndex] >= (h === 2 ? 2 : 1),
    ).length;
    const strong = votingHeads.filter(
      (h) => contrasts[h][heardIndex] >= (h === 2 ? 4 : 2),
    ).length;
    const signal = clean && located;
    const coherentAgreement =
      agreement &&
      !availableHeads.some((h) =>
        contrasts[h].some(
          (d, i) => !legalAt.includes(i) && d >= (h === 2 ? 5 : 3),
        ),
      );
    const absenceSupported =
      !!heard ||
      (width === 1 &&
        !edge &&
        exact &&
        main[0] >= 3 &&
        (!availableTiming || fine[0] >= 6) &&
        peak[expectedIndex] < 0.22);
    const candidate =
      absenceSupported &&
      !agreement &&
      signal &&
      fused[heardIndex] >= 1.3 &&
      votes >= Math.min(2, votingHeads.length) &&
      lead >= 0.8;
    // Two heads can sharply distinguish *which* vowel was voiced while the
    // intermediate layer still favours the legal form. Require a localized main
    // vowel spike and separation from both other voiced alternatives on both heads.
    const identityLead = (head: number[]) =>
      head[heardIndex] -
      Math.max(
        ...[1, 2, 3].filter((i) => i !== heardIndex).map((i) => head[i]),
      );
    const voicedConsensus =
      stage === "presence" &&
      !!expected &&
      !!heard &&
      peak[heardIndex] >= 0.7 &&
      identityLead(main) >= 3 &&
      identityLead(fine) >= 4 &&
      lead >= 1;
    const reliable =
      signal &&
      (agreement
        ? coherentAgreement && peak[heardIndex] >= 0.6 && lead >= 1
        : (candidate || voicedConsensus) &&
          !!expected &&
          !!heard &&
          presence &&
          strong >= (multi ? 2 : 1) &&
          (lead >= 2.2 || voicedConsensus) &&
          (main[heardIndex] >= 2 ||
            (mid[heardIndex] >= 3 &&
              fine[heardIndex] >= 6 &&
              main[heardIndex] >= -1)));
    const result =
      coherentAgreement && signal
        ? "agreement"
        : candidate || (reliable && !agreement)
          ? "candidate"
          : "abstain";
    const reasons: string[] = [];
    if (!located) reasons.push("word localization");
    if (!clean) reasons.push("low signal");
    if (!agreement && !reliable) {
      if (!presence) reasons.push("voicing");
      if (strong < 2) reasons.push("head support");
      if (lead < 2.2) reasons.push("vowel identity separation");
    }
    input.trace?.("harakah","hypotheses",{word,site:site.site,expected,heard,connected,spoken,legal,base,joint,
      wordInterval,intervalMs:[start*frameMs,end*frameMs],forms,legalAt,values,contrasts,fused,peak,
      likelihoods:[...cache].map(([form,nll])=>({form,nll})),spans:localization?.spans,supported,count,
      availableHeads, votes,strong,lead,heardIndex,signal,clean,located,exact,agreement,coherentAgreement,
      absenceSupported,presence,candidate,voicedConsensus,reliable,result,reasons,
      thresholds:{snrDb:8,peakPresence:.55,weakPeak:.15,timingVsBlank:3,candidateScore:1.3,lead:.8,
        strongHead:[2,2,4],voteHead:[1,1,2],strongVotes:multi?2:1,confirmationLead:2.2,
        identityMain:3,identityTiming:4,consensusPeak:.7,consensusLead:1,agreementPeak:.6,
        agreementLead:1,absenceMain:3,absenceTiming:6,absencePeak:.22}});
    out.push({
      ...site,
      word,
      heard,
      greedy: spoken,
      intervalMs: [start * frameMs, end * frameMs],
      wordIntervalMs: wordInterval,
      margin: main[heardIndex],
      scores: cost.map((c) => c[0]),
      earlyMargin: availableEarly ? mid[heardIndex] : null,
      timingMargin: availableTiming ? fine[heardIndex] : null,
      timingVsAbsence: availableTiming ? fine[heardIndex] - fine[0] : null,
      intermediateScores: availableEarly ? cost.map((c) => c[1]) : undefined,
      timingScores: availableTiming ? cost.map((c) => c[2]) : undefined,
      separation: lead,
      flankConfidence: count ? supported / count : 0,
      reliable,
      result,
      reasons,
      localized: located,
      voicedPeak: peak[heardIndex],
      provenance: "whole_word_ctc",
      hypotheses: cache.size,
      coverage: !located
        ? "alignment_failed"
        : reliable
          ? agreement
            ? "supported"
            : "incorrect"
          : "uncertain",
    });
  }
  return out;
}
