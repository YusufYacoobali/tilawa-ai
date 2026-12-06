import type { PhonemeEvidence } from "./evidence.js";
import type { ReferenceIndex } from "./reference.js";

// At an eligible seam hold only the possible prefix. A mismatch releases every
// cell unchanged. A complete formula consumes no Quran words or audio-clock time.
export function boundaryBasmala(index: ReferenceIndex) {
  const fatiha = index.words.filter((w) => w.surah === 1 && w.ayah === 1);
  const formula =
    fatiha.length === 4
      ? index.phonemes.slice(fatiha[0].start, fatiha[3].end)
      : "";
  let held: PhonemeEvidence[] = [],
    text = "";
  function flush(matched = false) {
    const out = matched ? held.map((e) => ({ ...e, phonemes: [] })) : held;
    held = [];
    text = "";
    return out;
  }
  return {
    push(cell: PhonemeEvidence, atSeam: boolean) {
      if (!formula || (!atSeam && !held.length)) return [cell];
      const phones = cell.phonemes
        .map((p) => p.p)
        .filter((p) => p !== index.boundary)
        .join("");
      if (!held.length && !phones.startsWith(formula[0])) return [cell];
      held.push(cell);
      text += phones;
      if (text === formula) return flush(true);
      if (held.length > 96 || !formula.startsWith(text)) return flush();
      return [];
    },
    flush,
  };
}
