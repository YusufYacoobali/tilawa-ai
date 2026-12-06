// Locate a pronunciation on one shared word interval. Short vowels are interchangeable
// during localization, so choosing the reference vowel cannot determine its timestamp.
export const short = (p: string) => p === "a" || p === "i" || p === "u";
export const consonant = (p: string) => !!p && !"aiuAIU|".includes(p);
export interface Alignment {
  spans: [number, number][];
  consonants: number;
  supported: number;
}
export function locatePronunciation(form: string, ids: ReadonlyMap<string, number>,
  rows: readonly Float64Array[], from: number): Alignment | null {
  if (!form.length || rows.length < form.length) return null;
  const states = form.length * 2 + 1;
  const tokens = Int16Array.from({ length: states }, (_, s) => s % 2 ? ids.get(form[s >> 1]) ?? -1 : 0);
  if (tokens.includes(-1)) return null;
  let prev = new Float64Array(states).fill(-Infinity), next = new Float64Array(states);
  prev[0] = 0;
  const back = new Uint8Array(rows.length * states);
  const vowels = ["a","i","u"].map(v => ids.get(v)!);
  for (let f=0; f<rows.length; f++) {
    const row = rows[f], voiced = Math.max(...vowels.map(v=>row[v]));
    for (let s=0; s<states; s++) {
      let jump=0, best=prev[s];
      if (s && prev[s-1] > best) { best=prev[s-1]; jump=1; }
      if (s>1 && s%2 && tokens[s] !== tokens[s-2] && prev[s-2] > best) { best=prev[s-2]; jump=2; }
      next[s]=best + (s%2 && short(form[s>>1]) ? voiced : row[tokens[s]]);
      back[f*states+s]=jump;
    }
    [prev,next]=[next,prev];
  }
  let s = prev[states-1] > prev[states-2] ? states-1 : states-2;
  if (!Number.isFinite(prev[s])) return null;
  const spans: [number,number][] = Array.from(form,()=>[Infinity,-Infinity]);
  for (let f=rows.length-1;f>=0;f--) {
    if (s%2) {
      const span=spans[s>>1];
      span[0]=from+f; span[1]=Math.max(span[1],from+f+1);
    }
    s-=back[f*states+s];
  }
  let supported=0, consonants=0;
  for (let k=0;k<form.length;k++) if (consonant(form[k])) {
    consonants++;
    const [a,b]=spans[k];
    for (let t=a;t<b;t++) if (rows[t-from][ids.get(form[k])!] >= Math.log(0.25)) { supported++; break; }
  }
  return { spans, consonants, supported };
}
