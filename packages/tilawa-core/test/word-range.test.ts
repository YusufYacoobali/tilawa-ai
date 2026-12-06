import { afterAll, expect, it } from "vitest";
import { tinyTilawa } from "./helpers.js";
const engine = await tinyTilawa();
afterAll(()=>engine.dispose());
const w=(surah:number,ayah:number,word:number)=>({surah,ayah,word});
it.each([
  [w(1,1,1),w(1,1,3)], [w(1,7,2),w(2,2,2)], [w(8,75,3),w(9,1,2)],
  [w(2,141,2),w(2,142,2)], [w(55,13,2),w(55,16,2)], [w(114,6,2),w(114,6,2)]
])("preserves ordered explicit boundaries %j to %j",async(from,to)=>{
  const session=engine.startMemorization({from,to});
  expect(session.passage).toEqual({from,to});
  await session.pushAudio(new Float32Array(1600),16000);
  await session.end();session.dispose();
});
it.each([[w(2,2,5),w(2,2,3)],[w(9,1,1),w(8,75,1)],[w(1,1,0),w(2,1,1)],[w(1,1,1),w(114,6,999)]])("rejects reversed or missing endpoints", (from,to)=>{
 expect(()=>engine.startMemorization({from,to})).toThrow(RangeError);
});
