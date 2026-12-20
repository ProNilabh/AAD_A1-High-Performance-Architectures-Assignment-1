//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// Runs the WebAssembly version of the search (aad_a1_wasm.wasm, made from aad_a1_wasm.c) with node
//
//   node aad_a1_wasm.js search <scalar|simd> <input> <output>
//   node aad_a1_wasm.js bench <scalar|simd> <input> [-t seconds]
//
// The module uses the 64-bit memory model of WebAssembly, so pointers and 64-bit integers are BigInt values here.
// Older versions of node need the option --experimental-wasm-memory64 (see the makefile).
//
const fs = require("fs");
const crypto = require("crypto");
const path = require("path");

let args = process.argv.slice(2), seconds = 60;
const k = args.indexOf("-t");
if(k >= 0) { seconds = parseFloat(args[k + 1]); args.splice(k,2); }
const types = { pdf: 0, png: 1, ppm: 2, jpg: 3 };
const engines = { scalar: 0, simd: 1 };
const [cmd,engineName,input,output] = args;
const ext = (input || "").split(".").pop();
if(!(cmd === "search" && args.length === 4) && !(cmd === "bench" && args.length === 3) || !(engineName in engines) || !(ext in types))
{
  console.error("usage: node aad_a1_wasm.js search <scalar|simd> <input.pdf|png|ppm|jpg> <output>\n       node aad_a1_wasm.js bench <scalar|simd> <input> [-t seconds]");
  process.exit(1);
}
const zeroBits = (hex) => { let n = 0; for(let i = hex.length - 1;i >= 0;i--) { const d = parseInt(hex[i],16); if(d === 0) n += 4; else { n += Math.clz32(d & -d) ^ 31; break; } } return n; };

// Recent versions of the linker give the (empty, never used) function table of the module 64-bit indices, which
// older versions of node do not accept yet ("invalid table elements limits flags").  The module has no indirect
// calls, so the table can safely be declared with 32-bit indices: clear that flag (bit 2) in the table section.
function loadModule(name)
{
  const m = fs.readFileSync(name);
  const leb = (i) => { let r = 0, s = 0, b; do { b = m[i++]; r |= (b & 0x7f) << s; s += 7; } while(b >= 0x80); return [r,i]; };
  for(let i = 8;i < m.length;)
  {
    const id = m[i], [len,j] = leb(i + 1);
    if(id === 4 && m[j] === 1 && m[j + 1] === 0x70)   // table section: one table of function references
      m[j + 2] &= ~4;
    if(id === 9)                                      // an element section: the table is used, leave it alone
      return fs.readFileSync(name);
    i = j + len;
  }
  return m;
}
const w = new WebAssembly.Instance(new WebAssembly.Module(loadModule(path.join(__dirname,"aad_a1_wasm.wasm"))),{}).exports;
const data = fs.readFileSync(input);
const p = w.a1w_alloc(BigInt(data.length));
new Uint8Array(w.memory.buffer).set(data,Number(p));
if(w.a1w_create(types[ext],p,BigInt(data.length)) !== 0)
{
  console.error(input + ": this file cannot be handled");
  process.exit(1);
}
const engine = engines[engineName], chunks = w.a1w_n_chunks(), perBlock = 2 ** w.a1w_block_bits() * chunks;
console.error(`${input}: ${ext} file, ${chunks} SHA1 chunk${chunks === 1 ? "" : "s"} per attempt, WebAssembly engine ${engineName}, 1 thread`);
const t0 = process.hrtime.bigint();
const elapsed = () => Number(process.hrtime.bigint() - t0) * 1e-9;
let blocks = 0;
if(cmd === "bench")
{
  for(let block = 1000n;elapsed() < seconds;block++) { w.a1w_block(engine,block); blocks++; }
  const t = elapsed(), updates = blocks * perBlock;
  console.log(`bench wasm ${engineName.padEnd(7)} ${ext} threads=1 chunks/attempt=${chunks}  ${blocks} blocks, ${t.toFixed(2)} s: ${updates} chunk updates (${(1e-6 * updates / t).toFixed(2)} million per second, ${(60 * updates / t).toPrecision(4)} per minute)`);
}
else
{
  let x = null, last = 0;
  for(let block = 0n;x === null;block++)
  {
    const n = w.a1w_block(engine,block);
    blocks++;
    for(let i = 0;i < n;i++) { const h = w.a1w_hit(i); if(x === null || h < x) x = h; }
    if(elapsed() - last >= 10) { last = elapsed(); console.error(`  [${last.toFixed(1).padStart(6)} s] ${blocks} blocks done, ${(1e-6 * blocks * perBlock / last).toFixed(1)} million chunk updates per second`); }
  }
  const t = elapsed(), q = Number(w.a1w_apply(x)), size = Number(w.a1w_size());
  const out = Buffer.from(new Uint8Array(w.memory.buffer).slice(q,q + size));
  const sha = crypto.createHash("sha1").update(out).digest("hex");   // independent check (node, not the module)
  console.error(`hit for x = ${x} (0x${x.toString(16).padStart(10,"0")}) after ${blocks} blocks, ${t.toFixed(2)} s, ${(1e-6 * blocks * perBlock / t).toFixed(2)} million chunk updates per second`);
  if((parseInt(sha.slice(32),16) & (w.a1w_zmask() >>> 0)) !== 0) { console.error("internal error: the hash of the modified file is " + sha); process.exit(1); }
  fs.writeFileSync(output,out);
  console.log(`${sha}  ${output}  (${zeroBits(sha)} trailing zero bits)`);
}
