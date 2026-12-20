#!/usr/bin/env python3
#
# Creates aad_a1_phone.html: one web page, with no other files, that runs the WebAssembly version of the search
# (aad_a1_wasm.wasm, see aad_a1_wasm.c) in a browser, for example on a smartphone.  The WebAssembly module and
# the input file (the example PDF) are stored inside the page, so the page can be sent to the phone and opened
# there (no web server is needed).
#
#   usage: make aad_a1_phone.html     (or: python3 scripts/make_phone_page.py, after make aad_a1_wasm.wasm)
#
import base64

wasm = base64.b64encode(open("aad_a1_wasm.wasm", "rb").read()).decode()
pdf = base64.b64encode(open("inputs/deti_4_2_37_original.pdf", "rb").read()).decode()

page = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AAD A1 - SHA1 search in WebAssembly</title>
<style>body{font-family:sans-serif;margin:12px} button{font-size:18px;padding:10px 14px;margin:4px 4px 4px 0} pre{white-space:pre-wrap;word-break:break-all;background:#eef3f9;padding:8px;font-size:13px}</style>
</head><body>
<h3>AAD 2026/2027, assignment A1: SHA1 search in WebAssembly</h3>
<p>Input: deti_4_2_37_original.pdf (one SHA1 chunk update per attempt). One thread. Keep this page open and the screen on.</p>
<button id="bench">Benchmark (2 x 60 s)</button><button id="search">Search (finds x)</button>
<pre id="out"></pre>
<script>
const WASM = "@WASM@";
const PDF = "@PDF@";
const SECONDS = globalThis.A1_SECONDS || 60;
const out = document.getElementById("out");
const log = (s) => { out.textContent += s + "\n"; };
const bytes = (b64) => Uint8Array.from(atob(b64),(c) => c.charCodeAt(0));
const pause = () => new Promise((r) => setTimeout(r,0));   // lets the browser update the page
const now = () => performance.now() * 1e-3;

// same as in aad_a1_wasm.js: the unused function table of the module is declared with 32-bit indices
function fixTable(m)
{
  const leb = (i) => { let r = 0, s = 0, b; do { b = m[i++]; r |= (b & 0x7f) << s; s += 7; } while(b >= 0x80); return [r,i]; };
  const copy = m.slice();
  for(let i = 8;i < copy.length;)
  {
    const id = copy[i], [len,j] = leb(i + 1);
    if(id === 4 && copy[j] === 1 && copy[j + 1] === 0x70)
      copy[j + 2] &= ~4;
    if(id === 9)
      return m;
    i = j + len;
  }
  return copy;
}

let w = null, perBlock = 0;
function load()
{
  if(w !== null)
    return true;
  try
  {
    w = new WebAssembly.Instance(new WebAssembly.Module(fixTable(bytes(WASM))),{}).exports;
  }
  catch(e)
  {
    log("This browser cannot run the module (it needs WebAssembly with 64-bit memory and SIMD): " + e);
    w = null;
    return false;
  }
  const data = bytes(PDF), p = w.a1w_alloc(BigInt(data.length));
  new Uint8Array(w.memory.buffer).set(data,Number(p));
  if(w.a1w_create(0,p,BigInt(data.length)) !== 0) { log("the input file cannot be handled"); w = null; return false; }
  perBlock = 2 ** w.a1w_block_bits() * w.a1w_n_chunks();
  log("device: " + navigator.userAgent + " (" + (navigator.hardwareConcurrency || "?") + " logical processors)");
  return true;
}

async function bench()
{
  if(!load()) return;
  for(const [name,engine] of [["scalar",0],["simd",1]])
  {
    log("running " + name + " for " + SECONDS + " s ...");
    await pause();
    const t0 = now();
    let blocks = 0;
    for(let block = 1000n;now() - t0 < SECONDS;block++) { w.a1w_block(engine,block); blocks++; await pause(); }
    const t = now() - t0, updates = blocks * perBlock;
    log("bench wasm " + name.padEnd(7) + " pdf threads=1 chunks/attempt=1  " + blocks + " blocks, " + t.toFixed(2) + " s: " + updates + " chunk updates (" + (1e-6 * updates / t).toFixed(2) + " million per second, " + (60 * updates / t).toPrecision(4) + " per minute)");
  }
  log("done");
}

async function search()
{
  if(!load()) return;
  log("searching (32 zero bits, SIMD engine) ...");
  await pause();
  const t0 = now();
  let x = null, blocks = 0;
  for(let block = 0n;x === null;block++)
  {
    const n = w.a1w_block(1,block);
    blocks++;
    for(let i = 0;i < n;i++) { const h = w.a1w_hit(i); if(x === null || h < x) x = h; }
    if(blocks % 4 === 0) { out.textContent = out.textContent.replace(/ \[\d+ blocks\]\n$/,"\n").replace(/\n$/," [" + blocks + " blocks]\n"); }
    await pause();
  }
  const t = now() - t0;
  log("hit for x = " + x + " after " + blocks + " blocks, " + t.toFixed(2) + " s, " + (1e-6 * blocks * perBlock / t).toFixed(2) + " million chunk updates per second");
  log("(the other programs find x = 495931786 for this file)");
}

const run = (f) => async () => { document.getElementById("bench").disabled = document.getElementById("search").disabled = true; try { await f(); } catch(e) { log("error: " + e); } document.getElementById("bench").disabled = document.getElementById("search").disabled = false; };
document.getElementById("bench").onclick = run(bench);
document.getElementById("search").onclick = run(search);
</script></body></html>
"""
open("aad_a1_phone.html", "w").write(page.replace("@WASM@", wasm).replace("@PDF@", pdf))
print("created aad_a1_phone.html (send it to the phone and open it with the browser)")
