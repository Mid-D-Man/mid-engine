// Runs the wasm build of mid-paint-cpu-ffi the way a JavaScript host would:
// makes room in the module's memory, fills in the self-test paint list, renders
// it into a pixel buffer, wraps the pixels as the Uint8ClampedArray an ImageData
// takes, and compares their hash with the one every target must produce.
//
// It then does the same for the text scene (interface version 2): reads the bundled
// DejaVuSans.ttf, hands it to a text handle, draws the text self-test scene and compares
// the hash with the one pinned on x86_64. The font is found relative to this file; a
// second argument names another path.
//
//   cargo build --release --target wasm32-unknown-unknown -p mid-paint-cpu-ffi
//   node crates/mid-paint-cpu-ffi/tools/check.mjs target/wasm32-unknown-unknown/release/mid_paint_cpu_ffi.wasm

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const path = process.argv[2];
if (!path) {
  console.error('usage: node check.mjs <mid_paint_cpu_ffi.wasm>');
  process.exit(2);
}

const { instance } = await WebAssembly.instantiate(readFileSync(path), {});
const x = instance.exports;
const W = 64, H = 48, ITEM = 36, CLEAR = 0x101830ff;
const EXPECTED = 0xa4f2d86c3ef10871n;

const fnv1a = (bytes) => {
  let h = 0xcbf29ce484222325n;
  for (const b of bytes) h = BigInt.asUintN(64, (h ^ BigInt(b)) * 0x100000001b3n);
  return h;
};
const fail = (msg) => { console.error('FAIL: ' + msg); process.exit(1); };

if (x.mid_cpu_abi_version() !== 2) fail('abi version ' + x.mid_cpu_abi_version());

const count = x.mid_cpu_selftest_items(0, 0);
const itemsPtr = x.mid_cpu_alloc(count * ITEM);
const pixLen = W * H * 4;
const pixPtr = x.mid_cpu_alloc(pixLen);
const reportPtr = x.mid_cpu_alloc(32);
if (x.mid_cpu_selftest_items(itemsPtr, count) !== count) fail('items count changed');

// Each call below can grow the memory, so the view is taken after the last one.
const code = x.mid_cpu_render(itemsPtr, count, 0, 0, pixPtr, pixLen, W, H, W * 4, CLEAR, 0, 0, 0, reportPtr);
if (code !== 0) fail('render returned ' + code);

const pixels = new Uint8ClampedArray(x.memory.buffer, pixPtr, pixLen); // what new ImageData(pixels, W, H) takes
const report = new Uint32Array(x.memory.buffer, reportPtr, 8);
const hash = fnv1a(pixels);
console.log('drawn', report[0], 'text', report[1], 'glyphs', report[2], 'unknown', report[3], 'slots', report[7]);
console.log('hash 0x' + hash.toString(16).padStart(16, '0'), hash === EXPECTED ? 'matches' : 'DIFFERS');

x.mid_cpu_free(itemsPtr, count * ITEM);
x.mid_cpu_free(pixPtr, pixLen);
x.mid_cpu_free(reportPtr, 32);
const shapesOk = hash === EXPECTED && report[0] === 7 && report[7] === 1;

// ---- The text scene --------------------------------------------------------------------------------------------
const TW = 200, TH = 80, TEXT_EXPECTED = 0x8a00c6cb0efa4c91n;
const fontPath = process.argv[3] ?? fileURLToPath(new URL('../../../apps/editor-android/assets/fonts/DejaVuSans.ttf', import.meta.url));
const font = readFileSync(fontPath);
const tcount = x.mid_cpu_selftest_text_items(0, 0);
const poolLen = x.mid_cpu_selftest_text_pool(0, 0);
const tItems = x.mid_cpu_alloc(tcount * ITEM);
const tPool = x.mid_cpu_alloc(poolLen);
const fontPtr = x.mid_cpu_alloc(font.length);
const idPtr = x.mid_cpu_alloc(4);
const tPixLen = TW * TH * 4;
const tPix = x.mid_cpu_alloc(tPixLen);
const tReport = x.mid_cpu_alloc(44);
if (x.mid_cpu_selftest_text_items(tItems, tcount) !== tcount) fail('text items count changed');
if (x.mid_cpu_selftest_text_pool(tPool, poolLen) !== poolLen) fail('text pool length changed');
new Uint8Array(x.memory.buffer, fontPtr, font.length).set(font); // after the last allocation, which can move the memory
const handle = x.mid_cpu_text_new(0);
if (!handle) fail('no text handle');
const added = x.mid_cpu_text_add_font(handle, fontPtr, font.length, idPtr);
if (added !== 0) fail('add_font returned ' + added);
const tcode = x.mid_cpu_render_text(handle, tItems, tcount, tPool, poolLen, 0, 0, 0, tPix, tPixLen, TW, TH, TW * 4, CLEAR, 0, 0, 0, tReport);
if (tcode !== 0) fail('render_text returned ' + tcode);
const tHash = fnv1a(new Uint8Array(x.memory.buffer, tPix, tPixLen));
const tRep = new Uint32Array(x.memory.buffer, tReport, 11);
console.log('text: drawn', tRep[0], 'glyphs', tRep[8], 'left out', tRep[9], 'dropped', tRep[10]);
console.log('text hash 0x' + tHash.toString(16).padStart(16, '0'), tHash === TEXT_EXPECTED ? 'matches' : 'DIFFERS');
x.mid_cpu_text_free(handle);
x.mid_cpu_free(tItems, tcount * ITEM);
x.mid_cpu_free(tPool, poolLen);
x.mid_cpu_free(fontPtr, font.length);
x.mid_cpu_free(idPtr, 4);
x.mid_cpu_free(tPix, tPixLen);
x.mid_cpu_free(tReport, 44);
const textOk = tHash === TEXT_EXPECTED && tRep[0] === 3 && tRep[8] === 38 && tRep[10] === 0;
process.exit(shapesOk && textOk ? 0 : 1);
