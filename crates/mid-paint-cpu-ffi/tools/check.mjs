// Runs the wasm build of mid-paint-cpu-ffi the way a JavaScript host would:
// makes room in the module's memory, fills in the self-test paint list, renders
// it into a pixel buffer, wraps the pixels as the Uint8ClampedArray an ImageData
// takes, and compares their hash with the one every target must produce.
//
//   cargo build --release --target wasm32-unknown-unknown -p mid-paint-cpu-ffi
//   node crates/mid-paint-cpu-ffi/tools/check.mjs target/wasm32-unknown-unknown/release/mid_paint_cpu_ffi.wasm

import { readFileSync } from 'node:fs';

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

if (x.mid_cpu_abi_version() !== 1) fail('abi version ' + x.mid_cpu_abi_version());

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
process.exit(hash === EXPECTED && report[0] === 7 && report[7] === 1 ? 0 : 1);
