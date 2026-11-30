// Runs the wasm32 module built from tools/wasm-hash and compares the hash of
// every editor scene with the value pinned in tests/golden/scenes.rs.
//
//   cargo build --release --target wasm32-unknown-unknown \
//       --manifest-path crates/mid-paint-cpu/tools/wasm-hash/Cargo.toml
//   node crates/mid-paint-cpu/tools/wasm-hash/check.mjs \
//       crates/mid-paint-cpu/tools/wasm-hash/target/wasm32-unknown-unknown/release/mid_paint_cpu_wasm_hash.wasm

import { readFileSync } from 'node:fs';

const path = process.argv[2];
if (!path) {
  console.error('usage: node check.mjs <module.wasm>');
  process.exit(2);
}

// The editor reads a clock through the host (mid-time on wasm). It only feeds a
// timing label, which this backend does not draw, so a constant is fine and keeps
// the run repeatable.
const imports = { env: { mid_time_now_ms: () => 0 } };
const { instance } = await WebAssembly.instantiate(readFileSync(path), imports);
const x = instance.exports;
const hex = (v) => '0x' + BigInt.asUintN(64, v).toString(16).padStart(16, '0');
let bad = 0;
for (let i = 0; i < x.scene_count(); i++) {
  if (x.scene_exact(i) === 1) {
    const got = x.scene_hash(i);
    const want = x.expected_hash(i);
    const ok = got === want;
    console.log(`scene ${i} exact   ${hex(got)} ${ok ? 'matches' : 'DIFFERS from ' + hex(want)}`);
    if (!ok) bad += 1;
  } else {
    // The editor's 3D projection differs in the last bits between targets, so
    // these scenes only have to be close; see scenes::EXACT.
    let ok = true;
    const parts = [];
    for (let k = 0; k < 4; k++) {
      const got = x.scene_sig(i, k);
      const want = x.expected_sig(i, k);
      const diff = got > want ? got - want : want - got;
      if (diff * 1000000n > (want > 0n ? want : 1n) * BigInt(x.tolerance_ppm(k))) ok = false;
      parts.push(`${got}/${want}`);
    }
    console.log(`scene ${i} close   ${parts.join(' ')} ${ok ? 'within tolerance' : 'TOO FAR'}`);
    if (!ok) bad += 1;
  }
}
process.exit(bad === 0 ? 0 : 1);
