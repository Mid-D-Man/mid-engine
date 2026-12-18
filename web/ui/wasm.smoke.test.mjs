// Smoke test of the real wasm module, called from Node the way the page calls it: fonts go in by name, the text is built, the solver is told
// the text's size and the engine's own picture comes out. It needs the module built for Node (`wasm-pack build web/mid-ui-wasm --target
// nodejs`), so it runs where MID_UI_WASM_PKG points at the generated `mid_ui_wasm.js`, and is skipped without it.
//
//   MID_UI_WASM_PKG=web/mid-ui-wasm/pkg-node/mid_ui_wasm.js node --test web/ui/wasm.smoke.test.mjs
//
// The first run of this module (2026-12-11) found a bug no native test had: leaves that size themselves to their text wrapped onto two
// lines, because padding added to the measured width and taken off again came back a hair narrower. The heights below pin that.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const pkg = process.env.MID_UI_WASM_PKG;
const skip = pkg ? false : 'MID_UI_WASM_PKG is not set';
const wasm = pkg ? createRequire(import.meta.url)(path.resolve(pkg)) : null;

const example = (name) => fs.readFileSync(path.join(root, 'crates/mid-ui-mxui/examples', name), 'utf8');
// The fonts the text example asks for, by the names it uses: the regular one is the Android app's asset, the others are the page's.
const fontFile = (name) => (name === 'DejaVuSans' ? path.join(root, 'apps/editor-android/assets/fonts/DejaVuSans.ttf') : path.join(root, 'web/ui/fonts', name + '.ttf'));
const font = fs.readFileSync(fontFile('DejaVuSans'));
const giveFonts = (pg) => { for (const need of JSON.parse(pg.font_needs_json())) pg.set_font(need.name, fs.readFileSync(fontFile(need.name))); };
const px = (rgba, w, x, y) => { const i = (y * w + x) * 4; return ((rgba[i] << 24) | (rgba[i + 1] << 16) | (rgba[i + 2] << 8) | rgba[i + 3]) >>> 0; };
const count = (rgba, color) => { let n = 0; for (let i = 0; i < rgba.length; i += 4) if ((((rgba[i] << 24) | (rgba[i + 1] << 16) | (rgba[i + 2] << 8) | rgba[i + 3]) >>> 0) === color) n++; return n; };
const byId = (pg) => Object.fromEntries(JSON.parse(pg.describe_json()).map((n) => [n.id, n]));

test('the text example asks for its font by name and has no text until it is built', { skip }, () => {
  const pg = new wasm.Playground(example('text.mxui'));
  assert.equal(pg.node_count(), 7);
  assert.deepEqual(JSON.parse(pg.font_needs_json()), [
    { id: 'ui', name: 'DejaVuSans' },
    { id: 'ui_bold', name: 'DejaVuSans-Bold' },
    { id: 'ui_italic', name: 'DejaVuSans-Oblique' },
  ]);
  assert.equal(pg.has_text(), false);
  assert.equal(pg.render_rgba(10, 10), undefined);
  assert.deepEqual(JSON.parse(pg.render_info_json()), { glyphs: 0, left_out: 0, dropped: 0 });
  pg.free();
});

test('building the text without the font throws and leaves the module without text', { skip }, () => {
  const pg = new wasm.Playground(example('text.mxui'));
  assert.throws(() => pg.build_text(14), /no font could be loaded/);
  assert.equal(pg.has_text(), false);
  assert.equal(pg.render_rgba(10, 10), undefined);
  // The bytes are kept by the name the file asked for, and only by that name.
  pg.set_font('SomethingElse', font);
  assert.throws(() => pg.build_text(14), /no font could be loaded/);
  pg.free();
});

test('with the fonts the solver is told the text size, leaves are one line high, and the picture is drawn', { skip }, () => {
  const pg = new wasm.Playground(example('text.mxui'));
  giveFonts(pg);
  assert.deepEqual(JSON.parse(pg.build_text(14)), []);
  assert.equal(pg.has_text(), true);
  pg.layout(500, 400);
  const n = byId(pg);
  assert.equal(n.body.w, 380);
  assert.ok(n.body.h > 50, `a paragraph that wraps is more than one line: ${n.body.h}`);
  assert.ok(n.heading.h > 30 && n.heading.h < 45, `the heading is one line (22.4 pixels and padding): ${n.heading.h}`);
  assert.ok(n.footer.h > 18 && n.footer.h < 28, `the footer is one line (11.9 pixels and padding): ${n.footer.h}`);
  assert.deepEqual([n.play.w, n.play.h], [160, 34]);
  assert.ok(n.heading.y < n.hint.y && n.hint.y < n.body.y && n.body.y < n.quote.y && n.quote.y < n.play.y && n.play.y < n.footer.y, 'the column keeps its order');

  const w = 500, h = 400;
  const rgba = pg.render_rgba(w, h);
  assert.ok(rgba instanceof Uint8Array);
  assert.equal(rgba.length, w * h * 4);
  // The panel is 420 by 330 at the corner: its last pixel is its color, and outside it the picture is transparent (straight RGBA zeros).
  assert.equal(px(rgba, w, 419, 329), 0x161b22ff);
  assert.equal(px(rgba, w, 450, 380), 0);
  assert.ok(count(rgba, 0x2f81f7ff) > 3000, 'the button is drawn in its color');
  assert.ok(count(rgba, 0xffc040ff) > 3, 'the key style is orange');
  assert.ok(count(rgba, 0xff7b72ff) > 3, 'the bad style is red');
  const info = JSON.parse(pg.render_info_json());
  assert.ok(info.glyphs > 200, JSON.stringify(info));
  assert.equal(info.left_out, 0);
  assert.equal(info.dropped, 0);
  // The draw list says where the text goes: the panel's fill and one content command for each text node.
  const kinds = JSON.parse(pg.draw_list_json()).map((c) => c.t).sort();
  assert.deepEqual(kinds, ['content', 'content', 'content', 'content', 'content', 'content', 'fill', 'fill']);
  pg.free();
});

test('sides out of range draw nothing', { skip }, () => {
  const pg = new wasm.Playground(example('text.mxui'));
  giveFonts(pg);
  pg.build_text(14);
  pg.layout(100, 100);
  assert.equal(pg.render_rgba(0, 10), undefined);
  assert.equal(pg.render_rgba(10, 0), undefined);
  assert.equal(pg.render_rgba(4097, 10), undefined);
  assert.equal(pg.render_rgba(4096, 1).length, 4096 * 4);
  pg.free();
});

test('every other bundled example loads, asks for no fonts and falls back as designed', { skip }, () => {
  for (const f of ['tests/fixtures/real.mxui', 'tests/fixtures/row_weights.mxui', 'tests/fixtures/minimal_table.mxui', 'examples/hud.mxui']) {
    const src = fs.readFileSync(path.join(root, 'crates/mid-ui-mxui', f), 'utf8');
    const pg = new wasm.Playground(src);
    pg.layout(640, 400);
    assert.ok(pg.node_count() >= 1, f);
    assert.deepEqual(JSON.parse(pg.font_needs_json()), [], f);
    assert.throws(() => pg.build_text(14), /no font could be loaded/, f);
    assert.equal(pg.has_text(), false, f);
    assert.equal(pg.render_rgba(64, 64), undefined, f);
    JSON.parse(pg.draw_list_json());
    pg.free();
  }
});

test('a source the parser refuses throws a message', { skip }, () => {
  assert.throws(() => new wasm.Playground('hello'), /source error/);
});
