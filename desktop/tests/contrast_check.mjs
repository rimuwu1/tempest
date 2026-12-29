import { readFileSync } from "node:fs";
const css = readFileSync(new URL("../ui/tokens.css", import.meta.url), "utf8");
const blocks = { dark: css.slice(0, css.indexOf('[data-theme="light"]')), light: css.slice(css.indexOf('[data-theme="light"]')) };
const get = (block, name) => { const m = block.match(new RegExp(`--${name}:\\s*(#[0-9a-fA-F]{6})`)); if (!m) throw new Error(`missing --${name}`); return m[1]; };
const lum = hex => { const c = [1,3,5].map(i => parseInt(hex.slice(i, i+2), 16) / 255).map(v => v <= .03928 ? v / 12.92 : Math.pow((v + .055) / 1.055, 2.4)); return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]; };
const ratio = (a, b) => { const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x); return (hi + .05) / (lo + .05); };
let fail = false;
for (const [theme, block] of Object.entries(blocks)) for (const bg of ["bg", "surface"]) {
  const r = ratio(get(block, "fg"), get(block, bg)); console.log(`${theme} --fg on --${bg}: ${r.toFixed(2)}:1`);
  if (r < 4.5) { console.error(`FAIL ${theme} fg/bg`); fail = true; }
}
process.exit(fail ? 1 : 0);
