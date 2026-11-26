// Token Radar — reads the sealed DefiLlama snapshot and writes a ranked board,
// a data file for the dashboard, copies the dashboard and screenshots, and
// writes the dossier the judge reads.
//
// Node 22, standard library only. Run with:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildRadar, dataScript, parseSnapshot, boardIssue } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));

// Limits from the scorer's gate (reference/gate.json)
const TEXT_MAX_BYTES = 65536;
const SCREENSHOT_MAX_FILES = 4;
const SCREENSHOT_MAX_BYTES = 524288;

function findArg(name) { const a = process.argv.slice(2); const i = a.indexOf(name); if (i < 0) return null; return a[i + 1] ?? null; }

function requiredArg(name) {
  // Try environment variable first (avoids Node option parsing issues with tsx)
  const envVal = process.env['INPUT_FILE'] ?? process.env['INPUT_PATH'];
  if (envVal) return envVal;
  const val = findArg(name);
  if (!val) throw new Error(`missing --${name}`);
  return val;
}

function outputDir() {
  return process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
}

function copyDir(src, dst) {
  mkdirSync(dst, { recursive: true });
  for (const entry of readdirSync(src)) {
    const s = join(src, entry);
    const d = join(dst, entry);
    const st = statSync(s);
    if (st.isDirectory()) {
      copyDir(s, d);
    } else {
      copyFileSync(s, d);
    }
  }
}

function main() {
  const inputPath = requiredArg('input');
  const outDir = outputDir();
  mkdirSync(outDir, { recursive: true });

  const raw = readFileSync(inputPath, 'utf8');
  const snap = parseSnapshot(raw);
  const { board, radar } = buildRadar(snap);
  const issue = boardIssue(board, snap);
  if (issue !== null) {
    process.stderr.write(`token radar: the model wrote a board the gate refuses: ${issue}\n`);
    process.exit(1);
  }

  writeFileSync(join(outDir, 'board.json'), JSON.stringify({ rows: board }, null, 2) + '\n');
  writeFileSync(join(outDir, 'data.js'), dataScript(board, snap));

  copyDir(join(here, 'dashboard'), join(outDir, 'dashboard'));
  const shotsDir = join(here, 'screenshots');
  if (existsSync(shotsDir)) {
    copyDir(shotsDir, join(outDir, 'screenshots'));
  }

  const dossier = buildDossier(outDir, {
    text_max_bytes: TEXT_MAX_BYTES,
    screenshots: { max: SCREENSHOT_MAX_FILES, max_bytes: SCREENSHOT_MAX_BYTES },
    dashboard: { max_files: 400, max_bytes: 4 * 1024 * 1024 }
  });
  writeFileSync(join(outDir, 'dossier.json'), dossier);

  const w = radar.watchlist_size;
  const e = radar.early_size;
  const l = radar.live_size;
  const r = board.length;
  console.log(`token radar: ${snap.protocols.length} protocols, ${w} on the watchlist, ${r} rows scored (${e} early, ${l} live set aside)`);
  console.log(`token radar: wrote ${join(outDir, 'board.json')}, ${join(outDir, 'data.js')}, ${join(outDir, 'dashboard')} and ${join(outDir, 'dossier.json')}`);
}

main();
