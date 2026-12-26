import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const DESKTOP_ROOT = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(DESKTOP_ROOT, '..');
const EXP_SRC = path.join(REPO_ROOT, 'experiments');
const STAGE_ROOT = path.join(DESKTOP_ROOT, 'installer_stage');
const STAGE_PY = path.join(STAGE_ROOT, 'python');
const STAGE_APP = path.join(STAGE_ROOT, 'app');
const RECORDER_NM = path.join(REPO_ROOT, 'presentation', 'recorder-app', 'node_modules');

function findBinary(candidates) {
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  return null;
}

function findWingetFfmpeg(name) {
  const pkgBase = path.join(process.env.LOCALAPPDATA || '', 'Microsoft', 'WinGet', 'Packages');
  if (!fs.existsSync(pkgBase)) return null;
  for (const dir of fs.readdirSync(pkgBase)) {
    if (!dir.startsWith('Gyan.FFmpeg')) continue;
    const full = path.join(pkgBase, dir);
    const stack = [full];
    while (stack.length) {
      const cur = stack.pop();
      for (const entry of fs.readdirSync(cur, { withFileTypes: true })) {
        const p = path.join(cur, entry.name);
        if (entry.isDirectory()) stack.push(p);
        else if (entry.name.toLowerCase() === name.toLowerCase()) return p;
      }
    }
  }
  return null;
}

function copyFiltered(src, dest, skipDirNames = new Set(['__pycache__', 'temp', 'generated_videos', '.git'])) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (entry.isDirectory() && skipDirNames.has(entry.name)) continue;
    if (entry.name.endsWith('.pyc') || entry.name.endsWith('.pyo')) continue;
    const s = path.join(src, entry.name);
    const d = path.join(dest, entry.name);
    if (entry.isDirectory()) copyFiltered(s, d, skipDirNames);
    else fs.copyFileSync(s, d);
  }
}

console.log('[1/4] Packaging fresh Electron app into installer_stage/app...');
if (!fs.existsSync(path.join(STAGE_PY, 'python.exe'))) {
  throw new Error('Embedded Python not found at ' + STAGE_PY);
}

fs.rmSync(STAGE_APP, { recursive: true, force: true });
const tmpPackOut = path.join(STAGE_ROOT, '_pack_tmp');
fs.rmSync(tmpPackOut, { recursive: true, force: true });

const { packager } = await import(
  pathToFileURL(path.join(RECORDER_NM, '@electron', 'packager', 'dist', 'index.js')).href
);

const appPaths = await packager({
  dir: DESKTOP_ROOT,
  name: 'EduTerm AI',
  platform: 'win32',
  arch: 'x64',
  electronVersion: '42.3.3',
  out: tmpPackOut,
  overwrite: true,
  asar: true,
  prune: false,
  icon: path.join(DESKTOP_ROOT, 'assets', 'icon.ico'),
  appVersion: '1.0.0',
  appCopyright: 'Ali Ayhan Gunder — Bogazici University CMPE 492',
  ignore: [/^\/dist/, /^\/installer_stage/, /^\/build.*\.mjs$/, /^\/make_icon\.py$/, /^\/installer\.iss$/],
  win32metadata: {
    CompanyName: 'Bogazici University CMPE 492',
    FileDescription: 'EduTerm AI — Bilingual Lecture Scaffolding & Socratic Tutor Studio',
    ProductName: 'EduTerm AI',
    InternalName: 'EduTerm AI',
  },
});

fs.renameSync(appPaths[0], STAGE_APP);
fs.rmSync(tmpPackOut, { recursive: true, force: true });

const resDir = path.join(STAGE_APP, 'resources');
const resBin = path.join(resDir, 'bin');
const resPy = path.join(resDir, 'python');
const resExp = path.join(resDir, 'backend', 'experiments');

console.log('[2/4] Bundling ffmpeg, ffprobe, and node...');
fs.mkdirSync(resBin, { recursive: true });
const ffmpegSrc = findWingetFfmpeg('ffmpeg.exe');
const ffprobeSrc = findWingetFfmpeg('ffprobe.exe');
const nodeSrc = findBinary(['C:\\Program Files\\nodejs\\node.exe', process.execPath]);
if (!ffmpegSrc || !ffprobeSrc) throw new Error('ffmpeg.exe or ffprobe.exe not found');
if (!nodeSrc) throw new Error('node.exe not found');
fs.copyFileSync(ffmpegSrc, path.join(resBin, 'ffmpeg.exe'));
fs.copyFileSync(ffprobeSrc, path.join(resBin, 'ffprobe.exe'));
fs.copyFileSync(nodeSrc, path.join(resBin, 'node.exe'));

console.log('[3/4] Bundling EduTerm backend & static UI...');
fs.mkdirSync(resExp, { recursive: true });
for (const pyFile of [
  'run_gui.py',
  'evren_llm.py',
  'run_llm.py',
  'fetch_models.py',
  'enriched_schema.py',
  'dual_asr_audit.py',
  '.env',
]) {
  const src = path.join(EXP_SRC, pyFile);
  if (fs.existsSync(src)) fs.copyFileSync(src, path.join(resExp, pyFile));
}
copyFiltered(path.join(EXP_SRC, 'gui'), path.join(resExp, 'gui'));

// Copy lightweight metadata files from experiments/data (no audio/video blobs)
const dataSrc = path.join(EXP_SRC, 'data');
const dataDst = path.join(resExp, 'data');
if (fs.existsSync(dataSrc)) {
  fs.mkdirSync(dataDst, { recursive: true });
  for (const f of ['manifest.jsonl', 'sources.json', 'gold_terms.json']) {
    const s = path.join(dataSrc, f);
    if (fs.existsSync(s)) fs.copyFileSync(s, path.join(dataDst, f));
  }
}

console.log('[4/4] Linking/copying embedded Python 3.12 runtime...');
// Remove caches/tests from site-packages to keep installer lean
const siteDir = path.join(STAGE_PY, 'Lib', 'site-packages');
if (fs.existsSync(siteDir)) {
  const stack = [siteDir];
  while (stack.length) {
    const cur = stack.pop();
    for (const entry of fs.readdirSync(cur, { withFileTypes: true })) {
      const p = path.join(cur, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === '__pycache__' || entry.name === 'tests' || entry.name === 'test') {
          fs.rmSync(p, { recursive: true, force: true });
        } else {
          stack.push(p);
        }
      }
    }
  }
}
fs.cpSync(STAGE_PY, resPy, { recursive: true });

console.log('STAGE_APP_READY:', STAGE_APP);
