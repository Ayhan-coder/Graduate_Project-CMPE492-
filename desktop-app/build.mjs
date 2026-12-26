import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const RECORDER_NM = path.resolve(ROOT, '..', 'presentation', 'recorder-app', 'node_modules');

// Reuse @electron/packager (ESM) already installed in presentation/recorder-app/node_modules
const { packager } = await import(
  pathToFileURL(path.join(RECORDER_NM, '@electron', 'packager', 'dist', 'index.js')).href
);

const out = path.join(ROOT, 'dist');
const appPaths = await packager({
  dir: ROOT,
  name: 'EduTerm AI',
  platform: 'win32',
  arch: 'x64',
  electronVersion: '42.3.3', // already cached in %LOCALAPPDATA%\electron\Cache
  out,
  overwrite: true,
  asar: true,
  prune: false,
  icon: path.join(ROOT, 'assets', 'icon.ico'),
  appVersion: '1.0.0',
  appCopyright: 'Ali Ayhan Gunder — Bogazici University CMPE 492',
  ignore: [/^\/dist/, /^\/build\.mjs$/, /^\/make_icon\.py$/],
  win32metadata: {
    CompanyName: 'Bogazici University CMPE 492',
    FileDescription: 'EduTerm AI — Bilingual Lecture Scaffolding & Socratic Tutor Studio',
    ProductName: 'EduTerm AI',
    InternalName: 'EduTerm AI',
  },
});
console.log('BUILT_ELECTRON_EXE:', appPaths.join(', '));
