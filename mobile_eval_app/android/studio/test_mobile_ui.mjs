import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const HTML_PATH = path.join(ROOT, 'src', 'main', 'assets', 'mobile_studio.html');
const html = fs.readFileSync(HTML_PATH, 'utf8');

// 1. Validate JS syntax of all <script> blocks
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
if (scripts.length < 2) throw new Error('Expected 2 <script> blocks');
scripts.forEach((m, i) => {
  new Function(m[1]);
  console.log(`JS_SYNTAX_OK: script[${i}]`);
});

// 2. Verify every data-i18n / data-i18n-ph / data-i18n-aria key exists in BOTH tr and en
const keys = [...new Set([...html.matchAll(/data-i18n(?:-(?:ph|aria))?="([^"]+)"/g)].map((m) => m[1]))];
const mainScript = scripts[1][1];
const trMatch = mainScript.match(/const I18N = \{\s*tr:\s*\{([\s\S]*?)\},\s*en:\s*\{/);
const enMatch = mainScript.match(/,\s*en:\s*\{([\s\S]*?)\},\s*\};/);
if (!trMatch || !enMatch) throw new Error('Could not locate I18N tr/en blocks');

const missingTr = keys.filter((k) => !new RegExp(`\\b${k}\\s*:`).test(trMatch[1]));
const missingEn = keys.filter((k) => !new RegExp(`\\b${k}\\s*:`).test(enMatch[1]));
console.log(`I18N_AUDIT: checked=${keys.length} missingTr=${missingTr.length} missingEn=${missingEn.length}`);
if (missingTr.length) console.error('Missing TR keys:', missingTr);
if (missingEn.length) console.error('Missing EN keys:', missingEn);

// 3. Verify zero developer/internal API strings leak into visible HTML body
const bodyHtml = html.split('<body>')[1].split('<script>')[0];
const forbidden = ['evren-llmapi', 'qwen3.8', 'EVREN + TTS', 'EVREN Bulut', 'EVREN Modeli', 'v2.1-evren'];
const leaks = forbidden.filter((s) => bodyHtml.includes(s));
console.log(`PLAY_STORE_CLEANLINESS: leaks=${leaks.length}`);
if (leaks.length) console.error('Visible leaks:', leaks);

// 4. Verify quota modal & video watch elements exist
const requiredIds = [
  'quotaPill', 'quotaModal', 'byokInput', 'btnByokSave', 'btnByokClear',
  'videoWatchCard', 'ytPlayerWrap', 'watchVideoPlayer', 'btnStuckHere',
  'stuckDrawer', 'tutorVideoBanner', 'btnReturnVideo',
];
const missingIds = requiredIds.filter((id) => !html.includes(`id="${id}"`));
console.log(`DOM_ELEMENTS: checked=${requiredIds.length} missing=${missingIds.length}`);
if (missingIds.length) console.error('Missing IDs:', missingIds);

if (missingTr.length || missingEn.length || leaks.length || missingIds.length) {
  process.exit(1);
}
console.log('ALL_MOBILE_UI_AUDITS_PASSED');
