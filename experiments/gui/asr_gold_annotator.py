#!/usr/bin/env python3
"""EduTerm AI - ASR Gold Transcript Studio (Altın ASR Transkript Stüdyosu).

Local web app for expanding the verified ASR Gold set
(`experiments/data/manifest.jsonl` and `experiments/data/gold/<id>.txt`) with:
  - Independent Dual-Model ASR transcription (at least 2 distinct local Whisper models)
  - Automated word-level Cross-Audit & Disagreement Detection + Repetition Loop Alerts
  - Audio-synchronized playback (HTTP Range 206) — click any disagreement to jump to its timestamp
  - Human-in-the-loop verification: accept Model A / Model B, or report & fix errors
    (including reporting errors on selected text even where both models agreed)
  - Persistent audit logs (`experiments/data/asr_audit_reports/`) and atomic manifest saves
"""

from __future__ import annotations

import http.server
import json
import logging
import mimetypes
import os
import re
import socket
import socketserver
import sys
import threading
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import dual_asr_audit as dual_asr  # noqa: E402

EXP_DIR = ROOT_DIR / "experiments"
DATA_DIR = EXP_DIR / "data"
GOLD_MANIFEST = DATA_DIR / "manifest.jsonl"
GOLD_TEXT_DIR = DATA_DIR / "gold"
CANDIDATE_MANIFESTS = [
    DATA_DIR / "manifest_32_machine.jsonl",
    DATA_DIR / "manifest_100plus.jsonl",
]

GOLD_TEXT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ASRGoldStudio")

_WRITE_LOCK = threading.Lock()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def _resolve_audio_path(audio_rel: Optional[str]) -> Optional[Path]:
    if not audio_rel:
        return None
    p = EXP_DIR / audio_rel
    if p.exists() and p.is_file():
        return p
    p2 = ROOT_DIR / audio_rel
    if p2.exists() and p2.is_file():
        return p2
    return None


def _load_machine_transcript(clip_id: str, transcript_rel: Optional[str]) -> str:
    candidates = []
    if transcript_rel:
        candidates.append(EXP_DIR / transcript_rel)
    candidates.append(EXP_DIR / "outputs" / "transcripts" / "machine_only" / f"{clip_id}.json")
    for p in candidates:
        if p.exists() and p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(obj, dict):
                    if obj.get("full_text"):
                        return str(obj["full_text"]).strip()
                    if obj.get("text"):
                        return str(obj["text"]).strip()
                    segs = obj.get("segments") or obj.get("chunks") or []
                    if segs:
                        return " ".join(str(s.get("text", "")).strip() for s in segs if isinstance(s, dict)).strip()
            except Exception:
                pass
    return ""


def _canonical_audio_key(audio_rel: Optional[str]) -> str:
    if not audio_rel:
        return ""
    return Path(audio_rel).name.lower()


def load_all_asr_clips() -> List[Dict[str, Any]]:
    gold_rows = _read_jsonl(GOLD_MANIFEST)
    gold_by_id: Dict[str, Dict[str, Any]] = {}
    gold_audio_names: set[str] = set()
    for r in gold_rows:
        cid = str(r.get("id", "")).strip()
        if not cid:
            continue
        gold_by_id[cid] = r
        ak = _canonical_audio_key(r.get("audio"))
        if ak:
            gold_audio_names.add(ak)

    clips_map: Dict[str, Dict[str, Any]] = {}

    # 1. Existing gold clips first
    for cid, r in gold_by_id.items():
        audio_path = _resolve_audio_path(r.get("audio"))
        ref_text = str(r.get("reference") or "").strip()
        if not ref_text and r.get("reference_file"):
            rf = EXP_DIR / str(r["reference_file"])
            if rf.exists():
                ref_text = rf.read_text(encoding="utf-8", errors="replace").strip()
        dur = r.get("duration_s") or r.get("duration_measured_s") or r.get("duration_declared_s") or 0
        cached = dual_asr.load_cached_dual_asr(cid)
        clips_map[cid] = {
            "id": cid,
            "lang": str(r.get("lang", "tr")).lower(),
            "title": str(r.get("title") or cid),
            "domain": str(r.get("domain") or "Gold Reference"),
            "duration_s": float(dur) if dur else 0.0,
            "audio": str(r.get("audio") or ""),
            "audio_exists": audio_path is not None,
            "source_url": str(r.get("source_url") or ""),
            "is_gold": True,
            "gold_how": str(r.get("gold_how") or "human_post_edited_asr"),
            "reference": ref_text,
            "machine_draft": _load_machine_transcript(cid, None),
            "has_dual_asr": cached is not None,
            "dual_agreement_pct": cached["cross_audit"]["agreement_pct"] if cached and cached.get("cross_audit") else None,
        }

    # 2. Candidate machine-only clips with real audio on disk
    for mpath in CANDIDATE_MANIFESTS:
        for r in _read_jsonl(mpath):
            cid = str(r.get("id", "")).strip()
            if not cid or cid in clips_map:
                continue
            audio_rel = r.get("audio")
            audio_path = _resolve_audio_path(audio_rel)
            if audio_path is None:
                continue
            if _canonical_audio_key(audio_rel) in gold_audio_names:
                continue
            dur = r.get("duration_measured_s") or r.get("duration_s") or r.get("duration_declared_s") or 0
            yt_id = r.get("youtube_id") or ""
            src_url = str(r.get("source_url") or (f"https://www.youtube.com/watch?v={yt_id}" if len(str(yt_id)) == 11 else ""))
            cached = dual_asr.load_cached_dual_asr(cid)
            clips_map[cid] = {
                "id": cid,
                "lang": str(r.get("lang", "tr")).lower(),
                "title": str(r.get("title") or cid),
                "domain": str(r.get("domain") or "Academic"),
                "duration_s": float(dur) if dur else 0.0,
                "audio": str(audio_rel),
                "audio_exists": True,
                "source_url": src_url,
                "is_gold": False,
                "gold_how": "dual_model_human_verified",
                "reference": "",
                "machine_draft": _load_machine_transcript(cid, r.get("transcript")),
                "has_dual_asr": cached is not None,
                "dual_agreement_pct": cached["cross_audit"]["agreement_pct"] if cached and cached.get("cross_audit") else None,
            }

    clips = list(clips_map.values())
    clips.sort(key=lambda x: (0 if not x["is_gold"] else 1, x["duration_s"] if x["duration_s"] > 0 else 999999, x["id"]))
    return clips


def save_gold_clip(payload: Dict[str, Any]) -> Dict[str, Any]:
    cid = str(payload.get("id", "")).strip()
    ref_text = re.sub(r"\s+", " ", str(payload.get("reference", "")).strip())
    gold_how = str(payload.get("gold_how", "dual_model_human_verified")).strip() or "dual_model_human_verified"
    lang = str(payload.get("lang", "tr")).strip().lower()
    audio_rel = str(payload.get("audio", "")).strip()
    duration_s = float(payload.get("duration_s") or 0.0)
    source_url = str(payload.get("source_url") or "").strip()

    if not cid or not ref_text:
        raise ValueError("Clip ID ve transkript metni boş olamaz.")

    with _WRITE_LOCK:
        ref_rel = f"data/gold/{cid}.txt"
        (GOLD_TEXT_DIR / f"{cid}.txt").write_text(ref_text + "\n", encoding="utf-8")

        rows = _read_jsonl(GOLD_MANIFEST)
        updated = False
        new_entry = {
            "id": cid,
            "lang": lang,
            "audio": audio_rel,
            "duration_s": round(duration_s, 2),
            "source_url": source_url,
            "confirmed": True,
            "reference_source": "gold",
            "reference": ref_text,
            "reference_file": ref_rel,
            "gold_how": gold_how,
        }
        for i, r in enumerate(rows):
            if str(r.get("id", "")).strip() == cid:
                merged = dict(r)
                merged.update(new_entry)
                rows[i] = merged
                updated = True
                break
        if not updated:
            rows.append(new_entry)

        tmp_path = GOLD_MANIFEST.with_suffix(".jsonl.tmp")
        tmp_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, GOLD_MANIFEST)

    return {"ok": True, "id": cid, "gold_total": len(rows), "word_count": len(ref_text.split()), "reference_file": ref_rel}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>EduTerm AI — Çift-Model Denetimli Altın ASR Stüdyosu</title>
<style>
  :root {
    --bg: #0b1120; --panel: #131c31; --card: #19243d; --border: #2b3a55;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e;
    --amber: #f59e0b; --danger: #ef4444; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { padding: 10px 18px; background: #080d1a; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; color: #f8fafc; }
  .pill { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e293b; border: 1px solid var(--border); }
  .pill.gold { background: rgba(34, 197, 94, 0.15); border-color: rgba(34, 197, 94, 0.5); color: #86efac; }
  .pill.dual { background: rgba(167, 139, 250, 0.15); border-color: rgba(167, 139, 250, 0.5); color: #ddd6fe; }
  .layout { flex: 1; display: grid; grid-template-columns: 310px 1fr; min-height: 0; }
  .sidebar { background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }
  .controls { padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }
  input[type="text"], select { width: 100%; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border); background: #0b1120; color: var(--text); font-size: 12px; }
  .filter-row { display: flex; gap: 5px; flex-wrap: wrap; }
  .fbtn { flex: 1; padding: 5px 7px; font-size: 11px; border-radius: 6px; border: 1px solid var(--border); background: #0b1120; color: var(--muted); cursor: pointer; }
  .fbtn.active { background: var(--accent); color: #080d1a; border-color: var(--accent); font-weight: 700; }
  .clip-list { flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 7px; }
  .clip-card { padding: 9px 11px; border-radius: 10px; background: var(--card); border: 1px solid var(--border); cursor: pointer; transition: 0.12s; }
  .clip-card:hover { border-color: var(--accent); }
  .clip-card.active { border-color: var(--accent); background: rgba(56, 189, 248, 0.12); }
  .clip-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; gap: 4px; }
  .clip-id { font-weight: 700; font-size: 12px; color: var(--accent); }
  .badge { font-size: 10px; padding: 2px 6px; border-radius: 999px; font-weight: 600; }
  .badge.gold { background: rgba(34, 197, 94, 0.2); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.4); }
  .badge.cand { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.4); }
  .badge.dual { background: rgba(167, 139, 250, 0.18); color: #ddd6fe; border: 1px solid rgba(167, 139, 250, 0.4); }
  .clip-title { font-size: 12px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .clip-meta { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .main { display: flex; flex-direction: column; padding: 14px 18px; gap: 12px; min-height: 0; overflow-y: auto; }
  .box { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; }
  audio { width: 100%; height: 38px; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  button.btn { padding: 6px 11px; border-radius: 8px; border: 1px solid var(--border); background: #0b1120; color: var(--text); font-size: 12px; font-weight: 600; cursor: pointer; }
  button.btn:hover { border-color: var(--accent); color: var(--accent); }
  button.btn:disabled { opacity: 0.45; cursor: not-allowed; }
  button.btn.primary { background: var(--green); border-color: var(--green); color: #052e16; font-size: 12px; padding: 8px 14px; }
  button.btn.primary:hover { filter: brightness(1.08); color: #052e16; }
  button.btn.purple { background: rgba(167, 139, 250, 0.2); border-color: var(--purple); color: #ede9fe; }
  button.btn.purple:hover { background: var(--purple); color: #0b1120; }
  button.btn.danger { background: rgba(239, 68, 68, 0.15); border-color: rgba(239, 68, 68, 0.6); color: #fecaca; }
  button.btn.danger:hover { background: var(--danger); color: #fff; }
  button.btn.speed.active { background: var(--accent); color: #080d1a; border-color: var(--accent); }

  .dual-grid { display: grid; grid-template-columns: 1fr 1fr auto; gap: 8px; align-items: end; }
  .field-lbl { font-size: 11px; color: var(--muted); margin-bottom: 4px; display: block; }
  .progress-wrap { display: none; background: #0b1120; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .progress-bar-bg { height: 7px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-top: 6px; }
  .progress-bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--purple)); transition: width 0.25s; }

  .metrics-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .metric-chip { padding: 5px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; background: #0b1120; border: 1px solid var(--border); }
  .metric-chip.good { border-color: rgba(34, 197, 94, 0.5); color: #86efac; }
  .metric-chip.warn { border-color: rgba(245, 158, 11, 0.6); color: #fcd34d; }
  .metric-chip.bad { border-color: rgba(239, 68, 68, 0.6); color: #fca5a5; }

  .workspace-split { display: grid; grid-template-columns: 1.05fr 1fr; gap: 12px; min-height: 340px; }
  @media (max-width: 1180px) { .workspace-split { grid-template-columns: 1fr; } }

  .diff-list { max-height: 410px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; padding-right: 4px; }
  .diff-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px; display: flex; flex-direction: column; gap: 7px; }
  .diff-card.resolved-a { border-color: rgba(56, 189, 248, 0.65); background: rgba(56, 189, 248, 0.07); }
  .diff-card.resolved-b { border-color: rgba(167, 139, 250, 0.65); background: rgba(167, 139, 250, 0.08); }
  .diff-card.resolved-custom { border-color: rgba(34, 197, 94, 0.7); background: rgba(34, 197, 94, 0.08); }
  .diff-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); }
  .diff-ctx { font-size: 12px; line-height: 1.5; color: #cbd5e1; background: #0b1120; padding: 7px 9px; border-radius: 7px; border: 1px solid #1f2d45; }
  .tok-a { background: rgba(56, 189, 248, 0.22); color: #bae6fd; padding: 1px 5px; border-radius: 4px; font-weight: 700; }
  .tok-b { background: rgba(167, 139, 250, 0.25); color: #e9d5ff; padding: 1px 5px; border-radius: 4px; font-weight: 700; }
  .tok-empty { opacity: 0.6; font-style: italic; }
  .diff-actions { display: flex; flex-wrap: wrap; gap: 6px; }
  .diff-actions button { padding: 4px 9px; font-size: 11px; border-radius: 6px; border: 1px solid var(--border); background: #0b1120; color: var(--text); cursor: pointer; font-weight: 600; }
  .diff-actions button.sel-a { background: var(--accent); color: #080d1a; border-color: var(--accent); }
  .diff-actions button.sel-b { background: var(--purple); color: #080d1a; border-color: var(--purple); }
  .diff-actions button.sel-c { background: var(--green); color: #052e16; border-color: var(--green); }
  .custom-fix-box { display: none; flex-direction: column; gap: 6px; background: #0b1120; padding: 8px; border-radius: 8px; border: 1px solid var(--amber); }
  .custom-fix-box.open { display: flex; }

  textarea { width: 100%; min-height: 290px; padding: 12px; border-radius: 10px; border: 1px solid var(--border); background: #080d1a; color: #f8fafc; font-size: 14px; line-height: 1.65; resize: vertical; font-family: "Segoe UI", system-ui, sans-serif; }
  textarea:focus { outline: none; border-color: var(--accent); }
  .stats-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 12px; color: var(--muted); }
  .manual-log { display: flex; flex-direction: column; gap: 6px; max-height: 130px; overflow-y: auto; }
  .manual-item { font-size: 11px; background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 7px; padding: 6px 8px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }

  .modal-backdrop { position: fixed; inset: 0; background: rgba(2, 6, 23, 0.72); display: none; align-items: center; justify-content: center; z-index: 50; }
  .modal-backdrop.open { display: flex; }
  .modal { width: min(520px, 92vw); background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px; display: flex; flex-direction: column; gap: 10px; box-shadow: 0 20px 50px rgba(0,0,0,0.6); }
  .toast { position: fixed; bottom: 18px; right: 18px; padding: 11px 16px; border-radius: 10px; background: #166534; color: #f0fdf4; font-weight: 600; font-size: 13px; display: none; z-index: 60; box-shadow: 0 10px 25px rgba(0,0,0,0.45); }
  .shortcuts { font-size: 11px; color: var(--muted); }
  kbd { background: #0b1120; border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px; font-size: 11px; color: #cbd5e1; }
</style>
</head>
<body>
<header>
  <h1>🎙️ EduTerm AI — Çift-Model Denetimli Altın ASR Stüdyosu</h1>
  <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
    <span class="pill gold" id="goldCounter">Altın ASR: ...</span>
    <span class="pill dual" id="dualCounter">2-Model Denetimli: ...</span>
    <span class="pill" id="candCounter">Hazır Aday: ...</span>
  </div>
</header>

<div class="layout">
  <aside class="sidebar">
    <div class="controls">
      <input type="text" id="searchBox" placeholder="Klip ID, başlık veya alan ara..." oninput="renderList()" />
      <div class="filter-row">
        <button class="fbtn active" data-f="all" onclick="setFilter('all', this)">Tümü</button>
        <button class="fbtn" data-f="cand" onclick="setFilter('cand', this)">Aday</button>
        <button class="fbtn" data-f="gold" onclick="setFilter('gold', this)">Altın</button>
        <button class="fbtn" data-f="tr" onclick="setFilter('tr', this)">TR</button>
        <button class="fbtn" data-f="en" onclick="setFilter('en', this)">EN</button>
      </div>
    </div>
    <div class="clip-list" id="clipList"></div>
  </aside>

  <main class="main">
    <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap;">
      <div>
        <div style="font-size:17px; font-weight:700;" id="curTitle">Soldan bir klip seçin</div>
        <div style="font-size:12px; color:var(--muted); margin-top:3px;" id="curMeta">Ses dosyası yüklendiğinde iki bağımsız modelle transkript üretip çapraz denetim yapabilirsiniz.</div>
      </div>
      <div style="display:flex; gap:8px; align-items:center;">
        <label style="font-size:11px; color:var(--muted);">Etiketleme Türü:</label>
        <select id="goldHow" style="width:auto;">
          <option value="dual_model_human_verified">Çift-Model Denetimli + İnsan Doğrulamalı (dual_model_human_verified)</option>
          <option value="human_post_edited_asr">Makine Taslağı Dinlenerek Düzeltildi (post-edit)</option>
          <option value="independent_transcription">Sıfırdan Bağımsız İnsan Dinlemesi (independent)</option>
          <option value="caption_corrected">Altyazı Düzeltmesi (caption_corrected)</option>
        </select>
      </div>
    </div>

    <!-- Audio Player -->
    <div class="box">
      <audio id="audioPlayer" controls preload="metadata"></audio>
      <div class="toolbar">
        <button class="btn" onclick="seekRel(-5)">⏪ -5 sn</button>
        <button class="btn" onclick="seekRel(-3)">◀ -3 sn</button>
        <button class="btn" onclick="togglePlay()">⏯ Oynat / Duraklat</button>
        <button class="btn" onclick="seekRel(3)">+3 sn ▶</button>
        <button class="btn" onclick="seekRel(5)">+5 sn ⏩</button>
        <span style="width:1px; height:18px; background:var(--border); margin:0 3px;"></span>
        <button class="btn speed" onclick="setSpeed(0.75, this)">0.75x</button>
        <button class="btn speed active" onclick="setSpeed(1.0, this)">1.0x</button>
        <button class="btn speed" onclick="setSpeed(1.25, this)">1.25x</button>
        <button class="btn speed" onclick="setSpeed(1.5, this)">1.5x</button>
        <button class="btn speed" onclick="setSpeed(1.75, this)">1.75x</button>
        <span style="margin-left:auto; font-size:12px; color:var(--accent); font-weight:700;" id="timeDisplay">00:00</span>
      </div>
      <div class="shortcuts">
        Kısayollar: <kbd>Ctrl</kbd>+<kbd>Space</kbd> Oynat/Duraklat · <kbd>Alt</kbd>+<kbd>←</kbd> -3 sn · <kbd>Alt</kbd>+<kbd>→</kbd> +3 sn · <kbd>Ctrl</kbd>+<kbd>S</kbd> Altın ASR + Raporu Kaydet
      </div>
    </div>

    <!-- Dual-Model Independent ASR & Cross-Audit Controls -->
    <div class="box">
      <div class="dual-grid">
        <div>
          <label class="field-lbl">🤖 Model A (Bağımsız ASR 1)</label>
          <select id="modelASelect"></select>
        </div>
        <div>
          <label class="field-lbl">🤖 Model B (Bağımsız Denetleyici ASR 2)</label>
          <select id="modelBSelect"></select>
        </div>
        <button class="btn purple" id="runDualBtn" onclick="startDualASR()" style="height:33px;">⚡ 2 Model Bağımsız Çalıştır & Denetle</button>
      </div>
      <div class="progress-wrap" id="dualProgressWrap">
        <div style="display:flex; justify-content:space-between; font-size:12px;">
          <span id="dualProgressText">Hazırlanıyor...</span>
          <span id="dualProgressPct">0%</span>
        </div>
        <div class="progress-bar-bg"><div class="progress-bar-fill" id="dualProgressFill"></div></div>
      </div>
      <div class="metrics-strip" id="auditMetrics" style="display:none;"></div>
    </div>

    <!-- Split Workspace: Left = Cross-Audit Disagreements, Right = Final Gold Transcript & Error Reporting -->
    <div class="workspace-split">
      <!-- Left: Cross-Audit Diff Panel -->
      <div class="box" style="min-height:0;">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
          <strong style="font-size:13px;">🔍 Model A ↔ Model B Uyuşmazlık Denetimi</strong>
          <div style="display:flex; gap:6px;">
            <button class="btn" onclick="acceptAllRemaining('model_a')" title="Karar verilmemiş tüm farklarda Model A'yı seç">Kalanlarda A</button>
            <button class="btn" onclick="acceptAllRemaining('model_b')" title="Karar verilmemiş tüm farklarda Model B'yi seç">Kalanlarda B</button>
            <button class="btn purple" onclick="applyDecisionsToEditor()">✨ Kararları Editöre Uygula</button>
          </div>
        </div>
        <div style="font-size:11px; color:var(--muted);" id="diffSummaryLine">
          Çift-model denetimi çalıştırıldığında iki modelin farklı yazdığı tüm yerler burada ses zaman damgasıyla listelenir.
        </div>
        <div class="diff-list" id="diffList"></div>
      </div>

      <!-- Right: Final Gold Editor + Manual Error Reporting -->
      <div class="box" style="min-height:0;">
        <div class="toolbar" style="justify-content:space-between;">
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            <button class="btn" onclick="loadDraft()">📋 Tek-Model Taslak</button>
            <button class="btn danger" onclick="openManualErrorModal()">🚩 Seçili Metni Hatalı Raporla & Düzelt</button>
            <button class="btn" onclick="cleanSpaces()">✨ Temizle</button>
          </div>
          <button class="btn primary" onclick="saveAll()">💾 Altın ASR + Raporu Kaydet</button>
        </div>
        <textarea id="refEditor" placeholder="Sesi takip edip sol taraftaki uyuşmazlık kararlarını uygulayın veya doğrudan düzenleyin. İki modelin de hatalı olduğu bir yer görürseniz metni seçip 'Seçili Metni Hatalı Raporla & Düzelt' butonuna tıklayın..." oninput="updateStats()"></textarea>
        <div class="stats-bar">
          <span id="wordStats">0 kelime · 0 karakter</span>
          <span id="diffStats">Raporlanan insan düzeltmesi: 0</span>
        </div>
        <div id="manualReportsWrap" style="display:none;">
          <div style="font-size:11px; font-weight:700; color:#fca5a5; margin-bottom:4px;">🚩 İnsanın Raporladığı Ek Hatalar (İki Modelin de Kaçırdığı Yerler):</div>
          <div class="manual-log" id="manualReportsList"></div>
        </div>
      </div>
    </div>
  </main>
</div>

<!-- Manual Error Report Modal -->
<div class="modal-backdrop" id="errorModal">
  <div class="modal">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <strong style="font-size:15px;">🚩 Hatalı Yeri Raporla & Düzelttir</strong>
      <button class="btn" onclick="closeManualErrorModal()">✕</button>
    </div>
    <div>
      <label class="field-lbl">Hatalı Transkript Parçası</label>
      <input type="text" id="errWrongText" placeholder="Editörden seçtiğiniz hatalı kelime/ifade" />
    </div>
    <div>
      <label class="field-lbl">Doğru Metin (Ses Kaydına Göre)</label>
      <input type="text" id="errCorrectText" placeholder="Duyduğunuz doğru metni yazın..." />
    </div>
    <div style="display:grid; grid-template-columns:1fr 1fr 110px; gap:8px;">
      <div>
        <label class="field-lbl">Hata Türü</label>
        <select id="errType">
          <option value="technical_term">Teknik Terim Hatası</option>
          <option value="wrong_word">Yanlış Kelime</option>
          <option value="missing_word">Eksik Kelime</option>
          <option value="hallucination">Fazla / Halüsinasyon</option>
          <option value="punctuation_suffix">Ek / Noktalama</option>
          <option value="repetition_loop">Tekrar Döngüsü</option>
        </select>
      </div>
      <div>
        <label class="field-lbl">Hatalı Model</label>
        <select id="errBlamed">
          <option value="both_models">İki Model de Hatalı</option>
          <option value="model_a">Sadece Model A</option>
          <option value="model_b">Sadece Model B</option>
        </select>
      </div>
      <div>
        <label class="field-lbl">Ses Sn</label>
        <input type="text" id="errTimeSec" />
      </div>
    </div>
    <div>
      <label class="field-lbl">Kısa Not (İsteğe bağlı)</label>
      <input type="text" id="errNote" placeholder="Örn. konuşmacı hızlı söyledi, özel isim..." />
    </div>
    <div style="display:flex; justify-content:flex-end; gap:8px; margin-top:4px;">
      <button class="btn" onclick="closeManualErrorModal()">İptal</button>
      <button class="btn primary" onclick="submitManualError()">✅ Raporla ve Transkriptte Düzelt</button>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
let CLIPS = [];
let MODELS = [];
let CUR = null;
let FILTER = 'all';
let DUAL_DATA = null;       // Current clip's dual-ASR + cross_audit object
let DECISIONS = [];         // Mutable copy of disagreements with human resolutions
let MANUAL_REPORTS = [];    // Free-text error reports filed by human
let POLL_TIMER = null;
let IS_POLLING_ACTIVE = false;
let TOAST_TIMER = null;
let SELECTION_RANGE = null; // {start, end} in refEditor

function toast(msg, isErr=false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.background = isErr ? '#991b1b' : '#166534';
  el.style.display = 'block';
  if (TOAST_TIMER) clearTimeout(TOAST_TIMER);
  TOAST_TIMER = setTimeout(() => { el.style.display = 'none'; }, 3600);
}

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2,'0')}:${String(r).padStart(2,'0')}`;
}

function escHtml(s) {
  return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

async function initApp() {
  const mRes = await fetch('/api/models');
  MODELS = await mRes.json();
  populateModelSelectors('tr');
  await fetchClips();
  const ap = document.getElementById('audioPlayer');
  ap.addEventListener('timeupdate', () => {
    document.getElementById('timeDisplay').textContent = fmtTime(ap.currentTime);
  });
}

function populateModelSelectors(lang) {
  const selA = document.getElementById('modelASelect');
  const selB = document.getElementById('modelBSelect');
  selA.innerHTML = '';
  selB.innerHTML = '';
  for (const m of MODELS) {
    const tag = m.cached ? ' ✅ Lokal' : ' ☁️ İndirilecek';
    const optA = new Option(`${m.label}${tag}`, m.id);
    const optB = new Option(`${m.label}${tag}`, m.id);
    selA.add(optA);
    selB.add(optB);
  }
  selA.value = 'openai/whisper-large-v3-turbo';
  selB.value = 'openai/whisper-medium';
}

async function refreshClipListOnly() {
  const res = await fetch('/api/clips');
  CLIPS = await res.json();
  const goldN = CLIPS.filter(c => c.is_gold).length;
  const dualN = CLIPS.filter(c => c.has_dual_asr).length;
  const candN = CLIPS.filter(c => !c.is_gold).length;
  document.getElementById('goldCounter').textContent = `Altın ASR: ${goldN}`;
  document.getElementById('dualCounter').textContent = `2-Model Denetimli: ${dualN}`;
  document.getElementById('candCounter').textContent = `Hazır Aday: ${candN}`;
  if (CUR) {
    const updated = CLIPS.find(c => c.id === CUR.id);
    if (updated) CUR = updated;
  }
  renderList();
}

async function fetchClips(keepId=null) {
  await refreshClipListOnly();
  if (keepId) {
    const found = CLIPS.find(c => c.id === keepId);
    if (found) selectClip(found.id, false);
  } else if (!CUR && CLIPS.length > 0) {
    selectClip(CLIPS[0].id, true);
  }
}

function setFilter(f, btn) {
  FILTER = f;
  document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderList();
}

function renderList() {
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  const list = document.getElementById('clipList');
  list.innerHTML = '';
  for (const c of CLIPS) {
    if (FILTER === 'gold' && !c.is_gold) continue;
    if (FILTER === 'cand' && c.is_gold) continue;
    if (FILTER === 'tr' && c.lang !== 'tr') continue;
    if (FILTER === 'en' && c.lang !== 'en') continue;
    if (q && !(c.id.toLowerCase().includes(q) || c.title.toLowerCase().includes(q) || c.domain.toLowerCase().includes(q))) continue;

    const div = document.createElement('div');
    div.className = 'clip-card' + (CUR && CUR.id === c.id ? ' active' : '');
    const mins = c.duration_s ? (c.duration_s / 60).toFixed(1) + ' dk' : '? dk';
    const dualBadge = c.has_dual_asr ? `<span class="badge dual">🔍 ${c.dual_agreement_pct ?? ''}%</span>` : '';
    div.innerHTML = `
      <div class="clip-top">
        <span class="clip-id">${escHtml(c.id)} · ${c.lang.toUpperCase()}</span>
        <div style="display:flex; gap:4px;">${dualBadge}<span class="badge ${c.is_gold ? 'gold' : 'cand'}">${c.is_gold ? '✅ GOLD' : '🟡 ADAY'}</span></div>
      </div>
      <div class="clip-title" title="${escHtml(c.title)}">${escHtml(c.title)}</div>
      <div class="clip-meta">${escHtml(c.domain)} · ${mins} ${c.machine_draft ? '· Taslak var' : ''}</div>
    `;
    div.onclick = () => selectClip(c.id, true);
    list.appendChild(div);
  }
}

async function selectClip(id, reloadAudio=true) {
  if (POLL_TIMER) { clearInterval(POLL_TIMER); POLL_TIMER = null; }
  CUR = CLIPS.find(c => c.id === id);
  if (!CUR) return;
  document.getElementById('curTitle').textContent = `[${CUR.id}] ${CUR.title}`;
  const mins = CUR.duration_s ? (CUR.duration_s / 60).toFixed(1) + ' dk' : '?';
  document.getElementById('curMeta').textContent = `Dil: ${CUR.lang.toUpperCase()} · Süre: ${mins} · Alan: ${CUR.domain} · Dosya: ${CUR.audio}`;
  document.getElementById('goldHow').value = CUR.gold_how || 'dual_model_human_verified';
  populateModelSelectors(CUR.lang);

  const editor = document.getElementById('refEditor');
  editor.value = CUR.is_gold ? CUR.reference : (CUR.machine_draft || '');

  if (reloadAudio) {
    const ap = document.getElementById('audioPlayer');
    ap.src = '/audio/' + encodeURIComponent(CUR.id);
    ap.load();
  }

  DUAL_DATA = null;
  DECISIONS = [];
  MANUAL_REPORTS = [];
  renderList();
  await checkDualStatus();
  updateStats();
}

async function startDualASR() {
  if (!CUR) return;
  const mA = document.getElementById('modelASelect').value;
  const mB = document.getElementById('modelBSelect').value;
  if (mA === mB) {
    toast('Bağımsız denetim için Model A ve Model B farklı seçilmelidir!', true);
    return;
  }
  document.getElementById('runDualBtn').disabled = true;
  document.getElementById('dualProgressWrap').style.display = 'block';
  document.getElementById('dualProgressText').textContent = 'İki bağımsız model başlatılıyor...';
  document.getElementById('dualProgressFill').style.width = '5%';
  document.getElementById('dualProgressPct').textContent = '5%';

  const res = await fetch('/api/dual_asr/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ clip_id: CUR.id, model_a: mA, model_b: mB }),
  });
  const data = await res.json();
  if (!data.ok && data.error) {
    toast('Başlatma hatası: ' + data.error, true);
    document.getElementById('runDualBtn').disabled = false;
    return;
  }
  if (POLL_TIMER) clearInterval(POLL_TIMER);
  IS_POLLING_ACTIVE = true;
  POLL_TIMER = setInterval(checkDualStatus, 1200);
}

async function checkDualStatus() {
  if (!CUR) return;
  const res = await fetch('/api/dual_asr/status?clip_id=' + encodeURIComponent(CUR.id));
  const st = await res.json();
  const wrap = document.getElementById('dualProgressWrap');
  const btn = document.getElementById('runDualBtn');

  if (st.state === 'running') {
    IS_POLLING_ACTIVE = true;
    wrap.style.display = 'block';
    btn.disabled = true;
    document.getElementById('dualProgressText').textContent = st.message || 'Çalışıyor...';
    document.getElementById('dualProgressPct').textContent = `${st.progress || 0}%`;
    document.getElementById('dualProgressFill').style.width = `${st.progress || 0}%`;
    if (!POLL_TIMER) POLL_TIMER = setInterval(checkDualStatus, 1200);
    return;
  }

  const justFinished = IS_POLLING_ACTIVE && st.state === 'done';
  IS_POLLING_ACTIVE = false;
  if (POLL_TIMER) { clearInterval(POLL_TIMER); POLL_TIMER = null; }
  btn.disabled = false;
  wrap.style.display = 'none';

  if (st.state === 'error') {
    toast('Çift-model ASR hatası: ' + (st.error || st.message), true);
    return;
  }

  if ((st.state === 'done' || st.state === 'cached') && st.result) {
    loadDualResult(st.result, justFinished);
  } else {
    document.getElementById('auditMetrics').style.display = 'none';
    document.getElementById('diffList').innerHTML = '<div style="font-size:12px; color:var(--muted); padding:8px;">Bu klip için henüz 2-model çapraz denetim çalıştırılmadı. Yukarıdan <b>⚡ 2 Model Bağımsız Çalıştır &amp; Denetle</b> butonuna tıklayın.</div>';
    document.getElementById('diffSummaryLine').textContent = 'Henüz denetim verisi yok.';
    renderManualReports();
  }
}

function loadDualResult(data, justFinished=false) {
  DUAL_DATA = data;
  const ca = data.cross_audit || {};
  DECISIONS = (ca.disagreements || []).map(d => Object.assign({}, d));

  // Restore saved human decisions & manual reports if available
  const saved = data.human_audit;
  if (saved) {
    const byId = {};
    for (const sd of (saved.decisions || [])) byId[sd.id] = sd;
    DECISIONS = DECISIONS.map(d => byId[d.id] ? Object.assign({}, d, byId[d.id]) : d);
    MANUAL_REPORTS = (saved.manual_reports || []).slice();
  } else {
    MANUAL_REPORTS = [];
  }

  // If candidate clip has empty editor or just finished dual run, populate from Model A
  const ed = document.getElementById('refEditor');
  if (!CUR.is_gold && (!ed.value.trim() || justFinished)) {
    ed.value = reconstructFromDecisions();
    document.getElementById('goldHow').value = 'dual_model_human_verified';
  }

  renderAuditMetrics();
  renderDiffList();
  renderManualReports();
  updateStats();
  if (justFinished) {
    toast(`✅ İki model tamamlandı! Uyum: %${ca.agreement_pct}, ${DECISIONS.length} uyuşmazlık tespit edildi.`);
    refreshClipListOnly();
  }
}

function renderAuditMetrics() {
  const el = document.getElementById('auditMetrics');
  if (!DUAL_DATA) { el.style.display = 'none'; return; }
  const ca = DUAL_DATA.cross_audit;
  const mA = DUAL_DATA.model_a;
  const mB = DUAL_DATA.model_b;
  const agCls = ca.agreement_pct >= 90 ? 'good' : (ca.agreement_pct >= 75 ? 'warn' : 'bad');
  let warnHtml = '';
  if ((ca.repetition_warnings_a || []).length > 0) {
    warnHtml += `<span class="metric-chip bad">⚠️ Model A Tekrar Döngüsü (${ca.repetition_warnings_a.length})</span>`;
  }
  if ((ca.repetition_warnings_b || []).length > 0) {
    warnHtml += `<span class="metric-chip bad">⚠️ Model B Tekrar Döngüsü (${ca.repetition_warnings_b.length})</span>`;
  }
  el.innerHTML = `
    <span class="metric-chip ${agCls}">🤝 Model Uyum: %${ca.agreement_pct}</span>
    <span class="metric-chip">📏 A↔B Fark (WER): %${ca.cross_wer_pct}</span>
    <span class="metric-chip warn">⚡ Uyuşmazlık: ${ca.disagreement_count} nokta</span>
    <span class="metric-chip">🤖 A: ${escHtml(mA.model_id.split('/').pop())} (${mA.word_count} kel, ${mA.elapsed_s}s)</span>
    <span class="metric-chip">🤖 B: ${escHtml(mB.model_id.split('/').pop())} (${mB.word_count} kel, ${mB.elapsed_s}s)</span>
    ${warnHtml}
  `;
  el.style.display = 'flex';
}

function renderDiffList() {
  const list = document.getElementById('diffList');
  if (!DUAL_DATA) { list.innerHTML = ''; return; }
  const aW = DECISIONS.filter(d => d.resolution === 'model_a').length;
  const bW = DECISIONS.filter(d => d.resolution === 'model_b').length;
  const cW = DECISIONS.filter(d => d.resolution === 'custom').length;
  const rem = DECISIONS.length - aW - bW - cW;
  document.getElementById('diffSummaryLine').textContent =
    `Toplam ${DECISIONS.length} fark · A doğru: ${aW} · B doğru: ${bW} · İnsan düzeltti: ${cW} · İncelenmedi: ${rem}`;

  if (DECISIONS.length === 0) {
    list.innerHTML = '<div style="font-size:12px; color:#86efac; padding:10px;">🎉 İki model %100 aynı transkripti üretti! Yine de sesi dinleyip hatalı yer bulursanız sağdan seçip raporlayabilirsiniz.</div>';
    return;
  }

  list.innerHTML = '';
  DECISIONS.forEach((d, idx) => {
    const card = document.createElement('div');
    let cls = 'diff-card';
    if (d.resolution === 'model_a') cls += ' resolved-a';
    else if (d.resolution === 'model_b') cls += ' resolved-b';
    else if (d.resolution === 'custom') cls += ' resolved-custom';
    card.className = cls;

    const aTxt = d.model_a_text ? `<span class="tok-a">A: ${escHtml(d.model_a_text)}</span>` : `<span class="tok-a tok-empty">A: (yok)</span>`;
    const bTxt = d.model_b_text ? `<span class="tok-b">B: ${escHtml(d.model_b_text)}</span>` : `<span class="tok-b tok-empty">B: (yok)</span>`;
    const customInfo = d.resolution === 'custom' ? `<div style="font-size:11px; color:#86efac;">✅ İnsan Düzeltmesi: <b>${escHtml(d.human_text || '(silindi)')}</b> ${d.note ? '— ' + escHtml(d.note) : ''}</div>` : '';

    card.innerHTML = `
      <div class="diff-head">
        <span><b>${d.id}</b> · ${d.type.toUpperCase()} · ~${fmtTime(d.approx_time_s)}</span>
        <button class="btn" style="padding:2px 8px; font-size:11px;" onclick="jumpAndPlay(${d.approx_time_s})">🔊 ${fmtTime(d.approx_time_s)} Dinle</button>
      </div>
      <div class="diff-ctx">
        ... ${escHtml(d.context_before)} ${aTxt} / ${bTxt} ${escHtml(d.context_after)} ...
      </div>
      ${customInfo}
      <div class="diff-actions">
        <button class="${d.resolution === 'model_a' ? 'sel-a' : ''}" onclick="resolveDiff(${idx}, 'model_a')">✅ A Doğru</button>
        <button class="${d.resolution === 'model_b' ? 'sel-b' : ''}" onclick="resolveDiff(${idx}, 'model_b')">✅ B Doğru</button>
        <button class="${d.resolution === 'custom' ? 'sel-c' : ''}" onclick="toggleCustomBox(${idx})">🚩 İkisi de Hatalı / Düzelt</button>
      </div>
      <div class="custom-fix-box" id="cbox_${idx}">
        <input type="text" id="ctxt_${idx}" value="${escHtml(d.human_text || d.model_a_text || d.model_b_text)}" placeholder="Ses kaydına göre doğru ifadeyi yazın (silmek için boş bırakın)..." />
        <div style="display:grid; grid-template-columns:1fr 1fr auto; gap:6px;">
          <select id="ctype_${idx}">
            <option value="technical_term">Teknik Terim</option>
            <option value="wrong_word">Yanlış Kelime</option>
            <option value="missing_word">Eksik Kelime</option>
            <option value="hallucination">Halüsinasyon</option>
            <option value="punctuation_suffix">Ek / Noktalama</option>
          </select>
          <input type="text" id="cnote_${idx}" value="${escHtml(d.note || '')}" placeholder="Kısa not (opsiyonel)" />
          <button class="btn primary" style="padding:4px 10px;" onclick="saveCustomDiff(${idx})">Uygula</button>
        </div>
      </div>
    `;
    list.appendChild(card);
  });
}

function jumpAndPlay(sec) {
  const ap = document.getElementById('audioPlayer');
  ap.currentTime = Math.max(0, (sec || 0) - 1.5);
  ap.play();
}

function resolveDiff(idx, choice) {
  DECISIONS[idx].resolution = choice;
  DECISIONS[idx].error_type = 'disagreement';
  renderDiffList();
  applyDecisionsToEditor(false);
}

function toggleCustomBox(idx) {
  const box = document.getElementById(`cbox_${idx}`);
  if (box) box.classList.toggle('open');
}

function saveCustomDiff(idx) {
  const txt = document.getElementById(`ctxt_${idx}`).value.trim();
  const etype = document.getElementById(`ctype_${idx}`).value;
  const note = document.getElementById(`cnote_${idx}`).value.trim();
  DECISIONS[idx].resolution = 'custom';
  DECISIONS[idx].human_text = txt;
  DECISIONS[idx].error_type = etype;
  DECISIONS[idx].note = note;
  renderDiffList();
  applyDecisionsToEditor(false);
  toast(`${DECISIONS[idx].id} insan düzeltmesiyle güncellendi.`);
}

function acceptAllRemaining(choice) {
  if (!DECISIONS.length) return;
  for (const d of DECISIONS) {
    if (!d.resolution) d.resolution = choice;
  }
  renderDiffList();
  applyDecisionsToEditor(true);
}

function reconstructFromDecisions() {
  if (!DUAL_DATA || !DUAL_DATA.cross_audit) return document.getElementById('refEditor').value;
  const wordsA = DUAL_DATA.cross_audit.words_a || [];
  const out = [];
  let cursor = 0;
  for (const d of DECISIONS) {
    if (d.a_start > cursor) {
      out.push(...wordsA.slice(cursor, d.a_start));
    }
    let chosen = d.model_a_text;
    if (d.resolution === 'model_b') chosen = d.model_b_text;
    else if (d.resolution === 'custom') chosen = d.human_text;
    if (chosen && chosen.trim()) {
      out.push(chosen.trim());
    }
    cursor = d.a_end;
  }
  if (cursor < wordsA.length) {
    out.push(...wordsA.slice(cursor));
  }
  let text = out.join(' ').replace(/\s+/g, ' ').trim();
  // Also re-apply any manual free-text replacements
  for (const m of MANUAL_REPORTS) {
    if (m.wrong_text && text.includes(m.wrong_text)) {
      text = text.replace(m.wrong_text, m.corrected_text || '');
    }
  }
  return text.replace(/\s+/g, ' ').trim();
}

function applyDecisionsToEditor(showToast=true) {
  if (!DUAL_DATA) { toast('Önce 2-model çapraz denetimi çalıştırın.', true); return; }
  document.getElementById('refEditor').value = reconstructFromDecisions();
  document.getElementById('goldHow').value = 'dual_model_human_verified';
  updateStats();
  if (showToast) toast('✨ Çapraz denetim kararları nihai transkripte uygulandı.');
}

function openManualErrorModal() {
  const ed = document.getElementById('refEditor');
  const start = ed.selectionStart || 0;
  const end = ed.selectionEnd || 0;
  const selected = ed.value.slice(start, end).trim();
  SELECTION_RANGE = end > start ? { start, end } : null;
  document.getElementById('errWrongText').value = selected;
  document.getElementById('errCorrectText').value = selected;
  document.getElementById('errTimeSec').value = (document.getElementById('audioPlayer').currentTime || 0).toFixed(1);
  document.getElementById('errNote').value = '';
  document.getElementById('errorModal').classList.add('open');
  document.getElementById('errCorrectText').focus();
}

function closeManualErrorModal() {
  document.getElementById('errorModal').classList.remove('open');
}

function submitManualError() {
  const wrong = document.getElementById('errWrongText').value.trim();
  const correct = document.getElementById('errCorrectText').value.trim();
  const etype = document.getElementById('errType').value;
  const blamed = document.getElementById('errBlamed').value;
  const tsec = parseFloat(document.getElementById('errTimeSec').value) || 0;
  const note = document.getElementById('errNote').value.trim();

  if (!wrong) { toast('Hatalı metin boş olamaz.', true); return; }

  const ed = document.getElementById('refEditor');
  if (SELECTION_RANGE && ed.value.slice(SELECTION_RANGE.start, SELECTION_RANGE.end).trim() === wrong) {
    ed.value = ed.value.slice(0, SELECTION_RANGE.start) + correct + ed.value.slice(SELECTION_RANGE.end);
  } else if (ed.value.includes(wrong)) {
    ed.value = ed.value.replace(wrong, correct);
  }

  MANUAL_REPORTS.push({
    id: `M${String(MANUAL_REPORTS.length + 1).padStart(3, '0')}`,
    audio_time_s: tsec,
    wrong_text: wrong,
    corrected_text: correct,
    error_type: etype,
    blamed_model: blamed,
    note: note,
  });

  closeManualErrorModal();
  renderManualReports();
  updateStats();
  toast('🚩 Hata raporlandı ve transkriptte düzeltildi!');
}

function renderManualReports() {
  const wrap = document.getElementById('manualReportsWrap');
  const list = document.getElementById('manualReportsList');
  if (!MANUAL_REPORTS.length) {
    wrap.style.display = 'none';
    list.innerHTML = '';
    return;
  }
  wrap.style.display = 'block';
  list.innerHTML = MANUAL_REPORTS.map((m, i) => `
    <div class="manual-item">
      <span><b>${m.id}</b> [${fmtTime(m.audio_time_s)}] <del>${escHtml(m.wrong_text)}</del> → <b style="color:#86efac;">${escHtml(m.corrected_text || '(silindi)')}</b> (${escHtml(m.error_type)})</span>
      <button class="btn" style="padding:2px 6px; font-size:10px;" onclick="jumpAndPlay(${m.audio_time_s})">🔊</button>
    </div>
  `).join('');
}

function loadDraft() {
  if (!CUR) return;
  if (!CUR.machine_draft) { toast('Bu klip için tek-model taslak bulunamadı.', true); return; }
  document.getElementById('refEditor').value = CUR.machine_draft;
  document.getElementById('goldHow').value = 'human_post_edited_asr';
  updateStats();
  toast('Tek-model makine taslağı yüklendi.');
}

function cleanSpaces() {
  const ed = document.getElementById('refEditor');
  ed.value = ed.value.replace(/\s+/g, ' ').trim();
  updateStats();
}

function updateStats() {
  const txt = document.getElementById('refEditor').value.trim();
  const words = txt ? txt.split(/\s+/).length : 0;
  document.getElementById('wordStats').textContent = `${words} kelime · ${txt.length} karakter`;
  const customN = DECISIONS.filter(d => d.resolution === 'custom').length + MANUAL_REPORTS.length;
  const resolvedN = DECISIONS.filter(d => d.resolution).length;
  document.getElementById('diffStats').textContent =
    `İncelenen fark: ${resolvedN}/${DECISIONS.length} · Raporlanan insan düzeltmesi: ${customN}`;
}

function togglePlay() {
  const ap = document.getElementById('audioPlayer');
  if (ap.paused) ap.play(); else ap.pause();
}

function seekRel(sec) {
  const ap = document.getElementById('audioPlayer');
  ap.currentTime = Math.max(0, (ap.currentTime || 0) + sec);
}

function setSpeed(rate, btn) {
  document.getElementById('audioPlayer').playbackRate = rate;
  document.querySelectorAll('.btn.speed').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}

async function saveAll() {
  if (!CUR) return;
  const txt = document.getElementById('refEditor').value.trim();
  if (!txt) { toast('Boş transkript kaydedilemez!', true); return; }

  // 1. Save Gold Transcript to manifest.jsonl + data/gold/<id>.txt
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      id: CUR.id,
      lang: CUR.lang,
      audio: CUR.audio,
      duration_s: CUR.duration_s,
      source_url: CUR.source_url,
      gold_how: document.getElementById('goldHow').value,
      reference: txt,
    }),
  });
  const data = await res.json();
  if (!data.ok) {
    toast('Kaydetme hatası: ' + (data.error || 'Bilinmeyen hata'), true);
    return;
  }

  // 2. Save Cross-Audit & Human Error Report if dual-ASR or manual reports exist
  if (DUAL_DATA || MANUAL_REPORTS.length > 0) {
    await fetch('/api/audit/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        clip_id: CUR.id,
        model_a_id: DUAL_DATA ? DUAL_DATA.model_a.model_id : '',
        model_b_id: DUAL_DATA ? DUAL_DATA.model_b.model_id : '',
        agreement_pct: DUAL_DATA ? DUAL_DATA.cross_audit.agreement_pct : null,
        decisions: DECISIONS,
        manual_reports: MANUAL_REPORTS,
        final_transcript: txt,
      }),
    });
  }

  toast(`✅ ${data.id} Altın ASR + Denetim Raporu kaydedildi! (Toplam Altın: ${data.gold_total}, ${data.word_count} kelime)`);
  await fetchClips(CUR.id);
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey && e.code === 'Space') { e.preventDefault(); togglePlay(); }
  else if (e.altKey && e.key === 'ArrowLeft') { e.preventDefault(); seekRel(-3); }
  else if (e.altKey && e.key === 'ArrowRight') { e.preventDefault(); seekRel(3); }
  else if (e.ctrlKey && e.key.toLowerCase() === 's') { e.preventDefault(); saveAll(); }
});

initApp();
</script>
</body>
</html>
"""


class ASRGoldHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n).decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/clips":
            self._send_json(load_all_asr_clips())
            return

        if parsed.path == "/api/models":
            self._send_json(dual_asr.list_available_models())
            return

        if parsed.path == "/api/dual_asr/status":
            qs = urllib.parse.parse_qs(parsed.query)
            cid = (qs.get("clip_id") or [""])[0].strip()
            if not cid:
                self._send_json({"state": "error", "error": "clip_id eksik"}, 400)
                return
            self._send_json(dual_asr.get_dual_asr_status(cid))
            return

        if parsed.path.startswith("/audio/"):
            cid = urllib.parse.unquote(parsed.path[len("/audio/"):])
            clips = {c["id"]: c for c in load_all_asr_clips()}
            clip = clips.get(cid)
            if not clip:
                self.send_error(404, "Clip not found")
                return
            ap = _resolve_audio_path(clip.get("audio"))
            if not ap:
                self.send_error(404, "Audio file missing")
                return

            file_size = ap.stat().st_size
            ctype, _ = mimetypes.guess_type(str(ap))
            ctype = ctype or "audio/wav"
            range_hdr = self.headers.get("Range")

            start, end = 0, file_size - 1
            status = 200
            if range_hdr and range_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), file_size - 1)
                    status = 206

            length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()

            with ap.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        break
                    remaining -= len(chunk)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/api/save":
            try:
                payload = self._read_json_body()
                res = save_gold_clip(payload)
                self._send_json(res, 200)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path == "/api/dual_asr/start":
            try:
                payload = self._read_json_body()
                cid = str(payload.get("clip_id") or "").strip()
                m_a = payload.get("model_a")
                m_b = payload.get("model_b")
                clips = {c["id"]: c for c in load_all_asr_clips()}
                clip = clips.get(cid)
                if not clip:
                    raise ValueError(f"Klip bulunamadı: {cid}")
                ap = _resolve_audio_path(clip.get("audio"))
                if not ap:
                    raise ValueError(f"Ses dosyası bulunamadı: {clip.get('audio')}")
                job = dual_asr.start_dual_asr_job(cid, ap, clip["lang"], m_a, m_b)
                self._send_json({"ok": True, "job": job}, 200)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path == "/api/audit/save":
            try:
                payload = self._read_json_body()
                res = dual_asr.save_human_audit_report(payload)
                self._send_json(res, 200)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        self.send_error(404)


def find_free_port(start_port: int = 8766) -> int:
    for p in range(start_port, start_port + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return 0


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def main() -> None:
    port = find_free_port(8766)
    url = f"http://127.0.0.1:{port}"
    clips = load_all_asr_clips()
    gold_n = sum(1 for c in clips if c["is_gold"])
    cand_n = sum(1 for c in clips if not c["is_gold"])
    logger.info("Çift-Model Denetimli ASR Gold Stüdyosu başlatıldı: %s (Altın: %d, Hazır Aday: %d)", url, gold_n, cand_n)
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    server = ThreadingHTTPServer(("127.0.0.1", port), ASRGoldHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Kapatılıyor...")
        server.server_close()


if __name__ == "__main__":
    main()
