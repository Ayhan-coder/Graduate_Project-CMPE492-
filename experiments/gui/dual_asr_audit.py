#!/usr/bin/env python3
"""Dual-Model Independent ASR & Cross-Audit Engine for EduTerm AI Gold Studio.

Runs at least two independent ASR models sequentially on the local GPU (RTX 5060 8 GB
safe — unloads Model A before loading Model B), aligns their outputs at word level to
detect disagreements and repetition loops, maps each disagreement to an audio timestamp,
and persists human error reports & corrections for gold transcript verification.
"""

from __future__ import annotations

import difflib
import gc
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("DualASRAudit")

ROOT_DIR = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT_DIR / "experiments"
DATA_DIR = EXP_DIR / "data"
DUAL_CACHE_DIR = DATA_DIR / "asr_dual_cache"
AUDIT_REPORTS_DIR = DATA_DIR / "asr_audit_reports"
ERROR_LOG_JSONL = AUDIT_REPORTS_DIR / "asr_error_reports.jsonl"

DUAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_ASR_MODELS: List[Dict[str, str]] = [
    {
        "id": "openai/whisper-large-v3-turbo",
        "label": "Whisper Large-v3 Turbo (OpenAI)",
        "langs": "tr,en",
    },
    {
        "id": "openai/whisper-medium",
        "label": "Whisper Medium (OpenAI)",
        "langs": "tr,en",
    },
    {
        "id": "selimc/whisper-large-v3-turbo-turkish",
        "label": "Whisper Large-v3 Turbo TR (SelimC Fine-Tuned)",
        "langs": "tr",
    },
    {
        "id": "openai/whisper-small",
        "label": "Whisper Small (OpenAI)",
        "langs": "tr,en",
    },
]

_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: Dict[str, Dict[str, Any]] = {}
_GPU_RUN_LOCK = threading.Lock()


def find_local_snapshot(model_id: str) -> Tuple[str, bool]:
    """Return (local_snapshot_path_or_model_id, is_cached_locally)."""
    slug = "models--" + model_id.replace("/", "--")
    for base in [
        EXP_DIR / "hf_cache",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]:
        snaps = base / slug / "snapshots"
        if snaps.exists():
            for d in sorted([p for p in snaps.iterdir() if p.is_dir()], reverse=True):
                if (
                    (d / "model.safetensors").exists()
                    or (d / "pytorch_model.bin").exists()
                    or list(d.glob("*.safetensors"))
                ):
                    return str(d), True
    return model_id, False


def list_available_models() -> List[Dict[str, Any]]:
    out = []
    for m in SUPPORTED_ASR_MODELS:
        snap, cached = find_local_snapshot(m["id"])
        out.append({
            "id": m["id"],
            "label": m["label"],
            "langs": m["langs"],
            "cached": cached,
            "local_path": snap if cached else "",
        })
    return out


def default_model_pair(lang: str) -> Tuple[str, str]:
    # Independent architectures: Large-v3-Turbo (4-layer decoder) vs Medium (24-layer decoder)
    return "openai/whisper-large-v3-turbo", "openai/whisper-medium"


def _normalize_word(w: str) -> str:
    t = w.replace("İ", "i").replace("I", "ı").lower()
    t = re.sub(r"[^\wçğıöşü]", "", t)
    return t


def detect_repetition_loops(text: str, min_repeats: int = 5) -> List[Dict[str, Any]]:
    """Detect pathological ASR repetition loops (e.g., same word/phrase repeated 5+ times)."""
    words = text.split()
    warnings: List[Dict[str, Any]] = []
    if len(words) < min_repeats:
        return warnings

    # 1-gram and 2-gram consecutive repetition check
    for n in (1, 2, 3):
        i = 0
        while i + n <= len(words):
            gram = tuple(_normalize_word(w) for w in words[i : i + n])
            if not any(gram):
                i += 1
                continue
            count = 1
            j = i + n
            while j + n <= len(words) and tuple(_normalize_word(w) for w in words[j : j + n]) == gram:
                count += 1
                j += n
            if count >= min_repeats:
                warnings.append({
                    "ngram": " ".join(words[i : i + n]),
                    "repeats": count,
                    "word_index": i,
                })
                i = j
            else:
                i += 1
    return warnings


def _estimate_word_time(
    word_idx: int,
    total_words: int,
    segments: List[Dict[str, Any]],
    duration_s: float,
) -> float:
    """Map a word index to an approximate timestamp in seconds using ASR segments."""
    if segments:
        cursor = 0
        for seg in segments:
            seg_words = str(seg.get("text", "")).split()
            n_w = len(seg_words)
            if word_idx < cursor + max(1, n_w):
                start = float(seg.get("start") or 0.0)
                end = float(seg.get("end") or start)
                frac = (word_idx - cursor) / max(1, n_w)
                return round(start + max(0.0, min(1.0, frac)) * max(0.0, end - start), 2)
            cursor += n_w
        last_end = float(segments[-1].get("end") or segments[-1].get("start") or 0.0)
        if last_end > 0:
            return round(last_end, 2)
    if duration_s > 0 and total_words > 0:
        return round((word_idx / total_words) * duration_s, 2)
    return 0.0


def cross_audit_transcripts(
    text_a: str,
    text_b: str,
    segments_a: Optional[List[Dict[str, Any]]] = None,
    segments_b: Optional[List[Dict[str, Any]]] = None,
    duration_s: float = 0.0,
) -> Dict[str, Any]:
    """Compare two independent ASR transcripts word-by-word and extract disagreements."""
    words_a = re.sub(r"\s+", " ", (text_a or "").strip()).split()
    words_b = re.sub(r"\s+", " ", (text_b or "").strip()).split()
    norm_a = [_normalize_word(w) for w in words_a]
    norm_b = [_normalize_word(w) for w in words_b]

    matcher = difflib.SequenceMatcher(None, norm_a, norm_b, autojunk=False)
    opcodes = matcher.get_opcodes()

    matched_words = 0
    substitutions = 0
    deletions = 0
    insertions = 0
    disagreements: List[Dict[str, Any]] = []
    aligned_spans: List[Dict[str, Any]] = []

    dis_idx = 0
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            matched_words += (i2 - i1)
            aligned_spans.append({
                "kind": "equal",
                "text": " ".join(words_a[i1:i2]),
                "a_start": i1,
                "a_end": i2,
            })
        else:
            dis_idx += 1
            did = f"D{dis_idx:03d}"
            a_chunk = " ".join(words_a[i1:i2])
            b_chunk = " ".join(words_b[j1:j2])
            if tag == "replace":
                substitutions += max(i2 - i1, j2 - j1)
            elif tag == "delete":
                deletions += (i2 - i1)
            elif tag == "insert":
                insertions += (j2 - j1)

            ctx_before = " ".join(words_a[max(0, i1 - 5) : i1])
            ctx_after = " ".join(words_a[i2 : min(len(words_a), i2 + 5)])
            t_a = _estimate_word_time(i1, len(words_a), segments_a or [], duration_s)
            t_b = _estimate_word_time(j1, len(words_b), segments_b or [], duration_s)
            approx_t = t_a if t_a > 0 else t_b

            dis = {
                "id": did,
                "type": tag,
                "a_start": i1,
                "a_end": i2,
                "b_start": j1,
                "b_end": j2,
                "model_a_text": a_chunk,
                "model_b_text": b_chunk,
                "context_before": ctx_before,
                "context_after": ctx_after,
                "approx_time_s": approx_t,
                "resolution": None,
                "human_text": "",
                "error_type": "",
                "note": "",
            }
            disagreements.append(dis)
            aligned_spans.append({
                "kind": "diff",
                "diff_id": did,
                "type": tag,
                "model_a_text": a_chunk,
                "model_b_text": b_chunk,
                "approx_time_s": approx_t,
            })

    denom = max(1, len(words_a) + len(words_b))
    agreement_pct = round((2.0 * matched_words / denom) * 100.0, 2)
    ref_len = max(1, len(words_a))
    cross_wer_pct = round(((substitutions + deletions + insertions) / ref_len) * 100.0, 2)

    rep_a = detect_repetition_loops(text_a or "")
    rep_b = detect_repetition_loops(text_b or "")

    return {
        "agreement_pct": agreement_pct,
        "cross_wer_pct": cross_wer_pct,
        "word_count_a": len(words_a),
        "word_count_b": len(words_b),
        "disagreement_count": len(disagreements),
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "repetition_warnings_a": rep_a,
        "repetition_warnings_b": rep_b,
        "words_a": words_a,
        "disagreements": disagreements,
        "aligned_spans": aligned_spans,
    }


def _transcribe_single_model(
    model_id: str,
    audio_data: Any,
    sr: int,
    lang: str,
    status_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """Run one Whisper model independently on GPU/CPU in 30s chunks with live progress & timestamps."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    load_ref, is_local = find_local_snapshot(model_id)
    short_name = model_id.split("/")[-1]

    if status_cb:
        src_lbl = "lokal önbellek" if is_local else "Hugging Face"
        status_cb(f"{short_name} yükleniyor ({src_lbl})...", 0.02)

    t0 = time.perf_counter()
    try:
        processor = AutoProcessor.from_pretrained(load_ref, local_files_only=is_local)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            load_ref,
            dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=is_local,
        ).to(device)
    except OSError as exc:
        if "1455" in str(exc) or "paging file" in str(exc).lower():
            raise RuntimeError(
                f"{short_name} yüklenirken Windows sanal bellek (paging file) doldu (os error 1455). "
                "Model B olarak daha hafif 'Whisper Small' seçin veya arka plandaki uygulamaları kapatın."
            ) from exc
        raise
    model.eval()

    chunk_sec = 20
    chunk_samples = chunk_sec * sr
    total_samples = len(audio_data)
    n_chunks = max(1, (total_samples + chunk_samples - 1) // chunk_samples)
    total_dur_s = total_samples / float(sr)

    def _mmss(sec: float) -> str:
        s = max(0, int(sec))
        return f"{s // 60:02d}:{s % 60:02d}"

    segments: List[Dict[str, Any]] = []
    texts: List[str] = []

    for ci in range(n_chunks):
        s_idx = ci * chunk_samples
        e_idx = min(total_samples, (ci + 1) * chunk_samples)
        chunk = audio_data[s_idx:e_idx]
        if len(chunk) < int(0.6 * sr):
            continue
        rms = float((chunk.astype("float64") ** 2).mean() ** 0.5)
        if rms < 0.002:
            continue

        start_s = s_idx / float(sr)
        end_s = e_idx / float(sr)
        if status_cb:
            frac = 0.05 + 0.93 * (ci / float(n_chunks))
            status_cb(
                f"{short_name}: parça {ci + 1}/{n_chunks} ({_mmss(start_s)} / {_mmss(total_dur_s)})...",
                frac,
            )

        inputs = processor(
            chunk,
            sampling_rate=sr,
            return_tensors="pt",
            return_attention_mask=True,
        )
        inputs = {
            k: v.to(device, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }

        with torch.no_grad():
            pred_ids = model.generate(
                **inputs,
                language=lang,
                task="transcribe",
                max_new_tokens=400,
                do_sample=False,
                num_beams=1,
            )

        seg_txt = processor.batch_decode(
            pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        del inputs, pred_ids

        if seg_txt:
            segments.append({"start": round(start_s, 2), "end": round(end_s, 2), "text": seg_txt})
            texts.append(seg_txt)

    full_text = re.sub(r"\s+", " ", " ".join(texts)).strip()
    elapsed = round(time.perf_counter() - t0, 2)

    # Free VRAM completely before running the second model
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "text": full_text,
        "segments": segments,
        "elapsed_s": elapsed,
        "device": device,
        "word_count": len(full_text.split()),
    }


def _cache_path(clip_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", clip_id)
    return DUAL_CACHE_DIR / f"{safe_id}.json"


def _audit_report_path(clip_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", clip_id)
    return AUDIT_REPORTS_DIR / f"{safe_id}_audit.json"


def load_cached_dual_asr(clip_id: str) -> Optional[Dict[str, Any]]:
    p = _cache_path(clip_id)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        # Merge saved human resolutions / error reports if present
        ap = _audit_report_path(clip_id)
        if ap.exists():
            saved_audit = json.loads(ap.read_text(encoding="utf-8", errors="replace"))
            data["human_audit"] = saved_audit
        return data
    except Exception as exc:
        logger.warning("Failed to read dual ASR cache for %s: %s", clip_id, exc)
        return None


def run_dual_asr_sync(
    clip_id: str,
    audio_path: Path,
    lang: str,
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
    status_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """Run two independent ASR models on audio_path and cross-audit them."""
    import librosa
    import numpy as np
    import soundfile as sf

    def_a, def_b = default_model_pair(lang)
    m_a = (model_a or def_a).strip()
    m_b = (model_b or def_b).strip()
    if m_a == m_b:
        raise ValueError("Bağımsız denetim için Model A ve Model B farklı seçilmelidir.")

    if status_cb:
        status_cb("Ses dosyası okunuyor (16 kHz mono)...", 5)

    data, sr = sf.read(str(audio_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        sr = 16000
    audio_np = data.astype(np.float32)
    duration_s = round(len(audio_np) / float(sr), 2)

    with _GPU_RUN_LOCK:
        res_a = _transcribe_single_model(
            m_a,
            audio_np,
            sr,
            lang,
            status_cb=lambda msg, frac: status_cb(f"[1/2] {msg}", int(8 + frac * 42)) if status_cb else None,
        )
        if status_cb:
            status_cb(f"[1/2] {m_a.split('/')[-1]} tamamlandı ({res_a['elapsed_s']} sn). Model B başlıyor...", 52)

        res_b = _transcribe_single_model(
            m_b,
            audio_np,
            sr,
            lang,
            status_cb=lambda msg, frac: status_cb(f"[2/2] {msg}", int(52 + frac * 40)) if status_cb else None,
        )

    if status_cb:
        status_cb("İki model çapraz denetleniyor (kelime hizalama ve fark tespiti)...", 92)

    audit = cross_audit_transcripts(
        res_a["text"],
        res_b["text"],
        segments_a=res_a["segments"],
        segments_b=res_b["segments"],
        duration_s=duration_s,
    )

    payload: Dict[str, Any] = {
        "clip_id": clip_id,
        "lang": lang,
        "duration_s": duration_s,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_a": res_a,
        "model_b": res_b,
        "cross_audit": audit,
    }

    tmp = _cache_path(clip_id).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(_cache_path(clip_id))

    if status_cb:
        status_cb("Tamamlandı!", 100)

    return payload


def start_dual_asr_job(
    clip_id: str,
    audio_path: Path,
    lang: str,
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
) -> Dict[str, Any]:
    """Launch dual-model ASR in a background thread and track live progress."""
    with _JOBS_LOCK:
        cur = _ACTIVE_JOBS.get(clip_id)
        if cur and cur.get("state") == "running":
            return dict(cur)
        job = {
            "clip_id": clip_id,
            "state": "running",
            "progress": 2,
            "message": "Bağımsız çift-model ASR kuyruğa alındı...",
            "error": None,
            "started_at": time.time(),
        }
        _ACTIVE_JOBS[clip_id] = job

    def _worker() -> None:
        def _cb(msg: str, pct: int) -> None:
            with _JOBS_LOCK:
                if clip_id in _ACTIVE_JOBS:
                    _ACTIVE_JOBS[clip_id]["message"] = msg
                    _ACTIVE_JOBS[clip_id]["progress"] = pct

        try:
            result = run_dual_asr_sync(
                clip_id=clip_id,
                audio_path=audio_path,
                lang=lang,
                model_a=model_a,
                model_b=model_b,
                status_cb=_cb,
            )
            with _JOBS_LOCK:
                _ACTIVE_JOBS[clip_id] = {
                    "clip_id": clip_id,
                    "state": "done",
                    "progress": 100,
                    "message": "İki model tamamlandı ve çapraz denetlendi.",
                    "error": None,
                    "result": result,
                }
        except Exception as exc:
            logger.exception("Dual ASR job failed for %s", clip_id)
            with _JOBS_LOCK:
                _ACTIVE_JOBS[clip_id] = {
                    "clip_id": clip_id,
                    "state": "error",
                    "progress": 0,
                    "message": f"Hata: {exc}",
                    "error": str(exc),
                }

    t = threading.Thread(target=_worker, daemon=True, name=f"dual-asr-{clip_id}")
    t.start()
    return dict(job)


def get_dual_asr_status(clip_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _ACTIVE_JOBS.get(clip_id)
        if job:
            return dict(job)
    cached = load_cached_dual_asr(clip_id)
    if cached:
        return {
            "clip_id": clip_id,
            "state": "cached",
            "progress": 100,
            "message": "Önbellekten yüklendi.",
            "result": cached,
        }
    return {
        "clip_id": clip_id,
        "state": "idle",
        "progress": 0,
        "message": "Henüz çift-model ASR çalıştırılmadı.",
        "result": None,
    }


def save_human_audit_report(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Persist human cross-audit decisions and manual error reports to disk."""
    clip_id = str(payload.get("clip_id", "")).strip()
    if not clip_id:
        raise ValueError("clip_id zorunludur.")

    decisions = payload.get("decisions") or []
    manual_reports = payload.get("manual_reports") or []
    model_a_id = str(payload.get("model_a_id") or "")
    model_b_id = str(payload.get("model_b_id") or "")
    agreement_pct = payload.get("agreement_pct")
    final_transcript = str(payload.get("final_transcript") or "").strip()

    # Compute accountability tallies (which model was right/wrong)
    a_wins = sum(1 for d in decisions if d.get("resolution") == "model_a")
    b_wins = sum(1 for d in decisions if d.get("resolution") == "model_b")
    both_wrong = sum(1 for d in decisions if d.get("resolution") == "custom")
    unresolved = sum(1 for d in decisions if not d.get("resolution"))

    report = {
        "clip_id": clip_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model_a_id": model_a_id,
        "model_b_id": model_b_id,
        "agreement_pct": agreement_pct,
        "summary": {
            "total_disagreements": len(decisions),
            "model_a_correct": a_wins,
            "model_b_correct": b_wins,
            "both_wrong_human_fixed": both_wrong,
            "unresolved": unresolved,
            "manual_error_reports": len(manual_reports),
        },
        "decisions": decisions,
        "manual_reports": manual_reports,
        "final_word_count": len(final_transcript.split()) if final_transcript else 0,
    }

    ap = _audit_report_path(clip_id)
    tmp = ap.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(ap)

    # Append individual error events to global JSONL log for thesis error analysis
    error_events: List[Dict[str, Any]] = []
    ts = report["updated_at"]
    for d in decisions:
        res = d.get("resolution")
        if res in ("model_a", "model_b", "custom"):
            blamed = (
                model_b_id
                if res == "model_a"
                else (model_a_id if res == "model_b" else "both_models")
            )
            error_events.append({
                "timestamp": ts,
                "clip_id": clip_id,
                "source": "cross_audit_disagreement",
                "diff_id": d.get("id"),
                "audio_time_s": d.get("approx_time_s", 0.0),
                "blamed_model": blamed,
                "model_a_id": model_a_id,
                "model_b_id": model_b_id,
                "model_a_text": d.get("model_a_text", ""),
                "model_b_text": d.get("model_b_text", ""),
                "human_correction": (
                    d.get("model_a_text", "")
                    if res == "model_a"
                    else (d.get("model_b_text", "") if res == "model_b" else d.get("human_text", ""))
                ),
                "error_type": d.get("error_type") or ("disagreement" if res != "custom" else "both_wrong"),
                "note": d.get("note", ""),
            })
    for m in manual_reports:
        error_events.append({
            "timestamp": ts,
            "clip_id": clip_id,
            "source": "human_manual_report",
            "diff_id": m.get("id"),
            "audio_time_s": m.get("audio_time_s", 0.0),
            "blamed_model": m.get("blamed_model", "both_models"),
            "model_a_id": model_a_id,
            "model_b_id": model_b_id,
            "wrong_text": m.get("wrong_text", ""),
            "human_correction": m.get("corrected_text", ""),
            "error_type": m.get("error_type", "wrong_word"),
            "note": m.get("note", ""),
        })

    if error_events:
        with ERROR_LOG_JSONL.open("a", encoding="utf-8") as f:
            for ev in error_events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    return {"ok": True, "clip_id": clip_id, "audit_file": str(ap.relative_to(ROOT_DIR)), "summary": report["summary"]}
