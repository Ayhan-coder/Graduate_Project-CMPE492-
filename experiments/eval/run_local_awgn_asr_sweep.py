# -*- coding: utf-8 -*-
"""
Local RTX 5060 Experiment 1 & 5:
  - Updated n=8 ASR Gold Clean Benchmark (TR-1..3, EN-1..4, EN-12)
  - Controlled AWGN Acoustic Perturbation Sweep (Clean, 20 dB, 10 dB, 5 dB, 0 dB SNR)

Models (all locally cached):
  - openai/whisper-large-v3-turbo (all 5 SNR levels x 8 clips)
  - openai/whisper-medium (Clean, 10 dB, 0 dB x 8 clips)

Outputs:
  - experiments/outputs/local_awgn_asr_n8_report.json
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "experiments" / "data" / "manifest.jsonl"
OUT_PATH = ROOT / "experiments" / "outputs" / "local_awgn_asr_n8_report.json"


def normalize_text(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[^\w\sçğıöşü]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def add_awgn(signal: np.ndarray, snr_db: Optional[float], seed: int = 42) -> np.ndarray:
    if snr_db is None:
        return signal
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(signal.astype(np.float64) ** 2))
    if sig_power <= 1e-12:
        return signal
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape).astype(np.float32)
    noisy = signal + noise
    peak = float(np.max(np.abs(noisy)))
    if peak > 1.0:
        noisy = noisy / peak
    return noisy.astype(np.float32)


def load_manifest() -> List[Dict]:
    clips = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        audio_rel = obj["audio"]
        audio_path = ROOT / "experiments" / audio_rel
        if not audio_path.exists():
            audio_path = ROOT / audio_rel
        ref_text = obj.get("reference", "")
        if not ref_text and obj.get("reference_file"):
            rf = ROOT / "experiments" / obj["reference_file"]
            if rf.exists():
                ref_text = rf.read_text(encoding="utf-8")
        clips.append({
            "id": obj["id"],
            "lang": obj["lang"],
            "audio_path": audio_path,
            "reference": ref_text,
            "gold_how": obj.get("gold_how", "gold"),
        })
    return clips


def preload_audio(clips: List[Dict]) -> Dict[str, tuple]:
    cache = {}
    for c in clips:
        data, sr = sf.read(str(c["audio_path"]), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 16000:
            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
            sr = 16000
        cache[c["id"]] = (data.astype(np.float32), sr, len(data) / float(sr))
    return cache


def transcribe_clip(model, processor, audio: np.ndarray, sr: int, lang: str, device: str, dtype) -> tuple[str, float]:
    t0 = time.perf_counter()
    inputs = processor(
        audio,
        sampling_rate=sr,
        return_tensors="pt",
        truncation=False,
        padding="longest",
        return_attention_mask=True,
    )
    inputs = {k: v.to(device, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
    with torch.no_grad():
        pred_ids = model.generate(
            **inputs,
            language=lang,
            task="transcribe",
            return_timestamps=True,
            condition_on_prev_tokens=False,
            compression_ratio_threshold=1.35,
            temperature=(0.0, 0.2, 0.4, 0.6),
            logprob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
    text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
    elapsed = time.perf_counter() - t0
    return text.strip(), elapsed


def find_local_snapshot(model_id: str) -> str:
    slug = "models--" + model_id.replace("/", "--")
    for base in [
        ROOT / "experiments" / "hf_cache",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]:
        snaps = base / slug / "snapshots"
        if snaps.exists():
            for d in sorted([p for p in snaps.iterdir() if p.is_dir()], reverse=True):
                if (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists() or list(d.glob("*.safetensors")):
                    return str(d)
    return model_id


def run() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[AWGN ASR Sweep] device={device} ({gpu_name})", flush=True)

    clips = load_manifest()
    print(f"Loaded {len(clips)} gold clips: {[c['id'] for c in clips]}", flush=True)
    audio_cache = preload_audio(clips)

    schedule = [
        ("openai/whisper-large-v3-turbo", [None, 20.0, 10.0, 5.0, 0.0]),
        ("openai/whisper-medium", [None, 10.0, 0.0]),
    ]

    results: Dict[str, Dict] = {}
    for model_id, snr_list in schedule:
        local_dir = find_local_snapshot(model_id)
        print(f"\n=== Loading {model_id} from {local_dir} ===", flush=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            local_dir, dtype=dtype, low_cpu_mem_usage=True, local_files_only=True
        ).to(device)
        processor = AutoProcessor.from_pretrained(local_dir, local_files_only=True)
        model.eval()

        results[model_id] = {}
        for snr in snr_list:
            snr_key = "clean" if snr is None else f"{int(snr)}dB"
            per_clip = []
            for idx, c in enumerate(clips):
                raw_audio, sr, dur = audio_cache[c["id"]]
                noisy = add_awgn(raw_audio, snr, seed=42 + idx)
                hyp, lat = transcribe_clip(model, processor, noisy, sr, c["lang"], device, dtype)
                ref_n = normalize_text(c["reference"])
                hyp_n = normalize_text(hyp)
                wer = float(jiwer.wer(ref_n, hyp_n))
                cer = float(jiwer.cer(ref_n, hyp_n))
                rtf = lat / dur
                per_clip.append({
                    "id": c["id"],
                    "lang": c["lang"],
                    "duration_s": round(dur, 2),
                    "latency_s": round(lat, 2),
                    "rtf": round(rtf, 4),
                    "wer": round(wer, 4),
                    "cer": round(cer, 4),
                })
                print(
                    f"  {model_id.split('/')[-1]} | {snr_key:5s} | {c['id']:5s} ({c['lang']}) | "
                    f"WER={wer:.4f} CER={cer:.4f} RTF={rtf:.4f} ({lat:.1f}s)",
                    flush=True,
                )

            tr_rows = [r for r in per_clip if r["lang"] == "tr"]
            en_rows = [r for r in per_clip if r["lang"] == "en"]
            agg = {
                "n_clips": len(per_clip),
                "macro_wer_all": round(sum(r["wer"] for r in per_clip) / len(per_clip), 4),
                "macro_cer_all": round(sum(r["cer"] for r in per_clip) / len(per_clip), 4),
                "macro_wer_tr": round(sum(r["wer"] for r in tr_rows) / len(tr_rows), 4),
                "macro_wer_en": round(sum(r["wer"] for r in en_rows) / len(en_rows), 4),
                "mean_rtf": round(sum(r["rtf"] for r in per_clip) / len(per_clip), 4),
                "pooled_rtf": round(
                    sum(r["latency_s"] for r in per_clip) / sum(r["duration_s"] for r in per_clip), 4
                ),
                "clips": per_clip,
            }
            results[model_id][snr_key] = agg
            print(
                f"  >>> SUMMARY {model_id.split('/')[-1]} [{snr_key}]: "
                f"ALL WER={agg['macro_wer_all']:.4f} (TR={agg['macro_wer_tr']:.4f}, EN={agg['macro_wer_en']:.4f}) "
                f"pooled_RTF={agg['pooled_rtf']:.4f}",
                flush=True,
            )

        del model, processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {
        "experiment": "local_awgn_asr_n8_sweep",
        "hardware": {"device": device, "gpu": gpu_name},
        "n_gold_clips": len(clips),
        "clip_ids": [c["id"] for c in clips],
        "snr_levels_db": ["clean", "20dB", "10dB", "5dB", "0dB"],
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    run()
