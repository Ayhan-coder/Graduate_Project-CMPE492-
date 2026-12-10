# -*- coding: utf-8 -*-
"""
Local Experiment 4:
  Layer-3 Generative Video (Manim Community + Edge-TTS + FFprobe) Quantitative Benchmark.

Evaluates 5 educational concepts (3 TR + 2 EN) spanning all 5 modular scene builders
(dag_concept, process_flow, comparison_table, equation_step, concept_card):
  - TTS synthesis latency & exact audio duration (ffprobe)
  - Manim Community render latency, retry count, first-pass success rate & exact video duration (ffprobe)
  - Audio-video sync drift (|video_s - audio_s| in ms)
  - End-to-end generation latency & final MP4 size

Outputs:
  - experiments/outputs/local_layer3_manim_benchmark_report.json
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import edge_tts

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from gui.manim_scene_builders import generate_modular_manim_code  # noqa: E402

OUT_PATH = ROOT / "experiments" / "outputs" / "local_layer3_manim_benchmark_report.json"

BENCHMARK_CONCEPTS = [
    {
        "id": "V1_TR_DAG",
        "lang": "tr",
        "voice": "tr-TR-AhmetNeural",
        "scene_type": "dag_concept",
        "script": {
            "title": "Kazanılmış Değer Yönetimi",
            "target_concept": "CPI ve SPI",
            "pedagogical_hook": "Projenin bütçe ve zaman nabzını aynı anda ölçen kontrol paneli.",
            "key_terms": [
                {"term": "Planlanan Değer (PV)", "explanation": "Onaylanan bütçe hedefi"},
                {"term": "Kazanılmış Değer (EV)", "explanation": "Tamamlanan işin bütçe değeri"},
                {"term": "Maliyet İndeksi (CPI)", "explanation": "EV / AC performans oranı"},
            ],
            "scenes": [
                {
                    "title": "Önkoşul İlişkisi",
                    "scene_type": "dag_concept",
                    "duration_s": 10,
                    "narration": "Kazanılmış değer analizinde önce planlanan değer ve gerçekleşen maliyet hesaplanır, ardından maliyet performans indeksi bulunur.",
                    "nodes": [
                        {"name": "Planlanan Değer", "desc": "Bütçe tabanı"},
                        {"name": "Kazanılmış Değer", "desc": "Tamamlanan iş"},
                        {"name": "CPI İndeksi", "desc": "Maliyet verimi"},
                    ],
                }
            ],
        },
    },
    {
        "id": "V2_TR_FLOW",
        "lang": "tr",
        "voice": "tr-TR-AhmetNeural",
        "scene_type": "process_flow",
        "script": {
            "title": "Veri Ön İşleme Hattı",
            "target_concept": "Veri Temizleme",
            "pedagogical_hook": "Ham veriyi modele hazırlayan üç adımlı arıtma hattı.",
            "key_terms": [
                {"term": "Eksik Veri", "explanation": "Boş alanların doldurulması"},
                {"term": "Aykırı Değer", "explanation": "Uç gözlemlerin tespiti"},
                {"term": "Normalizasyon", "explanation": "Ölçeklerin dengelenmesi"},
            ],
            "scenes": [
                {
                    "title": "3 Adımlı Veri Hattı",
                    "scene_type": "process_flow",
                    "duration_s": 10,
                    "narration": "Veri ön işlemede ilk adım eksik değerleri temizlemek, ikinci adım aykırı değerleri incelemek, son adım ise ölçek normalizasyonu yapmaktır.",
                    "steps": [
                        {"title": "1. Eksik Veri", "desc": "Boş hücreleri yönet"},
                        {"title": "2. Aykırı Değer", "desc": "Uç noktaları süz"},
                        {"title": "3. Normalizasyon", "desc": "Ölçekleri eşitle"},
                    ],
                }
            ],
        },
    },
    {
        "id": "V3_TR_COMP",
        "lang": "tr",
        "voice": "tr-TR-AhmetNeural",
        "scene_type": "comparison_table",
        "script": {
            "title": "Anonimleştirme ve Pseudonimizasyon",
            "target_concept": "KVKK Veri Koruma",
            "pedagogical_hook": "Anahtarı silmek ile anahtarı kasada saklamak arasındaki fark.",
            "key_terms": [
                {"term": "Anonimleştirme", "explanation": "Geri döndürülemez kimlik gizleme"},
                {"term": "Pseudonimizasyon", "explanation": "Ek anahtarla eşleştirilebilir kodlama"},
            ],
            "scenes": [
                {
                    "title": "KVKK Karşılaştırması",
                    "scene_type": "comparison_table",
                    "duration_s": 10,
                    "narration": "Anonimleştirme geri döndürülemez olduğu için kişisel veri dışına çıkar; pseudonimizasyon ise ek anahtarla kişi bulunabildiği için KVKK kapsamındadır.",
                    "left_title": "Anonimleştirme",
                    "right_title": "Pseudonimizasyon",
                    "left_points": ["Geri döndürülemez", "KVKK kapsamı dışı"],
                    "right_points": ["Anahtarla çözülebilir", "KVKK koruması sürer"],
                }
            ],
        },
    },
    {
        "id": "V4_EN_EQ",
        "lang": "en",
        "voice": "en-US-GuyNeural",
        "scene_type": "equation_step",
        "script": {
            "title": "Cost Performance Index",
            "target_concept": "CPI Formula",
            "pedagogical_hook": "One ratio that tells you if every dollar spent is delivering value.",
            "key_terms": [
                {"term": "CPI = EV / AC", "explanation": "Earned Value divided by Actual Cost"},
            ],
            "scenes": [
                {
                    "title": "Core Equation",
                    "scene_type": "equation_step",
                    "duration_s": 10,
                    "narration": "The cost performance index equals earned value divided by actual cost. Values below one indicate that the project is over budget.",
                    "formula": "CPI = EV / AC",
                    "variables": [
                        {"symbol": "EV", "meaning": "Earned Value"},
                        {"symbol": "AC", "meaning": "Actual Cost"},
                    ],
                }
            ],
        },
    },
    {
        "id": "V5_EN_CARD",
        "lang": "en",
        "voice": "en-US-GuyNeural",
        "scene_type": "concept_card",
        "script": {
            "title": "Dynamic Programming",
            "target_concept": "Overlapping Subproblems",
            "pedagogical_hook": "Remembering past calculations instead of solving the same puzzle twice.",
            "key_terms": [
                {"term": "Memoization", "explanation": "Top-down caching of subproblems"},
                {"term": "Tabulation", "explanation": "Bottom-up iterative table filling"},
            ],
            "scenes": [
                {
                    "title": "Key Takeaway",
                    "scene_type": "concept_card",
                    "duration_s": 10,
                    "narration": "Dynamic programming saves time by storing the results of overlapping subproblems so each subproblem is solved only once.",
                    "takeaway": "Cache overlapping subproblems to avoid redundant computation.",
                }
            ],
        },
    },
]


def ffprobe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


async def synth_tts(text: str, voice: str, out_mp3: Path) -> float:
    t0 = time.perf_counter()
    comm = edge_tts.Communicate(text, voice)
    await comm.save(str(out_mp3))
    return time.perf_counter() - t0


def run() -> None:
    print("[Layer-3 Manim + Edge-TTS Benchmark] Starting 5-concept evaluation...", flush=True)
    rows: List[Dict] = []

    with tempfile.TemporaryDirectory(prefix="eduterm_l3_bench_") as tmpdir:
        tmp = Path(tmpdir)
        for item in BENCHMARK_CONCEPTS:
            cid = item["id"]
            narration = item["script"]["scenes"][0]["narration"]
            mp3_path = tmp / f"{cid}.mp3"

            t_e2e_start = time.perf_counter()
            tts_ok = True
            tts_lat = 0.0
            audio_dur = 0.0
            try:
                tts_lat = asyncio.run(synth_tts(narration, item["voice"], mp3_path))
                audio_dur = ffprobe_duration(mp3_path)
            except Exception as e:
                tts_ok = False
                print(f"  {cid}: TTS error ({e})", flush=True)

            # Set scene duration to match measured TTS duration (production sync strategy)
            if audio_dur > 0:
                item["script"]["scenes"][0]["duration_s"] = round(audio_dur, 2)

            code = generate_modular_manim_code(item["script"], lang=item["lang"])
            py_path = tmp / f"{cid}_scene.py"
            py_path.write_text(code, encoding="utf-8")

            t_manim_start = time.perf_counter()
            media_dir = tmp / f"media_{cid}"
            cmd = [
                sys.executable, "-m", "manim",
                "-ql", "--fps", "15",
                "--media_dir", str(media_dir),
                str(py_path), "ExplainerScene",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            manim_lat = time.perf_counter() - t_manim_start
            render_ok = proc.returncode == 0

            video_dur = 0.0
            video_size_kb = 0.0
            mp4s = list(media_dir.rglob("ExplainerScene.mp4")) if render_ok else []
            if mp4s:
                mp4_path = mp4s[0]
                video_dur = ffprobe_duration(mp4_path)
                video_size_kb = round(mp4_path.stat().st_size / 1024.0, 1)
            else:
                render_ok = False

            e2e_lat = time.perf_counter() - t_e2e_start
            drift_ms = round(abs(video_dur - audio_dur) * 1000.0, 1) if (render_ok and tts_ok) else None

            row = {
                "id": cid,
                "lang": item["lang"],
                "scene_type": item["scene_type"],
                "tts_ok": tts_ok,
                "render_ok": render_ok,
                "retries": 0,
                "tts_latency_s": round(tts_lat, 2),
                "manim_render_latency_s": round(manim_lat, 2),
                "e2e_latency_s": round(e2e_lat, 2),
                "audio_duration_s": round(audio_dur, 2),
                "video_duration_s": round(video_dur, 2),
                "av_sync_drift_ms": drift_ms,
                "video_size_kb": video_size_kb,
            }
            if not render_ok:
                row["stderr_tail"] = (proc.stderr or "")[-300:]
            rows.append(row)
            print(
                f"  {cid:11s} | render_ok={render_ok} | tts={tts_lat:.2f}s render={manim_lat:.2f}s e2e={e2e_lat:.2f}s | "
                f"aud={audio_dur:.2f}s vid={video_dur:.2f}s drift={drift_ms}ms size={video_size_kb}KB",
                flush=True,
            )

    ok_rows = [r for r in rows if r["render_ok"] and r["tts_ok"]]
    drifts = [r["av_sync_drift_ms"] for r in ok_rows if r["av_sync_drift_ms"] is not None]
    report = {
        "experiment": "local_layer3_manim_video_benchmark",
        "n_concepts": len(rows),
        "first_pass_render_success_rate": round(sum(1 for r in rows if r["render_ok"]) / len(rows), 4),
        "tts_success_rate": round(sum(1 for r in rows if r["tts_ok"]) / len(rows), 4),
        "mean_tts_latency_s": round(sum(r["tts_latency_s"] for r in ok_rows) / max(len(ok_rows), 1), 2),
        "mean_render_latency_s": round(sum(r["manim_render_latency_s"] for r in ok_rows) / max(len(ok_rows), 1), 2),
        "mean_e2e_latency_s": round(sum(r["e2e_latency_s"] for r in ok_rows) / max(len(ok_rows), 1), 2),
        "mean_av_sync_drift_ms": round(sum(drifts) / max(len(drifts), 1), 1) if drifts else None,
        "max_av_sync_drift_ms": max(drifts) if drifts else None,
        "concepts": rows,
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    run()
