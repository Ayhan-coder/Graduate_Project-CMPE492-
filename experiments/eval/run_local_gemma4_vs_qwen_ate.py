# -*- coding: utf-8 -*-
"""
Local RTX 5060 Experiment 2:
  Cross-Family 4B Terminology Extraction (ATE) Benchmark
  google/gemma-4-E4B-it (NF4 4-bit) vs Qwen/Qwen3.5-4B (NF4 4-bit)
  on all 5 closed human-gold-term lectures (146 gold terms: TR-1, EN-1, EN-01, EN-02, EN-03).

Outputs:
  - experiments/outputs/local_gemma4_vs_qwen35_ate_report.json
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
GOLD_TERMS_PATH = ROOT / "experiments" / "data" / "gold_terms.json"
MANIFEST_PATH = ROOT / "experiments" / "data" / "manifest.jsonl"
MACHINE_DIR = ROOT / "experiments" / "outputs" / "transcripts" / "machine_only"
OUT_PATH = ROOT / "experiments" / "outputs" / "local_gemma4_vs_qwen35_ate_report.json"

os.environ.setdefault("HF_HOME", str(ROOT / "experiments" / "hf_cache"))


def norm_term(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^\w\sçğıöşü\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_transcript(clip_id: str) -> str:
    # 1. Check manifest.jsonl (TR-1, EN-1)
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("id") == clip_id:
            if obj.get("reference"):
                return obj["reference"]
            if obj.get("reference_file"):
                rf = ROOT / "experiments" / obj["reference_file"]
                if rf.exists():
                    return rf.read_text(encoding="utf-8")
    # 2. Check machine_only transcripts (EN-01, EN-02, EN-03)
    mp = MACHINE_DIR / f"{clip_id}.json"
    if mp.exists():
        obj = json.loads(mp.read_text(encoding="utf-8"))
        return obj.get("full_text") or obj.get("text") or ""
    raise FileNotFoundError(f"No transcript found for {clip_id}")


def build_gold_matchers(terms: List) -> List[Tuple[str, Set[str]]]:
    matchers = []
    for t in terms:
        if isinstance(t, str):
            canon = t
            aliases = {norm_term(t)}
        else:
            canon = t.get("term") or t.get("canonical") or str(t)
            aliases = {norm_term(canon)}
            for a in t.get("aliases", []) or []:
                na = norm_term(a)
                if na:
                    aliases.add(na)
        aliases = {a for a in aliases if a}
        matchers.append((canon, aliases))
    return matchers


def match_extracted(extracted: List[str], matchers: List[Tuple[str, Set[str]]]) -> Dict:
    matched_gold: Set[str] = set()
    matched_ext = 0
    pairs = []
    extra = []

    for ext in extracted:
        ne = norm_term(ext)
        if not ne:
            continue
        hit_canon = None
        for canon, aliases in matchers:
            if ne in aliases or any((len(a) >= 4 and (a in ne or ne in a)) for a in aliases):
                hit_canon = canon
                break
        if hit_canon is not None:
            matched_ext += 1
            matched_gold.add(hit_canon)
            pairs.append([ext, hit_canon])
        else:
            extra.append(ext)

    n_ext = len(extracted)
    n_gold = len(matchers)
    prec = len(matched_gold) / n_ext if n_ext else 0.0
    m_prec = matched_ext / n_ext if n_ext else 0.0
    rec = len(matched_gold) / n_gold if n_gold else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "human_gold_count": n_gold,
        "extracted_count": n_ext,
        "matched_unique_gold": len(matched_gold),
        "matched_mentions": matched_ext,
        "precision": round(prec, 4),
        "mention_precision": round(m_prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "matched_pairs": pairs[:12],
        "extra_sample": extra[:8],
    }


def parse_terms_json(raw: str) -> List[str]:
    # Strip <think>...</think> if present
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            terms = obj.get("terms", [])
            if isinstance(terms, list):
                out = []
                for x in terms:
                    if isinstance(x, str) and x.strip():
                        out.append(x.strip())
                    elif isinstance(x, dict) and x.get("term"):
                        out.append(str(x["term"]).strip())
                if out:
                    return list(dict.fromkeys(out))
        except Exception:
            pass
    # Fallback: JSON array
    m2 = re.search(r"\[.*\]", cleaned, flags=re.S)
    if m2:
        try:
            arr = json.loads(m2.group(0))
            if isinstance(arr, list):
                out = [str(x).strip() for x in arr if isinstance(x, str) and x.strip()]
                if out:
                    return list(dict.fromkeys(out))
        except Exception:
            pass
    # Fallback: bullet lines
    lines = [re.sub(r"^[\-\*\d\.\)\s]+", "", l).strip().strip('",') for l in cleaned.splitlines()]
    lines = [l for l in lines if 2 <= len(l) <= 60 and not l.startswith("{") and not l.startswith("}")]
    return list(dict.fromkeys(lines))[:30]


def find_local_snapshot(model_id: str) -> str:
    slug = "models--" + model_id.replace("/", "--")
    for base in [
        ROOT / "experiments" / "hf_cache",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]:
        snaps = base / slug / "snapshots"
        if snaps.exists():
            for d in sorted([p for p in snaps.iterdir() if p.is_dir()], reverse=True):
                if list(d.glob("*.safetensors")) or (d / "pytorch_model.bin").exists():
                    return str(d)
    return model_id


def run_model_on_clips(model_id: str, clip_data: Dict[str, Dict]) -> Dict:
    local_dir = find_local_snapshot(model_id)
    print(f"\n=== Loading {model_id} from {local_dir} ===", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        quantization_config=bnb,
        device_map="auto",
        max_memory={0: "5.8GiB", "cpu": "24GiB"},
        local_files_only=True,
        trust_remote_code=True,
    )
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    per_clip = {}
    tot_gold = tot_ext = tot_matched_gold = tot_matched_m = 0
    total_lat = 0.0

    for cid, info in clip_data.items():
        lang = "Turkish" if cid.startswith("TR") else "English"
        excerpt = info["transcript"][:6000]
        prompt = (
            f"Extract the 15 to 25 most important domain-specific technical terms and concepts "
            f"taught in this {lang} educational lecture excerpt. "
            f"Return ONLY a valid JSON object of the form {{\"terms\": [\"term1\", \"term2\", ...]}} "
            f"with no extra commentary.\n\nLecture excerpt:\n{excerpt}"
        )
        msgs = [{"role": "user", "content": prompt}]
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if "qwen" in model_id.lower():
            kwargs["enable_thinking"] = False
        try:
            text_in = tok.apply_chat_template(msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            text_in = tok.apply_chat_template(msgs, **kwargs)

        inputs = tok(text_in, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        lat = time.perf_counter() - t0
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
        raw = tok.decode(gen_tokens, skip_special_tokens=True)
        extracted = parse_terms_json(raw)
        metrics = match_extracted(extracted, info["matchers"])
        metrics["latency_s"] = round(lat, 2)
        metrics["gen_tokens"] = int(len(gen_tokens))
        per_clip[cid] = metrics

        tot_gold += metrics["human_gold_count"]
        tot_ext += metrics["extracted_count"]
        tot_matched_gold += metrics["matched_unique_gold"]
        tot_matched_m += metrics["matched_mentions"]
        total_lat += lat
        print(
            f"  {model_id.split('/')[-1]:16s} | {cid:5s} | ext={metrics['extracted_count']:2d} "
            f"gold={metrics['human_gold_count']:2d} hit={metrics['matched_unique_gold']:2d} | "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f} ({lat:.1f}s)",
            flush=True,
        )

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    micro_p = tot_matched_gold / tot_ext if tot_ext else 0.0
    micro_r = tot_matched_gold / tot_gold if tot_gold else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0

    import gc
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "quantization": "NF4-4bit",
        "peak_vram_gb": peak_vram_gb,
        "total_latency_s": round(total_lat, 2),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "total_extracted": tot_ext,
        "total_matched_unique_gold": tot_matched_gold,
        "total_gold": tot_gold,
        "per_clip": per_clip,
    }


def run() -> None:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Cross-Family 4B ATE] GPU={gpu_name}", flush=True)
    gt = json.loads(GOLD_TERMS_PATH.read_text(encoding="utf-8"))
    clip_data = {}
    for cid in ["TR-1", "EN-1", "EN-01", "EN-02", "EN-03"]:
        clip_data[cid] = {
            "transcript": load_transcript(cid),
            "matchers": build_gold_matchers(gt[cid]["terms"]),
        }

    models = ["Qwen/Qwen3.5-4B", "Qwen/Qwen2.5-3B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "unsloth/Llama-3.2-1B-Instruct"]
    out = {
        "experiment": "local_cross_family_4b_ate_benchmark",
        "hardware": {"gpu": gpu_name},
        "clips": list(clip_data.keys()),
        "total_gold_terms": sum(len(v["matchers"]) for v in clip_data.values()),
        "models": {},
    }
    for m in models:
        try:
            out["models"][m] = run_model_on_clips(m, clip_data)
        except Exception as e:
            print(f"ERROR running {m}: {e}", flush=True)
            out["models"][m] = {"error": str(e)}

    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    run()
