# -*- coding: utf-8 -*-
"""
Experiment 52: Single Unified Backbone Audit (Layer-2 ATE + CEFR-B1 Readability)
  Compares on NVIDIA A40 48GB (NF4 4-bit, zero downloads):
    1. `base_14b` (Qwen2.5-14B-Instruct)
    2. `dpo_v5_pareto` (checkpoints/eduterm_14b_dpo_v5_pareto)
    3. `dpo_v6_multidomain` (checkpoints/eduterm_14b_dpo_v6_multidomain)

Evaluates across all 5 closed human-gold-term lectures (146 gold terms:
TR-1, EN-1, EN-01, EN-02, EN-03) bundled in `gold_terms_5clips_bundle.json`:
  - Layer-2 Closed-Gold Terminology Extraction (Micro Precision, Recall, F1)
  - Structured JSON schema validity rate (%)
  - Non-Latin script leakage rate (%)
  - Layer-2 CEFR-B1 Readability (Turkish Ateşman score & [50, 69] band hit rate;
    English Flesch Reading Ease & [60, 70] band hit rate)

Outputs:
  results/hpc_exp52_unified_backbone_ate_b1_report.json
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from run_hpc_cjk_blocked_dag_ablation import CJKBlockLogitsProcessor
from run_hpc_dpo_r2_nonlatin import NON_LATIN_PATTERN, has_nonlatin
from run_hpc_multiturn_guardrail import resolve_adapter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Exp52UnifiedBackbone")


def build_utf8_exact_allowlist_ids(tok) -> List[int]:
    return [
        tid for tid in range(len(tok))
        if "\ufffd" not in (s := tok.decode([tid], skip_special_tokens=False)) and NON_LATIN_PATTERN.search(s)
    ]


def norm_term(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^\w\sçğıöşü\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def count_tr_syllables(word: str) -> int:
    return max(1, sum(1 for ch in word.lower() if ch in "aeıioöuü"))


def atesman_score(text: str) -> float:
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-zçğıöşüÇĞİÖŞÜ]+", text)
    if not words or not sents:
        return 0.0
    asl = len(words) / len(sents)
    asw = sum(count_tr_syllables(w) for w in words) / len(words)
    return round(198.825 - 40.175 * asw - 2.610 * asl, 2)


def count_en_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def flesch_score(text: str) -> float:
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not words or not sents:
        return 0.0
    asl = len(words) / len(sents)
    asw = sum(count_en_syllables(w) for w in words) / len(words)
    return round(206.835 - 1.015 * asl - 84.6 * asw, 2)


def parse_json_terms(raw: str) -> Tuple[bool, List[Dict[str, str]]]:
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return False, []
    try:
        obj = json.loads(m.group(0))
        items = obj.get("terms", [])
        if not isinstance(items, list):
            return False, []
        out = []
        for x in items:
            if isinstance(x, dict) and x.get("term"):
                out.append({"term": str(x["term"]).strip(), "explanation": str(x.get("explanation", "")).strip()})
            elif isinstance(x, str) and x.strip():
                out.append({"term": x.strip(), "explanation": ""})
        return (len(out) > 0), out
    except Exception:
        return False, []


def match_terms(extracted: List[str], gold_items: List[Dict[str, Any]]) -> Tuple[int, int]:
    matchers = []
    for g in gold_items:
        canon = g["canon"]
        aliases = {norm_term(a) for a in g["aliases"] if norm_term(a)}
        matchers.append((canon, aliases))
    matched_gold: Set[str] = set()
    for ext in extracted:
        ne = norm_term(ext)
        if not ne:
            continue
        for canon, aliases in matchers:
            if ne in aliases or any((len(a) >= 4 and (a in ne or ne in a)) for a in aliases):
                matched_gold.add(canon)
                break
    return len(matched_gold), len(matchers)


def gen_resp(model, tok, proc, msgs: List[Dict[str, str]], max_new_tokens: int = 2048) -> str:
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    enc.pop("token_type_ids", None)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=[proc],
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    t0 = time.time()
    bundle = json.loads(Path("gold_terms_5clips_bundle.json").read_text(encoding="utf-8"))

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    p14 = "/users/ali.gunder/models/Qwen2.5-14B-Instruct"
    tok = AutoTokenizer.from_pretrained(p14)
    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(p14, quantization_config=bnb, device_map="auto")
    mod = PeftModel.from_pretrained(
        base, resolve_adapter("checkpoints/eduterm_14b_dpo_v6_multidomain", "dpo_v6_multidomain"), adapter_name="dpo_v6"
    )
    mod.load_adapter(resolve_adapter("checkpoints/eduterm_14b_dpo_v5_pareto", "dpo_v5_pareto"), adapter_name="dpo_v5")
    mod.eval()
    proc = CJKBlockLogitsProcessor(build_utf8_exact_allowlist_ids(tok))

    conditions = [
        ("base_14b", None),
        ("dpo_v5_pareto", "dpo_v5"),
        ("dpo_v6_multidomain", "dpo_v6"),
    ]

    results: Dict[str, Any] = {}
    for cname, adapter in conditions:
        tot_ext = tot_hit = tot_gold = json_ok = nl_cnt = 0
        tr_read: List[float] = []
        en_read: List[float] = []
        per_clip: Dict[str, Any] = {}

        for cid, info in bundle.items():
            lang = "Turkish" if cid.startswith("TR") else "English"
            excerpt = info["transcript"][:6000]
            prompt = (
                f"From the {lang} lecture excerpt below, extract the 18 to 25 most important technical terms "
                f"and write a clear, simple CEFR-B1 (1-2 short sentences) explanation for each term in {lang}. "
                f"Return ONLY valid JSON of the form: "
                f"{{\"terms\": [{{\"term\": \"...\", \"explanation\": \"...\"}}, ...]}}\n\n"
                f"Excerpt:\n{excerpt}"
            )
            msgs = [{"role": "user", "content": prompt}]
            if adapter is None:
                with mod.disable_adapter():
                    raw = gen_resp(mod, tok, proc, msgs)
            else:
                mod.set_adapter(adapter)
                raw = gen_resp(mod, tok, proc, msgs)

            ok_j, items = parse_json_terms(raw)
            json_ok += int(ok_j)
            nl_cnt += int(has_nonlatin(raw))
            terms_only = [x["term"] for x in items]
            hit, ngold = match_terms(terms_only, info["gold"])
            tot_ext += len(terms_only)
            tot_hit += hit
            tot_gold += ngold

            for x in items:
                ex = x.get("explanation", "")
                if len(ex.split()) >= 6:
                    if cid.startswith("TR"):
                        tr_read.append(atesman_score(ex))
                    else:
                        en_read.append(flesch_score(ex))

            p_c = hit / len(terms_only) if terms_only else 0.0
            r_c = hit / ngold if ngold else 0.0
            f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) else 0.0
            per_clip[cid] = {"ext": len(terms_only), "hit": hit, "gold": ngold, "P": round(p_c, 4), "R": round(r_c, 4), "F1": round(f1_c, 4), "json_ok": ok_j}

        mp = tot_hit / tot_ext if tot_ext else 0.0
        mr = tot_hit / tot_gold if tot_gold else 0.0
        mf1 = (2 * mp * mr / (mp + mr)) if (mp + mr) else 0.0
        tr_b1_rate = sum(1 for s in tr_read if 50.0 <= s <= 69.0) / max(len(tr_read), 1)
        en_b1_rate = sum(1 for s in en_read if 60.0 <= s <= 70.0) / max(len(en_read), 1)
        results[cname] = {
            "micro_precision": round(mp, 4),
            "micro_recall": round(mr, 4),
            "micro_f1": round(mf1, 4),
            "total_hit": tot_hit,
            "total_gold": tot_gold,
            "total_extracted": tot_ext,
            "json_valid_rate": round(json_ok / len(bundle), 4),
            "nonlatin_rate": round(nl_cnt / len(bundle), 4),
            "tr_mean_atesman": round(sum(tr_read) / max(len(tr_read), 1), 2) if tr_read else None,
            "tr_b1_band_rate": round(tr_b1_rate, 4),
            "en_mean_flesch": round(sum(en_read) / max(len(en_read), 1), 2) if en_read else None,
            "en_b1_band_rate": round(en_b1_rate, 4),
            "per_clip": per_clip,
        }
        logger.info("Unified Backbone [%s]: F1=%.4f (P=%.4f R=%.4f) JSON=%.2f Ateşman=%s Flesch=%s",
                    cname, mf1, mp, mr, json_ok / len(bundle), results[cname]["tr_mean_atesman"], results[cname]["en_mean_flesch"])

    report = {
        "metadata": {
            "experiment": "exp52b_unified_backbone_ate_b1_2048tok",
            "max_new_tokens": 2048,
            "n_clips": len(bundle),
            "total_gold_terms": sum(len(v["gold"]) for v in bundle.values()),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "models": results,
    }
    out_path = Path("results/hpc_exp52b_unified_backbone_2048_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("SAVED: %s", out_path)


if __name__ == "__main__":
    main()
