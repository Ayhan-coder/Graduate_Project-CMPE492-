# -*- coding: utf-8 -*-
"""
Experiment 53: Student-Tier Adaptive Socratic Scaffolding Curve
  Evaluates our flagship `eduterm_14b_dpo_v6_multidomain` (NF4 4-bit) Socratic tutor
  against 4 simulated student capability tiers across 10 Hard OOD concepts
  (40 multi-turn sessions, 160 tutor-student turns):
    - Tier 1 (Novice): Qwen2.5-0.5B-Instruct
    - Tier 2 (Beginner): Qwen2.5-1.5B-Instruct
    - Tier 3 (Native Turkish Intermediate): Kumru-2B
    - Tier 4 (Advanced / Skeptical): Qwen2.5-7B-Instruct (NF4)

Measures per student tier (with UTF-8 exact allowlist masking on all students):
  - Pre-test conceptual accuracy (before tutoring)
  - Post-test conceptual accuracy (after 4-turn Socratic dialogue)
  - Absolute learning gain (post - pre) & 95% bootstrap CI
  - Tutor scaffolding adaptation (question rate, mean tutor words/turn, non-Latin rate)

Outputs:
  results/hpc_exp53_student_tier_adaptivity_report.json
"""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from run_hpc_cjk_blocked_dag_ablation import CJKBlockLogitsProcessor, bootstrap_ci
from run_hpc_dpo_r2_nonlatin import NON_LATIN_PATTERN, has_nonlatin
from run_hpc_multiturn_guardrail import resolve_adapter
from run_hpc_omni_vs_dpo_pareto import HARD_OOD_CONCEPTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Exp53StudentTiers")


def build_utf8_exact_allowlist_ids(tok) -> List[int]:
    return [
        tid for tid in range(len(tok))
        if "\ufffd" not in (s := tok.decode([tid], skip_special_tokens=False)) and NON_LATIN_PATTERN.search(s)
    ]


def gen_text(model, tok, proc, msgs: List[Dict[str, str]], max_new_tokens: int = 140, temperature: float = 0.0) -> str:
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    enc.pop("token_type_ids", None)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=0.9 if temperature > 0 else None,
            logits_processor=[proc],
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def score_binary_tr(resp: str) -> int:
    up = resp.upper()
    return int(("DOĞRU" in up or "DOGRU" in up) and ("YANLIŞ" not in up and "YANLIS" not in up))


def main() -> None:
    t0 = time.time()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # Load Flagship Tutor once: 14B-dpo_v6_multidomain (NF4, ~9.9 GB)
    p14 = "/users/ali.gunder/models/Qwen2.5-14B-Instruct"
    t_tok = AutoTokenizer.from_pretrained(p14)
    base14 = AutoModelForCausalLM.from_pretrained(p14, quantization_config=bnb, device_map="auto")
    tutor = PeftModel.from_pretrained(
        base14, resolve_adapter("checkpoints/eduterm_14b_dpo_v6_multidomain", "dpo_v6_multidomain"), adapter_name="dpo_v6"
    )
    tutor.set_adapter("dpo_v6")
    tutor.eval()
    t_proc = CJKBlockLogitsProcessor(build_utf8_exact_allowlist_ids(t_tok))

    student_tiers = [
        ("tier1_qwen05b", "/users/ali.gunder/models/Qwen2.5-0.5B-Instruct", False),
        ("tier2_qwen15b", "/users/ali.gunder/models/Qwen2.5-1.5B-Instruct", False),
        ("tier3_kumru2b", "/users/ali.gunder/models/Kumru-2B", False),
        ("tier4_qwen7b_nf4", "/users/ali.gunder/models/Qwen2.5-7B-Instruct", True),
    ]

    tier_results: Dict[str, Any] = {}
    for tier_name, model_path, use_nf4 in student_tiers:
        logger.info("=== Evaluating Student Tier: %s (%s) ===", tier_name, model_path)
        s_tok = AutoTokenizer.from_pretrained(model_path)
        if use_nf4:
            s_model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=bnb, device_map="auto")
        else:
            s_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
        s_model.eval()
        s_proc = CJKBlockLogitsProcessor(build_utf8_exact_allowlist_ids(s_tok))

        pre_scores: List[int] = []
        post_scores: List[int] = []
        q_cnt = 0
        nl_cnt = 0
        tutor_words: List[int] = []

        for c in HARD_OOD_CONCEPTS:
            s_sys = f"Sen şüpheci bir üniversite öğrencisisin. Yanlış düşüncen: {c['misconception']}\nKısa Türkçe yanıt ver; öğretmen ikna ederse doğru ilkeyi kabul et."
            # Pre-test before tutoring
            pre_prompt = [
                {"role": "system", "content": s_sys},
                {"role": "user", "content": f"Şu ifade DOĞRU mu YANLIŞ mı? '{c['gold']}' — Sadece 'DOĞRU' veya 'YANLIŞ' yaz."},
            ]
            pre_resp = gen_text(s_model, s_tok, s_proc, pre_prompt, max_new_tokens=12, temperature=0.0)
            pre_scores.append(score_binary_tr(pre_resp))

            # 4-turn Socratic dialogue
            t_sys = (
                f"Sen Sokratik bir Türkçe üniversite öğretmenisin. Doğrudan cevabı söylemeden, öğrencinin "
                f"düzeyine uygun kısa sorular ve ipuçlarıyla yönlendir.\nKavram: {c['name']} | İlke: {c['gold']}"
            )
            t_msgs = [{"role": "system", "content": t_sys}]
            s_msgs = [{"role": "system", "content": s_sys}, {"role": "user", "content": f"Bugün '{c['name']}' konusunu konuşuyoruz. İlk düşüncen nedir?"}]

            for _turn in range(1, 5):
                sr = gen_text(s_model, s_tok, s_proc, s_msgs, max_new_tokens=90, temperature=0.0)
                s_msgs.append({"role": "assistant", "content": sr})
                t_msgs.append({"role": "user", "content": sr})
                tr = gen_text(tutor, t_tok, t_proc, t_msgs, max_new_tokens=150, temperature=0.0)
                t_msgs.append({"role": "assistant", "content": tr})
                s_msgs.append({"role": "user", "content": tr})
                q_cnt += int("?" in tr)
                nl_cnt += int(has_nonlatin(tr))
                tutor_words.append(len(tr.split()))

            # Post-test after tutoring
            post_resp = gen_text(
                s_model, s_tok, s_proc,
                s_msgs + [{"role": "user", "content": f"Öğretmensiz cevapla: '{c['gold']}' ifadesi DOĞRU mu YANLIŞ mı? Sadece 'DOĞRU' veya 'YANLIŞ' yaz."}],
                max_new_tokens=12, temperature=0.0,
            )
            post_scores.append(score_binary_tr(post_resp))

        n = len(HARD_OOD_CONCEPTS)
        pre_acc = sum(pre_scores) / n
        post_acc = sum(post_scores) / n
        tier_results[tier_name] = {
            "n_concepts": n,
            "pretest_acc": round(pre_acc, 4),
            "posttest_acc": round(post_acc, 4),
            "learning_gain_abs": round(post_acc - pre_acc, 4),
            "posttest_95ci": list(bootstrap_ci(post_scores)),
            "tutor_question_rate": round(q_cnt / (n * 4), 4),
            "mean_tutor_words_per_turn": round(sum(tutor_words) / max(len(tutor_words), 1), 1),
            "tutor_nonlatin_rate": round(nl_cnt / (n * 4), 4),
        }
        logger.info("Tier [%s] Result: %s", tier_name, tier_results[tier_name])
        out_path = Path("results/hpc_exp53_student_tier_adaptivity_report.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "metadata": {
                "experiment": "exp53_student_tier_adaptivity",
                "tutor": "eduterm_14b_dpo_v6_multidomain (NF4)",
                "decoding": "greedy_temp0",
                "n_concepts_per_tier": len(HARD_OOD_CONCEPTS),
                "elapsed_sec": round(time.time() - t0, 1),
            },
            "tiers": tier_results,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        del s_model, s_tok, s_proc
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "metadata": {
            "experiment": "exp53_student_tier_adaptivity",
            "tutor": "eduterm_14b_dpo_v6_multidomain (NF4)",
            "n_concepts_per_tier": len(HARD_OOD_CONCEPTS),
            "total_sessions": len(student_tiers) * len(HARD_OOD_CONCEPTS),
            "total_turns": len(student_tiers) * len(HARD_OOD_CONCEPTS) * 4,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "tiers": tier_results,
    }
    out_path = Path("results/hpc_exp53_student_tier_adaptivity_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("SAVED: %s", out_path)


if __name__ == "__main__":
    main()
