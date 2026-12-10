# -*- coding: utf-8 -*-
"""
Google Forms CSV Analyzer for EduTerm CMPE 492 Thesis-Grade Human Evaluation.

Supports BOTH:
  - Compact Counterbalanced English V3 forms (Version 1 & Version 2, 3 concepts + 4 blinded A/B pairs)
  - Legacy Turkish V1 form (4 concepts + 5 blinded A/B pairs)

Usage:
    python analyze_google_forms_csv.py version1.csv [version2.csv ...]
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

# Blinding map for Compact English V3 (4 A/B pairs; A/B labels stay fixed across Version 1 & Version 2)
AB_UNBLIND_EN_V3 = {
    "AB_01": {"Tutor A": "task_separated_hybrid", "Tutor B": "onpolicy_dpo_v2", "Tie": "tie"},
    "AB_02": {"Tutor A": "onpolicy_dpo_v2", "Tutor B": "task_separated_hybrid", "Tie": "tie"},
    "AB_03": {"Tutor A": "onpolicy_dpo_v2", "Tutor B": "prompt_dag_rag_base_14b", "Tie": "tie"},
    "AB_04": {"Tutor A": "base_14b_leak", "Tutor B": "dpo_v4_guardrail_sysguard", "Tie": "tie"},
}

# Blinding map for Compact Turkish V3 (4 A/B pairs; parallel to English V3)
AB_UNBLIND_TR_V3 = {
    "AB_01": {"Öğretmen A": "task_separated_hybrid", "Öğretmen B": "onpolicy_dpo_v2", "Eşit": "tie"},
    "AB_02": {"Öğretmen A": "onpolicy_dpo_v2", "Öğretmen B": "task_separated_hybrid", "Eşit": "tie"},
    "AB_03": {"Öğretmen A": "onpolicy_dpo_v2", "Öğretmen B": "prompt_dag_rag_base_14b", "Eşit": "tie"},
    "AB_04": {"Öğretmen A": "base_14b_leak", "Öğretmen B": "dpo_v4_guardrail_sysguard", "Eşit": "tie"},
}

# Blinding map for Legacy Turkish V1 (5 A/B pairs)
AB_UNBLIND_TR_V1 = {
    "AB_01": {"Öğretmen A": "task_separated_hybrid", "Öğretmen B": "onpolicy_dpo_v2", "Eşit": "tie"},
    "AB_02": {"Öğretmen A": "onpolicy_dpo_v2", "Öğretmen B": "task_separated_hybrid", "Eşit": "tie"},
    "AB_03": {"Öğretmen A": "task_separated_hybrid", "Öğretmen B": "onpolicy_dpo_v2", "Eşit": "tie"},
    "AB_04": {"Öğretmen A": "onpolicy_dpo_v2", "Öğretmen B": "prompt_dag_rag_base_14b", "Eşit": "tie"},
    "AB_05": {"Öğretmen A": "base_14b_leak", "Öğretmen B": "dpo_v4_guardrail_sysguard", "Eşit": "tie"},
}

QUIZ_GOLD_EN_V3 = {
    "[C1] Quick Check": "Yes, because it has the potential to cause harm",
    "[C2] Quick Check": "No, it is covered under contract performance",
    "[C3] Quick Check": "Storing and reusing results of overlapping subproblems",
}

QUIZ_GOLD_TR_V3 = {
    "[C1] Hızlı Kontrol": "Evet, zarar verme potansiyeli taşıdığı için tehlikedir",
    "[C2] Hızlı Kontrol": "Hayır, sözleşmenin yerine getirilmesi kapsamındadır",
    "[C3] Hızlı Kontrol": "Örtüşen alt problemlerin sonuçlarını kaydedip yeniden kullanmak",
}

QUIZ_GOLD_TR_V1 = {
    "Kontrol Sorusu 1": "Evet, zarar verme potansiyeli taşıdığı için tehlikedir",
    "Kontrol Sorusu 2": "Hayır, sözleşmenin ifası kapsamında hukuki sebep vardır",
    "Kontrol Sorusu 3": "Örtüşen alt problemlerin sonuçlarını bellekte saklaması",
    "Kontrol Sorusu 4": "Reel olarak azalır (negatif reel getiri)",
}


def exact_binomial_p(wins_a: int, wins_b: int) -> float:
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    p = sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return round(min(1.0, 2.0 * p), 6)


def detect_form_version(headers: List[str]) -> str:
    joined = " | ".join(headers)
    if "Overall Preference" in joined or "Consent to participate" in joined:
        return "en_v3_compact"
    if "[C1] Hızlı Kontrol" in joined or "Katılım Onayı" in joined:
        return "tr_v3_compact"
    return "tr_v1_legacy"


def has_consent(row: Dict[str, str], version: str) -> bool:
    for col, val in row.items():
        cl = col.lower()
        v = (val or "").strip().lower()
        if version == "en_v3_compact" and "consent" in cl:
            return v in ("i consent", "yes, i consent")
        if version == "tr_v3_compact" and "katılım onayı" in cl:
            return v == "onaylıyorum"
        if version == "tr_v1_legacy" and "etik onam" in cl:
            return "evet" in v
    return True


def analyze(csv_paths: List[Path]) -> Dict:
    all_rows: List[Dict[str, str]] = []
    detected_versions = set()
    per_file_counts: Dict[str, int] = {}

    for path in csv_paths:
        with path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            headers = list(reader.fieldnames or [])
            rows = list(reader)
            ver = detect_form_version(headers)
            detected_versions.add(ver)
            per_file_counts[path.name] = len(rows)
            all_rows.extend(rows)

    if len(detected_versions) > 1:
        raise ValueError(f"Cannot mix different questionnaire versions in one run: {sorted(detected_versions)}")

    version = next(iter(detected_versions)) if detected_versions else "en_v3_compact"
    is_en = version == "en_v3_compact"
    is_compact = version in ("en_v3_compact", "tr_v3_compact")
    ab_map = AB_UNBLIND_EN_V3 if is_en else (AB_UNBLIND_TR_V3 if is_compact else AB_UNBLIND_TR_V1)
    quiz_gold = QUIZ_GOLD_EN_V3 if is_en else (QUIZ_GOLD_TR_V3 if is_compact else QUIZ_GOLD_TR_V1)
    pref_marker = "Overall Preference" if is_en else "Genel Tercih"
    h2h_ids = ("AB_01", "AB_02") if is_compact else ("AB_01", "AB_02", "AB_03")

    rows = [r for r in all_rows if has_consent(r, version)]
    excluded_non_consent = len(all_rows) - len(rows)

    clarity_scores: List[float] = []
    fluency_scores: List[float] = []
    cogload_scores: List[float] = []
    quiz_correct = 0
    quiz_total = 0

    ab_by_scenario: Dict[str, Dict[str, int]] = {ab_id: {} for ab_id in ab_map}
    socratic_ratings: List[float] = []
    prereq_ratings: List[float] = []
    style_ratings: List[float] = []
    adoption_scores: List[float] = []
    guardrail_utility_scores: List[float] = []

    for row in rows:
        for col, val in row.items():
            v = (val or "").strip()
            if not v:
                continue
            if is_compact and "[C" in col and ("How clear and easy" in col or "ne kadar net ve anlaşılırdı" in col):
                clarity_scores.append(float(v))
            elif not is_compact and "[K" in col and "Anlaşılırlık" in col:
                clarity_scores.append(float(v))
            elif not is_compact and "[K" in col and "Türkçe akıcılığı" in col:
                fluency_scores.append(float(v))
            elif not is_compact and "[K" in col and "Öğrenme kolaylığı" in col:
                cogload_scores.append(float(v))
            elif "Sokratik yönlendirme" in col and "[AB_" in col:
                socratic_ratings.append(float(v))
            elif "Ön koşul" in col and "[AB_" in col:
                prereq_ratings.append(float(v))
            elif "Türkçe akıcılığı ve üslup" in col and "[AB_" in col:
                style_ratings.append(float(v))
            elif "kullanmak ister miydiniz" in col or "study assistant like this" in col:
                adoption_scores.append(float(v))
            elif "doğrudan cevap vermek yerine" in col or "guides you with hints instead of giving direct homework answers" in col:
                guardrail_utility_scores.append(float(v))
            else:
                for q_prefix, gold in quiz_gold.items():
                    if q_prefix in col:
                        quiz_total += 1
                        if v == gold:
                            quiz_correct += 1
                for ab_id, mapping in ab_map.items():
                    if f"[{ab_id}]" in col and pref_marker in col:
                        key = mapping.get(v, "tie")
                        ab_by_scenario[ab_id][key] = ab_by_scenario[ab_id].get(key, 0) + 1

    dpo_v2_vs_hyb_dpo = sum(ab_by_scenario[ab_id].get("onpolicy_dpo_v2", 0) for ab_id in h2h_ids)
    dpo_v2_vs_hyb_hyb = sum(ab_by_scenario[ab_id].get("task_separated_hybrid", 0) for ab_id in h2h_ids)
    dpo_v2_vs_hyb_ties = sum(ab_by_scenario[ab_id].get("tie", 0) for ab_id in h2h_ids)

    mean = lambda lst: round(sum(lst) / len(lst), 3) if lst else None
    result: Dict = {
        "form_version": version,
        "input_files_raw_rows": per_file_counts,
        "excluded_non_consent": excluded_non_consent,
        "consented_participants": len(rows),
        "concept_explanations": {
            "mean_clarity_1_to_5": mean(clarity_scores),
            "comprehension_quiz_accuracy": round(quiz_correct / max(quiz_total, 1), 4),
        },
        "ab_preferences_by_scenario": ab_by_scenario,
        "dpo_v2_vs_hybrid_head_to_head": {
            "pairs_included": list(h2h_ids),
            "onpolicy_dpo_v2_wins": dpo_v2_vs_hyb_dpo,
            "task_separated_hybrid_wins": dpo_v2_vs_hyb_hyb,
            "ties": dpo_v2_vs_hyb_ties,
            "exact_sign_test_p_excluding_ties": exact_binomial_p(dpo_v2_vs_hyb_dpo, dpo_v2_vs_hyb_hyb),
        },
        "overall_system_feedback": {
            "adoption_intent_1_to_5": mean(adoption_scores),
            "anti_cheat_guardrail_utility_1_to_5": mean(guardrail_utility_scores),
        },
    }
    if not is_compact:
        result["concept_explanations"]["mean_turkish_1_to_5"] = mean(fluency_scores)
        result["concept_explanations"]["mean_cognitive_ease_1_to_5"] = mean(cogload_scores)
        result["preferred_tutor_rubric_means_1_to_5"] = {
            "socratic": mean(socratic_ratings),
            "prerequisite_grounding": mean(prereq_ratings),
            "turkish_fluency": mean(style_ratings),
        }
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_google_forms_csv.py <v1.csv> [v2.csv ...]")
        sys.exit(1)
    res = analyze([Path(p) for p in sys.argv[1:]])
    print(json.dumps(res, ensure_ascii=False, indent=2))
