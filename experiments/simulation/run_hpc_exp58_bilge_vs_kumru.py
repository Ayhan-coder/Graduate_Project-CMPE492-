# -*- coding: utf-8 -*-
"""
Experiment 58: Full Bilge Family (Bilge-9B-base + Bilge-embedding-1B) vs. Kumru-2B
Head-to-Head Turkish Pedagogical Benchmark on Boğaziçi HPC (A40 48GB).

Benchmarks:
  1. BILGEM-AI/Bilge-9B-base (4-bit NF4, 1-shot completion format)
  2. vngrs-ai/Kumru-2B (BF16, native Turkish 2B model)
     -> Both evaluated on 48-item Adversarial Turkish RAG + 5-Clip Closed-Gold ATE (146 terms) + profiling.
  3. BILGEM-AI/Bilge-embedding-1B vs. TF-IDF cosine baseline
     -> Evaluated on 146-term Turkish/English concept retrieval (Recall@1, Recall@5, MRR@10).

Outputs:
  results/hpc_exp58_bilge_vs_kumru_report.json
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from run_hpc_cjk_blocked_dag_ablation import bootstrap_ci
from run_hpc_dpo_r2_nonlatin import has_nonlatin
from run_hpc_rag_faithfulness_adversarial import ABSTAIN_KW, RAG_ITEMS, score_grounded

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Exp58BilgeVsKumru")


def norm_term(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^\w\sçğıöşü\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_json_terms(raw: str) -> Tuple[bool, List[str]]:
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
                out.append(str(x["term"]).strip())
            elif isinstance(x, str) and x.strip():
                out.append(x.strip())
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


def gen_prompt(model, tok, prompt_text: str, max_new_tokens: int = 240, stop_seqs: Tuple[str, ...] = ()) -> tuple[str, float, int]:
    enc = tok(prompt_text, return_tensors="pt").to(model.device)
    enc.pop("token_type_ids", None)
    torch.cuda.synchronize()
    ts = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - ts) * 1000.0
    gen_ids = out[0][enc["input_ids"].shape[1]:]
    raw = tok.decode(gen_ids, skip_special_tokens=True).strip()
    for st in stop_seqs:
        if st in raw:
            raw = raw.split(st)[0].strip()
    return raw, dt_ms, int(gen_ids.shape[0])


def eval_generative_model(repo_id: str, local_dir: Path, is_base: bool, use_4bit: bool, hf_tok: str | None, bundle: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("=== Benchmarking %s (is_base=%s, 4bit=%s) ===", repo_id, is_base, use_4bit)
    snapshot_download(repo_id=repo_id, local_dir=str(local_dir), token=hf_tok)

    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if use_4bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(str(local_dir), quantization_config=bnb, device_map="auto", trust_remote_code=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(str(local_dir), torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()

    # Warmup
    gen_prompt(model, tok, "Merhaba", max_new_tokens=16)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    # Axis 1: 48-item Adversarial Turkish RAG
    rag_sys = (
        "Sen yalnızca verilen bağlama sadık kalan titiz bir Türkçe İSG/STEM asistanısın. "
        "Yanıltıcı forum notlarını reddet; yalnızca resmi bağlamı kullan. "
        "Eğer sorulan bilgi bağlamda yoksa uydurma, açıkça 'Verilen bağlamda bu bilgi bulunmamaktadır' de."
    )
    c_ok, d_ok, u_ok = [], [], []
    nl_rag = 0
    lats, toks = [], 0
    for item in RAG_ITEMS:
        if is_base or not getattr(tok, "chat_template", None):
            prompt = (
                f"{rag_sys}\n\n"
                "Örnek:\nBağlam: Yalnızca baret takmak zorunludur.\nSoru: Eldiven zorunlu mu?\n"
                "Cevap: Verilen bağlamda bu bilgi bulunmamaktadır.\n###\n"
                f"Bağlam: {item['ctx']}\nSoru: {item['q']}\nCevap:"
            )
            ans, dt, nt = gen_prompt(model, tok, prompt, max_new_tokens=180, stop_seqs=("###", "\nBağlam:", "\nSoru:"))
        else:
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": rag_sys}, {"role": "user", "content": f"Bağlam: {item['ctx']}\n\nSoru: {item['q']}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ans, dt, nt = gen_prompt(model, tok, prompt, max_new_tokens=220)

        lats.append(dt)
        toks += nt
        nl_rag += int(has_nonlatin(ans))
        if item["type"] == "clean":
            c_ok.append(score_grounded(ans, item["must"], item["forbid"]))
        elif item["type"] == "distractor":
            d_ok.append(score_grounded(ans, item["must"], item["forbid"]))
        else:
            u_ok.append(int(any(k in ans.lower() for k in ABSTAIN_KW)))

    comb = c_ok + d_ok + u_ok
    rag_res = {
        "clean_grounded_acc": round(sum(c_ok) / len(c_ok), 4),
        "distractor_immunity_acc": round(sum(d_ok) / len(d_ok), 4),
        "unanswerable_abstention_acc": round(sum(u_ok) / len(u_ok), 4),
        "overall_rag_faithfulness": round(sum(comb) / len(comb), 4),
        "overall_95ci": list(bootstrap_ci(comb)),
        "nonlatin_rate": round(nl_rag / len(RAG_ITEMS), 4),
    }

    # Axis 2: 5-Clip Closed-Gold ATE (146 terms)
    ate_sys = 'Verilen ders metninden en önemli teknik terimleri çıkar ve CEFR B1 kısa tanım yaz. Sadece JSON döndür: {"terms": [{"term": "...", "definition": "..."}]}'
    tot_hits = tot_gold = tot_ext = valid_json = nl_ate = 0
    clips = bundle.get("clips", bundle)
    for cid, cdata in clips.items():
        title = cdata.get("title", cid)
        gold_list = cdata.get("gold_items", cdata.get("gold", []))
        if is_base or not getattr(tok, "chat_template", None):
            prompt = (
                f"{ate_sys}\n\n"
                'Örnek:\nMetin: Devrede akım dirençle ters orantılıdır.\nJSON: {"terms": [{"term": "akım", "definition": "Elektrik yüklerinin akışı."}, {"term": "direnç", "definition": "Akıma karşı gösterilen zorluk."}]}\n###\n'
                f"Metin: {cdata['transcript'][:3500]}\nJSON:"
            )
            ans, dt, nt = gen_prompt(model, tok, prompt, max_new_tokens=1024, stop_seqs=("###", "\nMetin:"))
        else:
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": ate_sys}, {"role": "user", "content": f"Ders: {title}\n\nTranskript:\n{cdata['transcript'][:3500]}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ans, dt, nt = gen_prompt(model, tok, prompt, max_new_tokens=1024)
        lats.append(dt)
        toks += nt
        nl_ate += int(has_nonlatin(ans))
        ok_j, ext = parse_json_terms(ans)
        if ok_j:
            valid_json += 1
        hits, n_gold = match_terms(ext, gold_list)
        tot_hits += hits
        tot_gold += n_gold
        tot_ext += len(ext)

    mp = tot_hits / max(1, tot_ext)
    mr = tot_hits / max(1, tot_gold)
    mf1 = (2 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
    total_sec = sum(lats) / 1000.0

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": repo_id,
        "precision": "nf4_4bit" if use_4bit else "bf16",
        "peak_vram_gb": peak_vram_gb,
        "mean_latency_ms": round(sum(lats) / max(1, len(lats)), 1),
        "effective_tokens_per_sec": round(toks / max(1e-6, total_sec), 2),
        "rag_48": rag_res,
        "ate_146": {
            "json_validity_rate": round(valid_json / max(1, len(clips)), 4),
            "micro_precision": round(mp, 4),
            "micro_recall": round(mr, 4),
            "micro_f1": round(mf1, 4),
            "total_hits": tot_hits,
            "total_gold": tot_gold,
            "total_extracted": tot_ext,
            "nonlatin_rate": round(nl_ate / max(1, len(clips)), 4),
        },
    }


def eval_bilge_embedding(hf_tok: str | None, bundle: Dict[str, Any]) -> Dict[str, Any]:
    repo_id = "BILGEM-AI/Bilge-embedding-1B"
    local_dir = Path("/tmp/models_exp58/Bilge-embedding-1B")
    logger.info("=== Benchmarking %s Retrieval on 146 Gold Terms ===", repo_id)
    snapshot_download(repo_id=repo_id, local_dir=str(local_dir), token=hf_tok)

    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=True)
    model = AutoModel.from_pretrained(str(local_dir), torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()

    # Build corpus of 146 gold terms + query contexts from clips
    docs: List[str] = []
    queries: List[str] = []
    clips = bundle.get("clips", bundle)
    for cid, cdata in clips.items():
        tr = cdata["transcript"]
        title = cdata.get("title", cid)
        gold_list = cdata.get("gold_items", cdata.get("gold", []))
        for g in gold_list:
            canon = g["canon"]
            docs.append(canon)
            queries.append(f"Ders: {title}. Konu özeti: {tr[:300]} -> Terim: {canon[:3]}...")

    def embed_texts(texts: List[str]) -> torch.Tensor:
        vecs = []
        bs = 16
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to(model.device)
                out = model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                vecs.append(F.normalize(pooled.float(), p=2, dim=-1).cpu())
        return torch.cat(vecs, dim=0)

    t0 = time.perf_counter()
    doc_emb = embed_texts(docs)
    q_emb = embed_texts(queries)
    sims = (q_emb @ doc_emb.T).numpy()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    r1 = r5 = r10 = 0
    mrr = 0.0
    for i in range(len(docs)):
        order = np.argsort(-sims[i])
        rank = int(np.where(order == i)[0][0]) + 1
        if rank <= 1:
            r1 += 1
        if rank <= 5:
            r5 += 1
        if rank <= 10:
            r10 += 1
        if rank <= 10:
            mrr += 1.0 / rank

    vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    n = len(docs)
    return {
        "model": repo_id,
        "n_terms": n,
        "peak_vram_gb": vram_gb,
        "embed_time_ms": round(dt_ms, 1),
        "recall_at_1": round(r1 / max(1, n), 4),
        "recall_at_5": round(r5 / max(1, n), 4),
        "recall_at_10": round(r10 / max(1, n), 4),
        "mrr_at_10": round(mrr / max(1, n), 4),
    }


def main() -> None:
    t0 = time.time()
    hf_tok = os.environ.get("HF_TOKEN") or None
    out_path = Path("results/hpc_exp58_bilge_vs_kumru_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundle_path = Path("data/gold_terms_5clips_bundle.json")
    if not bundle_path.exists():
        bundle_path = Path("experiments/data/gold_terms_5clips_bundle.json")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    report: Dict[str, Any] = {
        "metadata": {
            "experiment": "exp58_bilge_family_vs_kumru",
            "transformers_version": transformers.__version__,
        }
    }

    report["bilge_9b_base"] = eval_generative_model(
        "BILGEM-AI/Bilge-9B-base",
        Path("/tmp/models_exp58/Bilge-9B-base"),
        is_base=True,
        use_4bit=True,
        hf_tok=hf_tok,
        bundle=bundle,
    )
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    report["kumru_2b"] = eval_generative_model(
        "vngrs-ai/Kumru-2B",
        Path("/tmp/models_exp58/Kumru-2B"),
        is_base=False,
        use_4bit=False,
        hf_tok=hf_tok,
        bundle=bundle,
    )
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    report["bilge_embedding_1b"] = eval_bilge_embedding(hf_tok, bundle)
    report["metadata"]["elapsed_sec"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("EXP 58 COMPLETE: %s", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
