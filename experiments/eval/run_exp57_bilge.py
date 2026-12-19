"""EduTerm Exp 57. Run from the repository root with python -m experiments.eval.run_exp57_bilge."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from experiments.eval_gold_terms import evaluate_clip

EXPERIMENTS = Path(__file__).resolve().parents[1]
GOLD_BUNDLE = EXPERIMENTS / "data" / "gold_terms_5clips_bundle.json"
MODELS = {
    "ate": ("BILGEM-AI/Bilge-9B-base", "80a1afcddd45b33cebad7924d3233316d33dde88"),
    "retrieval": ("BILGEM-AI/Bilge-embedding-1B", "fe3d333f21dca7dc28d62bffc9d9a8660f2efd16"),
    "translation": ("BILGEM-AI/Bilge-gemma3-27b-translate", "e9e6fcf101e386ae7d7c8f7b82dffa9afcb0a103"),
    "baseline": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
}
RETRIEVAL_PROBES = (
    ("Rezervasyonu olan misafir otele hiç gelmezse bu durum nasıl adlandırılır?", "TOUR-02"),
    ("Kimse yaralanmadı ama küçük bir farkla kazadan dönüldü. Bu olayın adı nedir?", "ISG-01"),
    ("Kişisel bilgilerin niçin ve nasıl kullanılacağını belirleyen taraf hangisidir?", "KVKK-01"),
    ("Bir devre halkasındaki potansiyel farklarının toplamının sıfır olduğunu hangi yasa söyler?", "EE-01"),
    ("Which measure totals the greenhouse gases a company produces in CO2 equivalents?", "ESG-01"),
    ("What method solves a circuit by treating the potential at each connection point as an unknown?", "EE-02"),
)
TRANSLATION_PAIRS = (
    ("Critical path analysis identifies the tasks that determine the project duration.",
     "Kritik yol analizi, proje süresini belirleyen görevleri tespit eder."),
    ("The sprint backlog lists the work the team plans to complete during the sprint.",
     "Sprint iş listesi, ekibin sprint sırasında tamamlamayı planladığı işleri listeler."),
    ("Two resistors connected in series carry the same current.",
     "Seri bağlı iki dirençten aynı akım geçer."),
    ("A language model can miss technical terms even when the transcript is accurate.",
     "Transkript doğru olsa bile dil modeli teknik terimleri gözden kaçırabilir."),
)


def load_ate_clips() -> dict:
    clips = json.loads(GOLD_BUNDLE.read_text(encoding="utf-8"))
    return {
        clip_id: {
            "transcript": entry["transcript"][:6000],
            "terms": [{"canonical": term["canon"], "aliases": term["aliases"]} for term in entry["gold"]],
        }
        for clip_id, entry in clips.items()
    }


def extraction_prompt(transcript: str, turkish: bool) -> str:
    if turkish:
        instruction = (
            'Sadece hedef derste geçen en önemli teknik terimleri, özgün yazımlarıyla listele. '
            'Örnekten terim alma. En fazla 25 terim döndür. Yanıt yalnızca bir JSON nesnesi olsun.'
        )
        example = 'Örnek ders: Mercek ve ışığın kırılması.\nÖrnek yanıt: {"terms": ["mercek", "ışığın kırılması"]}'
        excerpt = f"Hedef ders: {transcript}\nHedef yanıt:"
    else:
        instruction = (
            'List the most important technical terms from the target lecture in their original wording. '
            'Exclude terms from the example. Return only one JSON object with at most 25 terms.'
        )
        example = 'Example lecture: Lenses and refraction.\nExample answer: {"terms": ["lenses", "refraction"]}'
        excerpt = f"Target lecture: {transcript}\nTarget answer:"
    return f"{instruction}\n\n{example}\n\n{excerpt}"


def read_terms(raw: str) -> list[str] | None:
    """Score the first JSON object, allowing the base LM to continue after it."""
    start = raw.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError:
        return None
    terms = obj.get("terms")
    if not isinstance(terms, list) or any(not isinstance(term, str) or not term.strip() for term in terms):
        return None
    return list(dict.fromkeys(term.strip() for term in terms))


def run_ate(complete, *, baseline: bool, prefix_json: bool = False) -> dict:
    rows = {}
    json_prefix = '{"terms": [' if prefix_json else ""
    for clip_id, entry in load_ate_clips().items():
        prompt = extraction_prompt(entry["transcript"], turkish=clip_id.startswith("TR"))
        request = [{"role": "user", "content": prompt}] if baseline else f"{prompt} {json_prefix}".rstrip()
        raw, latency = complete(request, max_new_tokens=384, stop_strings=["}"])
        terms = read_terms(json_prefix + raw)
        rows[clip_id] = {
            **evaluate_clip(terms or [], entry),
            "valid_terms_json": terms is not None,
            "terms": terms,
            "raw_generation": raw,
            "latency_s": latency,
        }
        print(f"{clip_id}: F1={rows[clip_id]['f1']:.3f} ({latency:.1f}s)", flush=True)
    hits = sum(row["tp"] for row in rows.values())
    emitted = sum(row["emitted_count"] for row in rows.values())
    gold = sum(row["gold_count"] for row in rows.values())
    return {
        "json_prefix_provided": prefix_json,
        "clip_count": len(rows),
        "reference_term_count": gold,
        "max_excerpt_chars": 6000,
        "valid_json_clips": sum(row["valid_terms_json"] for row in rows.values()),
        "micro_precision": hits / emitted if emitted else 0.0,
        "micro_recall": hits / gold,
        "micro_f1": 2 * hits / (gold + emitted),
        "clips": rows,
    }


def run_retrieval(model_dir: Path | None) -> dict:
    from experiments.rag.domain_rag_extractor import DEFAULT_KB, HybridRetriever

    retriever = HybridRetriever(DEFAULT_KB)
    top_k = 4
    rows = [
        {"query": query, "reference": gold, "tfidf_hybrid": [hit["id"] for hit in retriever.retrieve(query)]}
        for query, gold in RETRIEVAL_PROBES
    ]
    systems = ["tfidf_hybrid"]
    if model_dir is not None:
        import torch
        from sentence_transformers import SentenceTransformer

        # The official, revision-pinned embedding model defines a bidirectional Llama encoder.
        model = SentenceTransformer(
            str(model_dir), device="cuda", local_files_only=True, trust_remote_code=True,
            model_kwargs={"dtype": torch.bfloat16},
        )
        docs = [
            f"{item['canonical_name']} {' '.join(item.get('aliases', []))} {item['definition']}"
            for item in DEFAULT_KB
        ]
        doc_vectors = model.encode_document(docs, convert_to_tensor=True)
        query_vectors = model.encode_query([row["query"] for row in rows], convert_to_tensor=True)
        indices = model.similarity(query_vectors, doc_vectors).topk(top_k, dim=1).indices.tolist()
        for row, indices_for_query in zip(rows, indices, strict=True):
            row["bilge_dense"] = [DEFAULT_KB[i]["id"] for i in indices_for_query]
        systems.append("bilge_dense")
    metrics = {}
    for system in systems:
        ranks = [
            row[system].index(row["reference"]) + 1 if row["reference"] in row[system] else 0
            for row in rows
        ]
        metrics[system] = {
            "recall_at_4": sum(rank > 0 for rank in ranks) / len(ranks),
            "mrr_at_4": sum(1 / rank for rank in ranks if rank) / len(ranks),
        }
    return {"evaluation": "small, in-project retrieval probe", "metrics": metrics, "queries": rows}


def run_translation(complete) -> dict:
    from sacrebleu.metrics import CHRF

    directions = {}
    for lang, direction, source_index in (("Turkish", "en_to_tr", 0), ("English", "tr_to_en", 1)):
        rows = []
        for pair in TRANSLATION_PAIRS:
            source, reference = pair[source_index], pair[1 - source_index]
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Translate the following segment into {lang}, "
                 f"without additional explanation.\n\n{source}"},
            ]
            prediction, latency = complete(messages, max_new_tokens=128)
            rows.append({"source": source, "reference": reference, "translation": prediction, "latency_s": latency})
        score = CHRF().corpus_score([row["translation"] for row in rows], [[row["reference"] for row in rows]])
        directions[direction] = {"chrf": score.score, "examples": rows}
    return {"evaluation": "bidirectional domain smoke test", "directions": directions}


def model_snapshot(task: str, cache_dir: Path, *, download: bool) -> Path:
    from huggingface_hub import snapshot_download

    model_id, revision = MODELS[task]
    cache_roots = [cache_dir] if download else [cache_dir, EXPERIMENTS / "hf_cache"]
    for root in cache_roots:
        path = root / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision
        if (path / "config.json").is_file() and any(path.glob("*.safetensors")) and not download:
            return path
    return Path(snapshot_download(
        model_id, revision=revision, cache_dir=cache_dir,
        local_files_only=not download,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.py", "LICENSE*", "NOTICE*", "*.md", "*TERMS.txt"],
    ))


class _Bfloat16Checkpoint:
    """Read tensor slices without mapping the full single-file Windows checkpoint."""

    def __init__(self, file, *, framework, device, backend):
        self.path = Path(file)
        with self.path.open("rb") as source:
            header_length = int.from_bytes(source.read(8), "little")
            if not 0 < header_length <= 100_000_000:
                raise ValueError("Invalid safetensors header size")
            self.header = json.loads(source.read(header_length))
        self.header.pop("__metadata__", None)
        self.data_start = 8 + header_length

    def keys(self):
        return self.header.keys()

    def get_slice(self, key):
        entry = self.header[key]
        start, end = entry["data_offsets"]
        shape = entry["shape"]
        if entry["dtype"] != "BF16" or not 0 <= start <= end or end - start != 2 * math.prod(shape):
            raise ValueError(f"Unexpected tensor metadata for {key}")
        return _Bfloat16CheckpointTensor(self.path, self.data_start + start, end - start, shape)

    def __exit__(self, *args):
        return None


class _Bfloat16CheckpointTensor:
    def __init__(self, path, offset, length, shape):
        self.path = path
        self.offset = offset
        self.length = length
        self.shape = shape

    def __getitem__(self, index):
        import torch

        buffer = bytearray(self.length)
        with self.path.open("rb") as source:
            source.seek(self.offset)
            if source.readinto(buffer) != self.length:
                raise ValueError("Truncated checkpoint tensor")
        return torch.frombuffer(buffer, dtype=torch.bfloat16).reshape(self.shape)[index]


def load_generator(path: Path, *, qwen: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, modeling_utils

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    windows = sys.platform == "win32"
    bilge_9b = path.name == MODELS["ate"][1]
    reader = patch.object(modeling_utils, "safe_open", _Bfloat16Checkpoint) if windows and bilge_9b else nullcontext()
    with reader:
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
            disable_mmap=windows and qwen,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            ),
        ).eval()
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    def complete(request, *, max_new_tokens: int, stop_strings: list[str] | None = None) -> tuple[str, float]:
        if isinstance(request, str):
            inputs = tokenizer(request, return_tensors="pt")
        else:
            kwargs = {"enable_thinking": False} if qwen else {}
            inputs = tokenizer.apply_chat_template(
                request, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt", **kwargs,
            )
        inputs = inputs.to(model.device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        stopping = {"stop_strings": stop_strings, "tokenizer": tokenizer} if stop_strings else {}
        with torch.inference_mode():
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=pad_id, **stopping,
            )
        torch.cuda.synchronize()
        generated = output[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip(), round(time.perf_counter() - start, 3)

    return complete


def run_interactive(complete) -> None:
    model_id, _ = MODELS["ate"]
    identity = "Ben TÜBİTAK BİLGEM'in Bilge 9B Base modeliyim. Bu bilgisayarda yerel çalışıyorum."
    identity_questions = {
        "sen kimsin", "kimsin", "adın ne", "adin ne", "ismin ne", "hangi modelsin",
        "sen hangi modelsin", "kendini tanıt", "kendini tanit", "kendini tanıtır mısın",
        "deepseek misin", "sen deepseek misin",
    }
    greetings = {
        "naber": "İyiyim, teşekkürler. Sen nasılsın?",
        "nasılsın": "İyiyim, teşekkürler. Sen nasılsın?",
        "nasilsin": "İyiyim, teşekkürler. Sen nasılsın?",
        "merhaba": "Merhaba! Nasıl yardımcı olabilirim?",
        "selam": "Selam! Nasıl yardımcı olabilirim?",
    }
    stop_strings = ["\nKullanıcı:", "\nBilge:"]
    print(f"Yüklü model {model_id}. Çıkmak için :q yaz.")
    try:
        while True:
            prompt = input("Bilge > ").strip()
            if prompt == ":q":
                return
            if not prompt:
                continue
            normalized = " ".join(prompt.replace("İ", "i").casefold().split()).strip(" ?!.,")
            if normalized in identity_questions:
                answer = identity
            elif normalized in greetings:
                answer = greetings[normalized]
            else:
                dialogue = (
                    f"{identity} Türkçe, kısa ve doğrudan yanıt ver.\n\n"
                    "Kullanıcı: Bir dersin özetini nasıl çıkarırım?\n"
                    "Bilge: Ana fikri ve onu destekleyen üç noktayı yaz.\n"
                    f"Kullanıcı: {prompt}\nBilge:"
                )
                answer, _ = complete(dialogue, max_new_tokens=96, stop_strings=stop_strings)
                for marker in stop_strings:
                    answer = answer.partition(marker)[0].strip()
            print(answer, flush=True)
    except (EOFError, KeyboardInterrupt):
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=MODELS)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prefix-json", action="store_true", help="Prefill the JSON array for the Bilge base model.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="Allow downloading the official pinned model.")
    mode.add_argument("--dry-run", action="store_true", help="Validate inputs without loading weights.")
    mode.add_argument("--interactive", action="store_true", help="Open a local Bilge 9B conversation prompt.")
    args = parser.parse_args()
    if args.prefix_json and (args.task != "ate" or args.interactive):
        parser.error("--prefix-json requires the ate benchmark.")
    if args.interactive and args.task != "ate":
        parser.error("--interactive requires the ate task for Bilge 9B.")
    model_id, revision = MODELS[args.task]
    metadata = {"experiment": 57, "task": args.task, "model": model_id, "revision": revision}
    if args.dry_run:
        if args.task in {"ate", "baseline"}:
            data = {clip_id: len(entry["terms"]) for clip_id, entry in load_ate_clips().items()}
        elif args.task == "retrieval":
            data = run_retrieval(None)
        else:
            data = {"pairs": len(TRANSLATION_PAIRS), "directions": 2}
        print(json.dumps({**metadata, "status": "dry_run", "inputs": data}, ensure_ascii=True, indent=2))
        return

    import torch
    from huggingface_hub.constants import HF_HUB_CACHE

    if not torch.cuda.is_available():
        parser.error("CUDA is required to run this model.")
    print(f"Loading {model_id} on {torch.cuda.get_device_name(0)}", flush=True)
    path = model_snapshot(args.task, args.cache_dir or Path(HF_HUB_CACHE), download=args.download)
    if args.interactive:
        run_interactive(load_generator(path, qwen=False))
        return
    torch.cuda.reset_peak_memory_stats()
    if args.task == "retrieval":
        results = run_retrieval(path)
    else:
        qwen = args.task == "baseline"
        complete = load_generator(path, qwen=qwen)
        results = (
            run_translation(complete)
            if args.task == "translation"
            else run_ate(complete, baseline=qwen, prefix_json=args.prefix_json)
        )
    report = {
        **metadata, "gpu": torch.cuda.get_device_name(0),
        "precision": "bf16" if args.task == "retrieval" else "NF4",
        "peak_allocated_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "results": results,
    }
    suffix = f"{args.task}_prefilled" if args.prefix_json else args.task
    out = args.output or EXPERIMENTS / "outputs" / f"exp57_bilge_{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
