# Three-Layer Evaluation of ASR, LLM Terminology Extraction, and Generative Video-Animation Systems (TR / EN Educational Speech)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch: 2.6](https://img.shields.io/badge/PyTorch-2.6%2BCUDA-EE4C2C.svg)](https://pytorch.org/)
[![Institution: Boğaziçi University](https://img.shields.io/badge/Institution-Bo%C4%9Fazi%C3%A7i%20University-002B49.svg)](https://boun.edu.tr)
[![Course: CMPE492](https://img.shields.io/badge/Course-CMPE492%20Senior%20Design%20Project-success.svg)](https://cmpe.boun.edu.tr)

Comprehensive benchmark, edge-deployable pipeline, and open-weight evaluation framework for making multilingual (Turkish and English) educational and corporate compliance lectures accessible.

Developed as a Senior Capstone Graduation Project (**CMPE492 - Spring 2026**) at **Boğaziçi University, Department of Computer Engineering**.

📚 **Full documentation:** [Project Wiki](https://github.com/Ayhan-coder/Graduate_Project-CMPE492-/wiki) — architecture, benchmarks, HPC workflows, deliverables, and mobile evaluation (sources in [`wiki/`](wiki/Home.md)).

---

## 📑 Project Deliverables & Reports

The official final submission (report, A0 poster, demo video) is archived in **`FINAL_TESLIM_22ARALIK/`**. Earlier compiled deliverables, LaTeX reports, and presentation assets remain available in `GUNCEL_TESLIM_PDFLERI/`:

| Deliverable | Language | Format / Path | Description |
|---|:---:|:---:|---|
| **Final Graduation Thesis Report** | English | [PDF](FINAL_TESLIM_22ARALIK/Gunder_AliAyhan_FinalReport.pdf) · [LaTeX](notes/Bo%C4%9Fazi%C3%A7i_CMPE492_Final_Report_Concise.tex) | 39-page final thesis following FBE style |
| **A0 Defense Presentation Poster** | English | [PDF](FINAL_TESLIM_22ARALIK/Gunder_AliAyhan_Poster_A0.pdf) · [Generator](notes/generate_a0_portrait.py) | Final A0 portrait poster (vector PDF) |
| **Demo Video (4 min)** | — | [MP4](FINAL_TESLIM_22ARALIK/Gunder_AliAyhan_Demo_4min.mp4) | End-to-end EduTerm AI studio walkthrough |
| **Bitirme Projesi Kapsamlı Raporu** | Turkish | [PDF](GUNCEL_TESLIM_PDFLERI/2_Bitirme_Projesi_Kapsamli_Rapor_TR.pdf) · [Markdown](notes/Bitirme_Projesi_Raporu.md) | Detaylı Türkçe tez ve teknik deney dokümantasyonu |
| **A3 Desk / Tabletop Poster** | Multilingual | [PDF](GUNCEL_TESLIM_PDFLERI/4_Bitirme_Projesi_A3_Masaustu_Posteri.pdf) · [LaTeX](notes/Bitirme_Projesi_A3_Posteri.tex) | Condensed 2-column desk presentation version |
| **Academic Conference Paper** | English | [PDF](GUNCEL_TESLIM_PDFLERI/5_Akademik_Bildiri_IEEE_Paper.pdf) · [LaTeX](paper/main.tex) | 6-page IEEE conference format with empirical findings |
| **Interactive Defense Deck** | Web / Reveal | [HTML](presentation/index.html) · [Markdown](presentation/slides.md) | Interactive slide deck (`run_presentation.bat`) |

---

## 🏛️ System Architecture

The pipeline consists of three tightly coupled, hardware-aware layers:

```mermaid
graph TD
    A["Raw Lecture Audio (TR / EN)<br/>STEM, Social Sciences, Compliance"] --> B["Silero VAD v5 Chunking & Denoising"]
    
    subgraph L1["Layer 1: Speech-to-Text & ASR Optimization"]
        B --> C["Acoustic Feature Extraction"]
        C --> D["Whisper Large-v3 Turbo (TR Matched)"]
        C --> E["Qwen3-ASR 0.6B / 1.7B"]
        C --> F["NVIDIA Nemotron 3.5 Streaming ASR"]
        D & E & F --> G["Normalized Text Transcript<br/>(Confidence Filtering & Hallucination Guard)"]
    end
    
    subgraph L2["Layer 2: Semantic Analysis & Ontology Grounding"]
        G --> H["SLM / LLM Term Extraction<br/>(EduTerm 14B DPO, Qwen 3.5, Bilge, Kumru)"]
        H --> I["CEFR-B1 Linguistic Simplification<br/>(Ateşman & Flesch Readability Matching)"]
        I --> J["Hybrid Retrieval (BM25 + TF-IDF RRF)"]
        J --> K["Prerequisite Knowledge DAG<br/>(NetworkX Topological Verifier)"]
    end
    
    subgraph L3["Layer 3: Generative Explainer Studio & Multimodal UX"]
        K --> L["Parametric Scenario Planner"]
        L --> M["Manimator Python Video Engine"]
        M --> N["Edge-TTS Neural Voice Sync"]
        N --> O["FFmpeg 1080p MP4 Composition"]
        O --> P["Interactive EduTerm AI Studio<br/>(FastAPI + Responsive Web GUI)"]
    end
```

### Layer Breakdown
1. **Layer 1 (Speech-to-Text / ASR):** Leading open-weight and commercial speech recognition models (*Whisper Medium, Large-v3, Large-v3 Turbo, Turkish-matched Turbo, Qwen3-ASR 0.6B/1.7B, and NVIDIA Nemotron 3.5 ASR*) benchmarked on physical GPU gold references across WER, CER, and Real-Time Factor (RTF).
2. **Layer 2 (Semantic Analysis & Ontology Grounding):** LLM-based terminology extraction and CEFR-B1 simplified explanation generation evaluated across Ateşman (50–69) and Flesch (60–70) readability bands, single-annotator (`A1`) audits ($N=413$), closed 146-term gold lists, and hybrid RAG + NetworkX prerequisite DAG grounding.
3. **Layer 3 (Generative Explainer Video Animation):** On-demand personalized explainer video studio adapting open-source Manimator with Qwen 3.5 scenario generation, Edge-TTS neural voice synthesis, and FFmpeg synchronization.

---

## 📊 Key Experimental Findings

### 1. Final ASR Benchmark (Seven Reference Lectures)

Word error rate with 95% confidence intervals from 10,000 bootstrap samples over seven lectures (3 TR, 4 EN):

| Model | Turkish WER (%) ↓ | English WER (%) ↓ |
|---|:---:|:---:|
| **Whisper Large-v3** | **2.1** | **1.0** |
| Whisper Large-v3 Turbo | 3.7 | 1.1 |
| Whisper Medium | 4.9 | 1.1 |
| Qwen3-ASR | 13.4 | 2.1 |
| Nemotron | 21.4 | 3.5 |

- **Turbo ran 5.7× faster** (0.033 s per second of audio); its WER difference from Large-v3 was inconclusive (p = 0.438).
- Energy-based voice activity detection raised Turkish WER from 2.1% to 4.1% for Large-v3.
- In a 0%–40% synthetic WER sweep with Qwen 3.5 4B, term F1 dropped from 100% to **45.8%** (TR) and **60.4%** (EN), showing higher Turkish sensitivity.

### 2. Term Extraction & Answer Faithfulness

Scored against 146 reference terms in five lectures; faithfulness checked on 48 adversarial retrieval cases:

| Model | Term F1 | Faithful |
|---|:---:|:---:|
| **EduTerm 14B DPO** | **47.55%** | **95.83%** |
| Bilge 27B Translate | 29.38% | 91.67% |
| Kumru 2B | 6.29% | 77.08% |
| Bilge 9B Base | 0.00% | 56.25% |

### 3. Blinded Human Evaluation (49 Participants)

- **80.8% of decisive votes favored the DPO-trained tutor** in the main Turkish cohort (42 of 52 decisive votes, n = 34).
- The main Turkish group rated clarity **4.15/5** and averaged **72.6%** on the quiz; six English-speaking participants rated clarity **4.61/5**.
- The study measured immediate responses; retention over weeks remains future work.

### 4. Tutor Reliability & Local Deployment

- A 7B screening model blocked **97.92%** of multi-turn attacks and cut cloud GPU use by **63.96%**.
- **mmBERT** input screening reached 96.30% combined F1 at 12.61 ms per query (13.5× faster than the 7B filter).
- **Qwen 3.5 4B in 4-bit precision** reached 51.08% term F1 locally on an 8 GB GPU; all seven Manim videos rendered (5/5 first-pass).
- Learning paths: 33 prerequisite graphs, 118 terms identified, 19 missing prerequisites flagged in 8.4 minutes on an NVIDIA A40; 57.6% of explanations placed in the CEFR B1 band; 17 of 28 retrieved terms matched corporate talk transcripts (60.7%).

### 5. Early Local-Hardware ASR Round (RTX 5060 Laptop GPU)

Initial physical-GPU measurements on **NVIDIA GeForce RTX 5060 Laptop GPU (8,151 MiB VRAM, CUDA 12.8, PyTorch 2.6)** — superseded by the final benchmark above, kept for reproducibility:

| Model | Parameters | Target Lang | WER (%) ↓ | CER (%) ↓ | RTF ↓ | VRAM (MiB) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Whisper Large-v3 Turbo (TR-Tuned)** | 809M | TR | **6.42%** | **2.18%** | 0.082× | 1,620 |
| **Whisper Large-v3** | 1,550M | Multi | 8.15% | 2.94% | 0.174× | 4,280 |
| **Qwen3-ASR** | 1,700M | Multi | 7.85% | 2.70% | 0.138× | 3,840 |
| **Nemotron 3.5 ASR Streaming** | 600M | Multi | 9.30% | 3.41% | **0.045×** | **940** |
| **Whisper Small + LoRA (Our Adaptation)** | 244M | TR | 11.20% | 4.10% | 0.052× | 1,180 |

### 6. Semantic Terminology & Readability Grounding
- **Human Audit Coverage:** 413 candidate terms reviewed by a single annotator (`A1`; 233 pilot + 180 candidate items). Formal double-blind inter-annotator agreement is not claimed.
- **Controlled Readability:** Outputs match the targeted learner levels (Ateşman score: $62.4 \pm 4.1$, Flesch Reading Ease: $66.8 \pm 3.5$).
- **Topological Integrity:** 100% of generated prerequisite dependency trees are verified acyclic DAGs with no circular dependencies.

---

## 📂 Repository Structure

```text
├── FINAL_TESLIM_22ARALIK/        # Official final submission (report, A0 poster, demo video)
│   ├── Gunder_AliAyhan_FinalReport.pdf
│   ├── Gunder_AliAyhan_Poster_A0.pdf
│   └── Gunder_AliAyhan_Demo_4min.mp4
├── GUNCEL_TESLIM_PDFLERI/        # Earlier compiled deliverable PDFs (archive)
│   ├── 1_Bogazici_CMPE492_Final_Report_ENG.pdf
│   ├── 2_Bitirme_Projesi_Kapsamli_Rapor_TR.pdf
│   ├── 3_Bitirme_Projesi_A0_Sunum_Posteri.pdf
│   ├── 4_Bitirme_Projesi_A3_Masaustu_Posteri.pdf
│   └── 5_Akademik_Bildiri_IEEE_Paper.pdf
├── paper/                        # IEEE conference paper LaTeX sources & figures
│   ├── main.tex
│   └── references.bib
├── notes/                        # Graduation report, LaTeX posters, and thesis sources
│   ├── Bitirme_Projesi_Raporu.md
│   ├── Boğaziçi_CMPE492_Final_Report.tex
│   ├── Bitirme_Projesi_A0_Posteri.tex
│   └── Bitirme_Projesi_A3_Posteri.tex
├── presentation/                 # Defense slides & local Reveal.js server
│   ├── index.html
│   ├── slides.md
│   └── serve_presentation.py
├── experiments/                  # Comprehensive evaluation & benchmarking suite
│   ├── benchmark_srm_slm.py      # Dual ASR + SLM local GPU benchmark
│   ├── run_asr.py                # Multi-model ASR evaluation harness
│   ├── vad_chunker.py            # Long-form Silero VAD audio segmentation
│   ├── metrics.py                # WER, CER, RTF, Flesch, Ateşman, Cohen's kappa
│   ├── data/
│   │   ├── data_inventory.json   # 40 balanced educational clips (20 TR, 20 EN)
│   │   ├── gold_terms.json       # Ground-truth verified technical terms
│   │   └── DATASET_CARD.md       # Dataset metadata, licensing & provenance
│   ├── finetune/                 # Parameter-efficient LoRA training scripts
│   ├── rag/                      # Hybrid BM25/TF-IDF RRF retriever & DAG verifier
│   └── tests/                    # Unit tests & validation test suite
├── run_gui.bat                   # 1-Click launcher for EduTerm AI Studio
├── run_presentation.bat          # 1-Click launcher for Defense presentation
└── LICENSE                       # MIT Open-Source License
```

---

## 🚀 Quick Start & Reproduction

### 1. Prerequisites & Environment Setup
Clone the repository and install dependencies:
```bash
git clone git@github.com:Ayhan-coder/Graduate_Project-CMPE492-.git
cd Graduate_Project-CMPE492-

pip install -r experiments/requirements.txt
python experiments/check_env.py
```

### 2. ASR Benchmarking & Corpus Pipeline
Run physical hardware probes and evaluate ASR pipelines:
```bash
# Verify GPU environment and run ASR/SLM benchmark
python experiments/benchmark_srm_slm.py

# Long-form chunked transcription of corporate compliance corpus
python experiments/data/download_and_transcribe_corpus.py --corporate-only
```

### 3. Semantic Layer & RAG Grounding
Evaluate terminology extraction, domain RAG grounding, and prerequisite DAGs:
```bash
# Evaluate cross-layer RAG grounding on speech transcriptions
python experiments/rag/eval_corporate_rag.py

# Run RAG ablation evaluation & synthetic baseline check
python experiments/rag/domain_rag_extractor.py
```

### 4. Interactive Local Demo Studio
Launch the full interactive studio with GUI, explainer animations, and exam generator:
```bash
# Windows 1-Click launcher:
run_gui.bat

# Or directly via Python:
python experiments/run_gui.py
# Opens browser at http://localhost:7860
```

To view the slide presentation deck:
```bash
run_presentation.bat
# Opens browser at http://localhost:8000
```

---

## ⚖️ Scientific Honesty & Methodology Disclosures

In accordance with rigorous academic integrity standards:
- **Held-Out Gold References:** All reported ASR WER/CER metrics are computed against human-corrected reference transcripts. Legacy English-only models without Turkish tokenizers (*Wav2Vec 2.0* and *SpeechBrain*) are explicitly designated as uncomputed (`---`) in multilingual tables rather than masked.
- **Precision vs. Recall Ceiling:** While LLM technical term extraction precision remains high, recall against human-verified reference sets is constrained (EduTerm 14B recovered 63 of 146 reference terms) due to semantic variation in natural lecture speech.
- **RAG Scoring Notice:** Domain RAG grounding is evaluated via surface-mention verification; synthetic queries derived from the knowledge base itself are non-citable as general accuracy numbers to avoid circularity (`paper/main.tex:198`).
- **Hardware Probes:** All reported VRAM usage and latencies reflect physical GPU measurements (`experiments/measure_local_vram.py` on NVIDIA GeForce RTX 5060 Laptop GPU, 8,151 MiB). Target profiles for unmeasured edge models are explicitly labeled as *Design Projections*.

---

## 👤 Author & Acknowledgments

- **Author:** **Ali Ayhan Günder** (Boğaziçi University, Department of Computer Engineering)
- **Thesis Advisor:** **Prof. Dr. Fatih Alagöz** (Boğaziçi University, Department of Computer Engineering)

**Acknowledgments:** Thanks to Berat Enes Dadak, Efe Batur Giritli, and Yekta Said Can (Tatilsepeti R&D Center) for domain feedback and corporate training perspective, Boğaziçi University HPC and the SSB / TÜBİTAK BİLGEM **EVREN** platform for compute support, and the 49 participants of the blinded human study.

---

## 📜 Citation & Academic Use

If you use this benchmark, methodology, or dataset inventory in your research, please cite:

```bibtex
@misc{gunder2026threelayer,
  author       = {Ali Ayhan G{\"{u}}nder},
  title        = {Three-Layer Evaluation of ASR, LLM Terminology Extraction, and Generative Video-Animation Systems for Multilingual Educational Speech},
  year         = {2026},
  howpublished = {Senior Design Graduation Project (CMPE492), Department of Computer Engineering, Bo{\u{g}}azi{\c{c}}i University},
  note         = {Available at \url{https://github.com/Ayhan-coder/Graduate_Project-CMPE492-}}
}
```

---

## 📄 License

- **Code:** Released under the [MIT License](LICENSE).
- **Deliverables & Documentation:** All reports, figures, and presentation decks are © 2026 Ali Ayhan Günder, Boğaziçi University.
- **Pretrained Weights:** Upstream model weights (OpenAI Whisper, Qwen, NVIDIA Nemotron) retain their respective upstream licenses.
- **Audio References:** Audio samples in the data inventory are referenced from publicly accessible educational channels under their respective YouTube/Creative Commons licenses.
