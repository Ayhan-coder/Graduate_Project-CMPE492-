![EduTerm AI](https://raw.githubusercontent.com/Ayhan-coder/Graduate_Project-CMPE492-/main/docs/assets/eduterm_banner.png)

# EduTerm AI — Project Wiki

**Three-Layer Evaluation of ASR, LLM Terminology Extraction, and Generative Video-Animation Systems (TR / EN Educational Speech)**

EduTerm AI maps technical terms and their prerequisites in Turkish and English lectures, combining speech recognition, language models, and educational knowledge graphs into an edge-deployable learning-path pipeline.

Developed as a Senior Capstone Graduation Project (**CMPE 492 — Spring 2026**) at **Boğaziçi University, Department of Computer Engineering**.

## 📖 Wiki Pages

| Page | Contents |
|---|---|
| [[Architecture]] | Three-layer pipeline, module map, coupling conventions |
| [[Getting Started]] | Environment setup, quick-start commands, 1-click launchers |
| [[Experiments and Benchmarks]] | Experiment kit layout, final ASR/LLM results, human study |
| [[HPC and SLURM]] | Cluster training/benchmark scripts, job submission conventions |
| [[Deliverables and Reports]] | Final submission PDFs, LaTeX sources, report build flow |
| [[Mobile Evaluation App]] | Android evaluation & studio shells, collector, phone gateway |
| [[Presentation and Demo]] | Defense deck, demo video assembly pipeline |

## 🎯 Headline Results

- **ASR:** Whisper Large-v3 achieved the lowest WER — **2.1% Turkish / 1.0% English** (95% CI, 10,000 bootstrap samples over seven reference lectures). Turbo ran 5.7× faster with an inconclusive WER difference (p = 0.438).
- **Term extraction:** **EduTerm 14B DPO** reached **47.55% term F1** and **95.83% answer faithfulness** (146 reference terms, 48 adversarial retrieval cases).
- **Human study:** In a blinded study with **49 participants**, **80.8%** of decisive votes favored the DPO-trained tutor in the main Turkish cohort.
- **Reliability:** Input screening blocked **97.92%** of multi-turn attacks and cut cloud GPU use by **63.96%**.
- **Learning paths:** 33 prerequisite graphs; 118 terms identified and 19 missing prerequisites flagged in 8.4 minutes on an NVIDIA A40.

## 👤 Author & Acknowledgments

**Author:** Ali Ayhan Günder (Boğaziçi University, Computer Engineering)  
**Advisor:** Prof. Dr. Fatih Alagöz (Boğaziçi University, Computer Engineering)  
**Compute & Support:** Boğaziçi University HPC and SSB / TÜBİTAK BİLGEM EVREN AI platform. Domain feedback from Berat Enes Dadak, Efe Batur Giritli, and Yekta Said Can (Tatilsepeti R&D Center) is acknowledged in the final report.