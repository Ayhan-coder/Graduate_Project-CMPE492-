# EduTerm AI — Simple 5-Minute Demo & Results Script (CMPE 492)

- **Word Count:** ~445 words (designed for a calm, slow speaking pace of ~105–115 words/min → **~4 minutes 15 seconds**)
- **Virtual Voiceover Practice Track:** `presentation/eduterm_demo_voiceover_5min.mp3` (`en-US-GuyNeural`, slow pace `-10%`)
- **Tip:** Pause for 1–2 seconds whenever you switch tabs or click a button.

---

## Scene-by-Scene Simple Script

### [0:00 – 0:35] Intro & Problem
**[SCREEN: Top of the Portrait A0 Poster (`EduTerm AI — Boğaziçi University CMPE 492`)]**

> Hello everyone. I am Ali Ayhan Günder from Boğaziçi University Computer Engineering. Today I will present my graduation project, **EduTerm AI**, advised by Professor Fatih Alagöz.
>
> One-to-one tutoring helps students learn much faster, but we cannot give every student a private human tutor. When students watch university lecture videos in Turkish or English, they hear many hard technical terms. They have to stop the video and search online.
>
> EduTerm AI solves this with three layers: speech-to-text, an AI tutor with concept graphs, and short explainer videos.

---

### [0:35 – 1:30] Live App Demo — Speech, Terms & Explanations
**[SCREEN: Open EduTerm AI Local Studio (`run_gui.bat`). Play a short clip -> show transcript -> click a technical term -> briefly show the Dual-Model ASR Gold Studio tab.]**

> Let me show you the EduTerm AI app running locally on my 8-gigabyte RTX 5060 laptop.
>
> First, we load a lecture video. Layer 1 converts the speech into text in 30-second windows using Whisper. We also built a Dual-Model Audit Studio. It runs two Whisper models side by side and marks every word where they disagree, so a human can easily check and fix mistakes.
>
> Next, Layer 2 finds the key technical terms and links them to the exact second in the video. When a student clicks any term, the app shows a simple B1-level explanation, checked against our domain glossaries using Hybrid Search.

---

### [1:30 – 2:30] Live App Demo — Prerequisite Graph, Socratic Tutor & Video
**[SCREEN: Open Prerequisite Graph -> open Socratic Chat -> send a direct homework request and show hint reply -> click "Teach Where I am Stuck" to play a Manim video.]**

> EduTerm also builds a Prerequisite Graph. It shows which basic concepts a student should learn first. Across 33 lectures, it found 118 key terms and detected 19 missing prerequisites.
>
> Here is our Socratic AI Tutor. Students can ask questions at B1, B2, or C1 level. If a student tries to cheat and asks for the direct exam answer or full homework code, our safety filter catches it. Instead of giving the answer, the tutor gives a helpful hint.
>
> Finally, if the student is still stuck, they click "Teach Where I am Stuck." Layer 3 writes safe Python code, adds voice, and creates a short animated video right inside the app.

---

### [2:30 – 3:40] Main Experiment Results
**[SCREEN: Switch to the Portrait A0 Poster. Point to: Speech Recognition -> Term Extraction -> Tutor Reliability.]**

> Now let's look at our main test results on Boğaziçi HPC and the National EVREN platform.
>
> For speech-to-text, Whisper Large-v3 gave the best accuracy: 2.1 percent error in Turkish and 1.0 percent in English. Whisper Turbo was 5.7 times faster with almost the same accuracy.
>
> For term extraction and accuracy, our DPO-trained model, EduTerm-14B, reached 95.8 percent answer faithfulness—beating a 33-billion model while using half the GPU memory. We also tested new Turkish models: TÜBİTAK Bilge-27B scored 91.7 percent faithfulness and 100 percent on Turkish-English academic translation, while Kumru-2B beat Bilge-9B base.
>
> For safety, our 7B plus 14B system blocked 97.9 percent of cheating attacks and saved 64 percent cloud GPU time. Even better, our new mmBERT filter achieved 96.3 percent F1 with zero false alarms in just 12.6 milliseconds—13.5 times faster than the 7B filter.

---

### [3:40 – 4:25] Human Study, Edge Laptop & Closing
**[SCREEN: Zoom to the bottom "80.8% — Blinded Study / 49 Participants" banner -> zoom out to full poster.]**

> Most importantly, we tested EduTerm AI with 49 real people in a blind study. Participants rated explanation clarity 4.15 out of 5, and scored 72.6 percent on the quiz. In our main Turkish group, 80.8 percent of votes—42 to 10—preferred our DPO Socratic tutor over the baseline.
>
> Everything also works on a normal 8-gigabyte laptop GPU, reaching 51 percent term F1 and rendering all five test videos cleanly.
>
> EduTerm AI makes bilingual lectures easier, safer, and more interactive. Thank you for listening.
