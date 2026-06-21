# 🚀 FIRST TEAM MEETING GUIDE — AfriVoices ASR Hackathon

> **Date:** June 21–22, 2026 (end of Week 1)  
> **Time Remaining:** ~23 days until July 15 deadline  
> **Goal:** Align team, assign roles, launch first experiment by end of meeting

---

## 📋 MEETING AGENDA (90 minutes)

| Time | Topic | Duration | Owner |
|------|-------|----------|-------|
| 0:00 | **Icebreaker + Intros** | 5 min | Lead |
| 0:05 | **Competition Briefing** | 10 min | Lead |
| 0:15 | **Strengths & Skills Mapping** | 10 min | All |
| 0:25 | **Strategy Discussion** | 15 min | All |
| 0:40 | **Role Assignment** | 10 min | Lead |
| 0:50 | **Week-by-Week Sprint Plan** | 10 min | Lead |
| 1:00 | **Infrastructure Setup** | 10 min | All (live) |
| 1:10 | **Action Items + Deadlines** | 10 min | Lead |
| 1:20 | **Q&A + Risk Discussion** | 10 min | All |

---

## SECTION 1: COMPETITION BRIEFING (10 min)

### What We're Building
> A single ASR model for 6 East African languages that runs offline on a Raspberry Pi / Android phone with no internet.

### The Constraints
- Model < 1 billion parameters
- RAM ≤ 8GB on device
- CPU-only inference
- Real-Time Factor ≤ 2.0 (transcribe 10s audio in ≤20s)
- 100% offline

### The Deliverables (5 items)
1. `submission.tsv` — transcripts for all test audio
2. Public GitHub repo — clean, documented code
3. Blog post / workshop paper (PDF) — explain approach
4. `hardware_report.tsv` — RTF validation for all files
5. HuggingFace model checkpoint

### The Timeline
```
Week 1 (Jun 15-22): Dataset EDA, setup            ← WE ARE HERE
Week 2 (Jun 23-29): First model, first submission
Week 3 (Jun 30-Jul 6): Improve, optimize
Week 4 (Jul 7-14): Edge deploy, blog, final push
Jul 15: DEADLINE
```

### The Competition
- Open to all Kaggle — expect strong ML teams
- Key competitor: Joykan (using Whisper-small + CTranslate2)
- Our edge: We can do MORE — better data aug, curriculum learning, LM fusion, LoRA

### Key Numbers to Remember
- Total dataset: ~6,000 hours
- Swahili: 2,979 hrs (largest) — our anchor language
- Kalenjin: 521 hrs (hardest) — differentiator language
- Whisper-small: 244M params (well under 1B)
- Whisper-medium: 769M params (still under 1B!)
- Target WER: <15% Swahili, <25% others, <20% overall

---

## SECTION 2: STRENGTHS & SKILLS MAPPING (10 min)

### Go around — each team member answer:

1. **Name + Background**
2. **ML/Audio experience:** Have you worked with speech data? Transformers? PyTorch?
3. **Languages spoken:** Do you speak any East African languages? (Swahili, Somali, Kikuyu, Kalenjin, Dholuo, etc.)
4. **Engineering strengths:** Python? Model training? Inference optimization? Writing?
5. **Hardware access:** Do you have a GPU? Raspberry Pi? Android phone?
6. **Time availability:** How many hours/week can you commit for the next 3 weeks?
7. **What excites you most about this hackathon?**

### Fill This Matrix During Meeting:

| Name | ML Exp | Audio Exp | East African Lang? | GPU? | Edge HW? | Writing? | Hrs/Week |
|------|:------:|:---------:|:-------------------:|:----:|:--------:|:--------:|:--------:|
| | | | | | | | |
| | | | | | | | |
| | | | | | | | |
| | | | | | | | |
| | | | | | | | |

---

## SECTION 3: STRATEGY DISCUSSION (15 min)

### Present these options, team votes/reaches consensus:

#### A. Model Choice
- [ ] **Whisper-small only** (safe, fast, everyone does this)
- [ ] **Whisper-medium LoRA** (better accuracy, needs testing for RTF)
- [ ] **Both small + medium, ensemble** (best but doubles work)
- [ ] **Also try MMS / XLS-R** (different architecture, more complex)

**Recommendation:** Start with Whisper-small as baseline. Run one Whisper-medium LoRA experiment in parallel. Choose best RTF-compliant model.

#### B. Training Strategy
- [ ] **All languages at once** (simple, but may hurt low-resource)
- [ ] **Curriculum learning** (phased, better for low-resource)
- [ ] **Per-language fine-tune + adapter fusion** (most complex)

**Recommendation:** Curriculum learning — Swahili → +Somali → +Kikuyu/Dholuo → +Kalenjin/6th

#### C. Data Augmentation
- [ ] **None** (simple baseline first)
- [ ] **SpecAugment only** (quick win)
- [ ] **Full augmentation** (SpecAugment + speed + noise + RIR)

**Recommendation:** SpecAugment from the start. Add speed perturbation in Week 2. Add noise/RIR in Week 3 if time permits.

#### D. Additional Techniques (pick 2-3)
- [ ] Language token optimization
- [ ] N-gram LM shallow fusion
- [ ] Pseudo-labeling
- [ ] Knowledge distillation
- [ ] Ensemble
- [ ] Conformer encoder
- [ ] Custom decoder

**Recommendation:** (1) Language token search (quick), (2) N-gram LM fusion (Week 3), (3) Pseudo-labeling if time permits

#### E. Edge Deployment
- [ ] CTranslate2 + faster-whisper ✅ (everyone does this)
- [ ] Also test ONNX Runtime
- [ ] Also test whisper.cpp

**Recommendation:** CTranslate2 is battle-tested. Also test ONNX for comparison in blog post.

---

## SECTION 4: ROLE ASSIGNMENT (10 min)

### Team Structure (adapt to your team size)

| Role | Responsibility | Skills Needed | Person |
|------|---------------|---------------|--------|
| **🧭 Project Lead** | Coordinate, track progress, Kaggle submissions, timeline | Organized, knows ML pipeline | |
| **🔬 ML Engineer #1** | Model training, hyperparameter tuning, WER optimization | PyTorch, Transformers, ASR | |
| **🔬 ML Engineer #2** | Data preprocessing, augmentation, dataset management | Data engineering, audio processing | |
| **⚡ Edge Engineer** | CTranslate2 conversion, RTF optimization, hardware testing | C++, ONNX, embedded systems | |
| **📝 Writer/Researcher** | Blog post, documentation, README, literature review | Technical writing, LaTeX | |
| **🗣️ Language Expert** | Transcript quality check, qualitative analysis, dialect coverage | Native speaker of target language | |

### If Small Team (2-3 people):
- Everyone wears multiple hats
- **Person A:** ML training + edge (most critical)
- **Person B:** Data + augmentation + writing
- **Person C (if available):** Language expertise + evaluation

---

## SECTION 5: WEEK-BY-WEEK SPRINT PLAN (10 min)

### WEEK 2 (Jun 23-29): BASELINE + FIRST SUBMISSION
```
Mon-Tue: Dataset download, EDA, preprocessing scripts
Wed:     Whisper-small baseline on Swahili only
Thu:     Whisper-small multilingual baseline (all languages)
Fri:     Add SpecAugment, retrain
Sat:     Evaluate, generate first submission.tsv
Sun:     Submit to Kaggle leaderboard, review results
```
**Milestone:** First leaderboard submission with WER <40%  
**Risk:** Dataset access issues — set up Kaggle notebook early

### WEEK 3 (Jun 30 - Jul 6): IMPROVE & OPTIMIZE
```
Mon:     Curriculum learning experiment
Tue:     Language token search, optimize per-language
Wed:     Whisper-medium LoRA experiment
Thu:     Data augmentation expansion (speed perturbation, noise)
Fri:     N-gram LM training + shallow fusion integration
Sat:     Run best model on test set, submit
Sun:     Pseudo-labeling pipeline (if decided)
```
**Milestone:** WER <20% overall, leaderboard top-10  
**Risk:** Whisper-medium RTF exceeds 2.0 — test early in week

### WEEK 4 (Jul 7-14): EDGE + FINAL PUSH
```
Mon-Tue: CTranslate2 conversion, edge benchmark on Raspberry Pi
Wed:     Hardware report generation, RTF validation
Thu:     Blog post writing, GitHub repo cleanup
Fri:     Final model training with all improvements
Sat:     Generate all 5 submission deliverables
Sun:     Review everything, upload to HuggingFace, FINAL SUBMIT
```
**Milestone:** All 5 deliverables complete, RTF ≤ 2.0 for every file  
**Deadline:** July 15, 2026

---

## SECTION 6: INFRASTRUCTURE SETUP (10 min — DO LIVE)

### Right Now, In This Meeting:

1. **Create GitHub Organization/Repo**
   ```bash
   # One person shares screen, team decides name
   git init afrivoices-asr
   ```
   - Repo name: `afrivoices-east-africa-asr`
   - License: Apache 2.0
   - Add all team members as collaborators

2. **Set Up Kaggle**
   - Everyone creates/checks Kaggle account
   - Accept competition rules: https://www.kaggle.com/competitions/afri-voices-east-africa-asr-hackathon
   - Download dataset (may need phone verification)
   - Create shared Kaggle notebook

3. **Set Up HuggingFace**
   - Create HF organization or use personal accounts
   - Where model checkpoints will be uploaded

4. **Communication Channel**
   - WhatsApp / Discord / Slack / Telegram group
   - Create shared Google Drive folder
   - Create shared Notion/Google Doc for experiment tracking

5. **Python Environment**
   ```bash
   conda create -n afrivoices python=3.10
   conda activate afrivoices
   pip install -r requirements.txt
   ```

---

## SECTION 7: ACTION ITEMS + DEADLINES (10 min)

### By End of This Meeting (Today):
- [ ] Everyone joined GitHub repo
- [ ] Everyone accepted Kaggle competition
- [ ] Communication channel created
- [ ] Shared drive/folder created

### By Tomorrow (Jun 22):
- [ ] Dataset downloaded and explored (Person B)
- [ ] Baseline EDA notebook pushed to repo (Person B)
- [ ] Training environment ready on Kaggle (Person A)
- [ ] requirements.txt verified working (all)

### By Wednesday (Jun 25):
- [ ] Whisper-small Swahili baseline trained (Person A)
- [ ] WER evaluation script working (Person A)
- [ ] Data preprocessing pipeline ready (Person B)

### By Friday (Jun 27):
- [ ] Multilingual baseline trained (Person A)
- [ ] SpecAugment added (Person A)
- [ ] First WER numbers on all languages (all)

### By Sunday (Jun 29):
- [ ] **FIRST SUBMISSION TO KAGGLE** 🎯
- [ ] Initial leaderboard position known
- [ ] Week 3 plan adjusted based on results

---

## SECTION 8: RISK REGISTER

| Risk | Probability | Impact | Mitigation |
|------|:-----------:|:------:|------------|
| Dataset access delayed | Medium | High | Start with public Swahili datasets as fallback |
| Kaggle T4 GPU unavailable | Medium | Medium | Google Colab T4 as backup, use LoRA to reduce compute |
| Whisper-medium RTF > 2.0 | Medium | Medium | Stick with small + LM fusion as backup |
| Team member drops out | Low | High | Cross-train, document everything, bus factor ≥ 2 |
| Low-resource language WER >50% | High | Low | Acceptable — blog about it as research finding |
| Submission format errors | Low | High | Validate with test script, submit early |
| Internet/power issues (Africa) | Medium | Medium | Download dataset locally, use offline tools |

---

## SECTION 9: GOLDEN RULES FOR WINNING

1. **SUBMIT EARLY AND OFTEN** — Kaggle allows multiple submissions. First submission by June 29, then improve weekly.
2. **TRACK EVERY EXPERIMENT** — WER, RTF, training time, hyperparameters. No experiment untracked.
3. **DIVIDE AND CONQUER** — Don't have 2 people doing the same thing. Clear ownership.
4. **BLOG AS YOU GO** — Don't leave the blog post for the last day. Write sections weekly.
5. **TEST EDGE EARLY** — Don't discover RTF failures on July 14. Test on CPU by July 8.
6. **LEVERAGE EACH PERSON'S UNIQUE STRENGTH** — Native speaker? Use them for quality checking. Good writer? Blog post lead.
7. **COMPETITOR ANALYSIS** — Check Kaggle leaderboard daily. Read other teams' public notebooks.
8. **HAVE FUN + LEARN** — Even top-10 at a Kaggle hackathon is great for your resume.

---

## 📎 APPENDIX: Talking Points for Each Agenda Item

### For the Competition Briefing:
- "This is about building speech recognition that works without internet in East Africa"
- "If we win, our model could be deployed on phones in rural Kenya, Tanzania, Somalia"
- "The edge constraint means our model must be lightweight — it's a feature, not a bug"

### For Strategy Discussion:
- "Everyone will use Whisper-small. How do we go beyond?"
- "The real differentiator is how well we handle Kalenjin and the 6th language"
- "We don't need to do ALL techniques. Pick 2-3 that compound well together"

### For Role Assignment:
- "We need at least one person who can train models on Kaggle GPU"
- "We need someone obsessed with making the model fast on CPU"
- "We need someone who cares about the story we're telling in the blog post"

### For Closing:
- "23 days. It's tight but doable. Let's make East African languages heard."
- "First submission in 7 days. Let's go! 🚀"

---
