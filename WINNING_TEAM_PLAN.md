# 🏆 WINNING PLAN — AfriVoices East Africa ASR Hackathon

> **Team Size:** 5-6 people + 1 AI assistant  
> **Prize:** $1,000 USD  
> **Deadline:** July 15, 2026 (23 days remaining)  
> **Platform:** Kaggle (free T4 GPUs)  
> **Goal:** #1 on leaderboard. Not top-10. WIN.

---

## 👥 TEAM STRUCTURE & ROLE ASSIGNMENT

### The Roster

| # | Role | Person | Primary Responsibility | Secondary |
|---|------|--------|----------------------|-----------|
| 1 | **ML Lead** | ML Engineer #1 | Model training, LoRA, hyperparameters | Evaluation pipeline |
| 2 | **ML Engineer** | ML Engineer #2 | Data preprocessing, augmentation | Second model variant |
| 3 | **AI + Python Lead** | YOU | Pipeline integration, inference, edge conversion | Experiment design, code review |
| 4 | **AI Assistant** | Claude (me) | Debugging, research, documentation, code review, meeting notes, experiment tracking | 24/7 on-call pair programmer |
| 5 | **Project Lead** | Non-tech leader | Submission management, blog post, GitHub, timeline, communication | Morale, snacks |
| 6 | **Senior Dev** | Laravel veteran | Blog post website, GitHub polish, hardware report formatting | API layer if needed |

### Why This Works

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│   ML #1 + ML #2 = TWO PARALLEL MODEL TRACKS            │
│   ┌──────────────┐    ┌──────────────┐                 │
│   │ Track A:     │    │ Track B:     │                 │
│   │ Whisper-med  │    │ Whisper-sml  │                 │
│   │ LoRA (769M)  │    │ Full FT (244M│                 │
│   │ Best WER     │    │ Best RTF     │                 │
│   └──────┬───────┘    └──────┬───────┘                 │
│          │                   │                          │
│          └────────┬──────────┘                          │
│                   ▼                                     │
│          YOU: Pick winner, ensemble,                    │
│          edge-optimize, submit                          │
│                                                         │
│   CLAUDE (me): Continuous code review,                  │
│   bug catching (Tony's 10 PEFT bugs!),                  │
│   experiment tracking, research, docs                   │
│                                                         │
│   LEADER: Blog post, GitHub, submission,                │
│   timeline enforcement, keeps everyone fed              │
│                                                         │
│   SENIOR DEV: Blog site, GitHub README,                 │
│   hardware report polishing                             │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 📅 23-DAY SPRINT PLAN (June 22 – July 15)

### PHASE 0: SETUP (June 22-23, 2 days)

| Day | Task | Owner | Deliverable |
|-----|------|-------|-------------|
| Jun 22 | Kaggle accounts, competition accepted, dataset download started | Leader | Everyone has access |
| Jun 22 | GitHub repo created, Apache 2.0 license, team added | Senior Dev | Repo live |
| Jun 22 | Communication channel (WhatsApp/Discord) | Leader | Group active |
| Jun 22 | Environment setup on Kaggle notebook | ML #2 | requirements.txt working |
| Jun 23 | Dataset EDA — language distribution, duration stats, audio quality | ML #2 | EDA notebook pushed |
| Jun 23 | Tony's blog post read by EVERYONE | All | Team aligned |
| Jun 23 | Claude: code review checklist prepared (10 PEFT bugs) | Claude | Checklist doc |

**Milestone:** Everyone can run a training script. Dataset explored.

---

### PHASE 1: BASELINES (June 24-27, 4 days)

#### Track A: Whisper-medium LoRA (ML Lead — ML #1)
```
Jun 24: Load pre-fine-tuned cdli/whisper-small or vanilla medium
Jun 24: Set up LoRA config (r=16, all 6 targets)
Jun 25: Swahili-only baseline training (fastest to converge)
Jun 26: Multilingual baseline (all 6 languages, curriculum Phase 1)
Jun 27: Evaluate, record WER/CER/coverage per language
```

#### Track B: Whisper-small Full Fine-tune (ML #2)
```
Jun 24: Load cdli/whisper-small-kenyan-swahili
Jun 25: Swahili-only fine-tune baseline
Jun 26: Multilingual fine-tune (all languages at once)
Jun 27: Evaluate, record per-language metrics
```

#### Support Tasks (YOU + Claude)
```
Jun 24: Write data preprocessing pipeline (with base64 fix!)
Jun 25: Write evaluation script (WER + CER + Coverage)
Jun 26: Write submission generator
Jun 27: Compare Track A vs Track B numbers
Jun 24-27: Claude reviews ALL code before it runs on GPU
```

**Milestone:** First WER numbers for both tracks. Know which model architecture to pursue.

---

### PHASE 2: FIRST SUBMISSION + IMPROVE (June 28 - July 2, 5 days)

| Day | Track A (ML #1) | Track B (ML #2) | YOU + Claude | Leader |
|-----|-----------------|-----------------|--------------|--------|
| **Jun 28** | Add SpecAugment to Track A | Add SpecAugment to Track B | Code review both tracks | Start blog post outline |
| **Jun 29** | Train with SpecAugment | Train with SpecAugment | Debug training failures | Blog: problem statement |
| **Jun 30** | Evaluate + pick best model | Evaluate + pick best model | Generate first submission.tsv | **SUBMIT TO KAGGLE** 🚀 |
| **Jul 1** | Language token sweep (sw/en/hi) | Curriculum Phase 2 experiment | Analyze leaderboard results | Blog: methodology section |
| **Jul 2** | N-gram LM training | Speed perturbation experiment | LM shallow fusion integration | GitHub README draft |

**Milestone:** First Kaggle submission. Leaderboard position known. Adjust strategy based on results.

---

### PHASE 3: EDGE + OPTIMIZE (July 3-8, 6 days)

| Day | ML #1 | ML #2 | YOU | Claude + Leader | Senior Dev |
|-----|-------|-------|-----|-----------------|------------|
| **Jul 3** | Train best config, full data | Pseudo-labeling pipeline | CTranslate2 conversion | Claude: RTF benchmark script | Blog website setup |
| **Jul 4** | Language-specific adapters | Pseudo-label training | Edge inference on CPU | Claude: debug edge issues | Hardware report template |
| **Jul 5** | Knowledge distillation (if viable) | Ensemble candidate #1 | RTF profiling + optimization | Leader: blog draft review | Blog site polish |
| **Jul 6** | Ensemble candidate #2 | Data quality pass (check Kalenjin) | faster-whisper config tuning | Claude: final code audit | Hardware report data entry |
| **Jul 7** | Model merging | Final training run | Generate full hardware report | Leader: final blog draft | Submission TSV formatting |
| **Jul 8** | ABLATION DAY: test every component | Test inference on Raspberry Pi | Document everything | Blog post final review | GitHub repo cleanup |

**Milestone:** RTF ≤ 2.0 confirmed. All edge constraints met. Blog post 90% done.

---

### PHASE 4: FINAL PUSH (July 9-14, 6 days)

| Day | Task | Owner |
|-----|------|-------|
| **Jul 9** | Ensemble final candidates, run on test set | ML #1 + ML #2 |
| **Jul 10** | Generate final submission.tsv | YOU |
| **Jul 11** | Final hardware_report.tsv with all RTF numbers | YOU + ML #2 |
| **Jul 12** | HuggingFace model upload | ML #1 |
| **Jul 13** | GitHub repo final polish, README, license check | Senior Dev + Leader |
| **Jul 14** | **BUFFER DAY** — fix anything broken | All hands |
| **Jul 14** | Final blog post PDF uploaded | Leader |
| **Jul 15** | **FINAL SUBMISSION BEFORE MIDNIGHT** | Leader |

**Milestone:** All 5 deliverables submitted. Go celebrate.

---

## 🔧 CLAUDE'S ROLE: 24/7 AI PAIR PROGRAMMER

I will be the team's always-available technical co-pilot. Here's exactly how you use me:

### During Planning:
- "Claude, review this training script before we run it"
- "Claude, what bugs should we look for in this PEFT setup?"
- "Claude, what's the best learning rate for LoRA on whisper-medium with 6 languages?"

### During Training:
- "Claude, here's the error log. What went wrong?"
- "Claude, our WER is stuck at 45%. What should we try?"
- "Claude, is this RTF going to pass? Here are the numbers."

### During Debugging (Tony's bugs — I catch these BEFORE they burn GPU time):
- [ ] bf16 eval crash in `generate()`
- [ ] `load_best_model_at_end` silently broken
- [ ] `enable_input_require_grads()` hooks wrong module
- [ ] HF datasets corrupting binary audio
- [ ] base64-encoded WAV bytes
- [ ] Arrow cache corruption with DataLoader workers
- [ ] `bos_token_id` ≠ `decoder_start_token_id`
- [ ] Language token not in `language_to_id` map

### During Crunch Time:
- "Claude, write the hardware report formatter"
- "Claude, generate the submission TSV from these predictions"
- "Claude, write this section of the blog post"
- "Claude, format the GitHub README"

---

## 🎯 WINNING STRATEGY: OUR UNFAIR ADVANTAGES

### 1. TWO PARALLEL MODEL TRACKS
Most teams run ONE model. We run TWO simultaneously:
- **Track A:** Whisper-medium LoRA (best WER if RTF passes)
- **Track B:** Whisper-small full fine-tune (guaranteed RTF pass)
- At submission, pick the best RTF-compliant model

### 2. PRE-FINE-TUNED BASE MODEL
Nobody will start from `cdli/whisper-small-kenyan-swahili`. They'll use vanilla Whisper. We get a 5-15 WER point head start.

### 3. TONY'S COMPLETE PLAYBOOK
We have the EXACT recipe for Kalenjin (the hardest language). His bugs, his fixes, his inference recipe, his metrics. Everyone else will discover these bugs during the hackathon — we already know them.

### 4. NATIVE LANGUAGE ADVANTAGE
If anyone on the team speaks Kalenjin, Swahili, Kikuyu, Dholuo, or Somali — they can quality-check transcripts. WER is a machine metric. A native speaker can say "this transcript is actually correct even though WER says it's wrong."

### 5. CLAUDE = 24/7 DEBUGGER
When training crashes at 2 AM and the deadline is 3 days away, I'm here. No sleep. No coffee needed. Just paste the error.

### 6. KAGGLE GPUS = FREE
$0 budget for compute. Every dollar of the $1,000 prize is profit.

---

## 📊 EXPERIMENT TRACKING TEMPLATE

Use this in a shared Google Sheet. Update after every run.

| Run ID | Date | Model | Languages | LR | Steps | Aug | Scripted WER | Unscript WER | CER | Coverage | RTF | Notes |
|--------|------|-------|-----------|-----|-------|-----|-------------|-------------|-----|----------|-----|-------|
| B001 | 6/25 | med-LoRA | sw only | 1e-4 | 1000 | None | | | | | | Baseline |
| B002 | 6/26 | med-LoRA | all 6 | 1e-4 | 3000 | None | | | | | Multi baseline |
| B003 | 6/29 | med-LoRA | all 6 | 1e-4 | 3000 | SpecAug | | | | | |
| S001 | 6/25 | small-FT | sw only | 1e-5 | 2000 | None | | | | | Small baseline |
| S002 | 6/26 | small-FT | all 6 | 1e-5 | 4000 | None | | | | | |

---

## 🚨 RISK REGISTER (Updated)

| Risk | Probability | Impact | Mitigation | Owner |
|------|:-----------:|:------:|------------|-------|
| Medium RTF > 2.0 on CPU | 40% | HIGH | Fall back to small model (Track B). Test RTF by July 3. | YOU |
| Kaggle T4 GPU unavailable | 20% | MED | Google Colab T4 backup. LoRA reduces compute need. | ML #1 |
| Kalenjin WER > 50% | 60% | MED | Acceptable. Tony got 56% on scripted. Blog about it. | ML #2 |
| Team member drops out | 15% | HIGH | Cross-training. Claude fills gaps. Bus factor ≥ 2. | Leader |
| Dataset has issues (base64, corrupt) | 80% | LOW | We already have fixes from Tony. | Claude |
| Submission format error | 10% | HIGH | Validate with script. Submit early and often. | Leader |
| Power/internet issues | 30% | MED | Download dataset locally. Offline-first workflow. | All |

---

## 📝 DAILY STANDUP TEMPLATE (5 min, WhatsApp)

```
📅 [Date]
✅ Yesterday: [What I completed]
🎯 Today: [What I'm working on]
🚧 Blockers: [What's in my way]
💡 Discovery: [One thing I learned]
```

---

## 🏁 SUBMISSION CHECKLIST (Due July 15)

- [ ] `outputs/submission.tsv` — audio_id | transcript for ALL test files
- [ ] `outputs/hardware_report.tsv` — RTF ≤ 2.0 for EVERY file
- [ ] Public GitHub repo — clean, documented, Apache 2.0
- [ ] Technical blog post PDF — innovation, methodology, results
- [ ] HuggingFace model checkpoint — public
- [ ] Kaggle leaderboard submission — before deadline
- [ ] All team members credited in README
- [ ] Dialect coverage analysis in blog post
- [ ] Edge deployment instructions in README

---

## 💰 PRIZE MONEY SPLIT (Agree BEFORE starting)

Suggested split for $1,000:

| Share | For | Because |
|:-----:|-----|---------|
| 25% ($250) | ML Lead (ML #1) | Core model work, highest technical load |
| 20% ($200) | ML Engineer (ML #2) | Second model track, data work |
| 20% ($200) | YOU | Integration, edge, inference, strategy |
| 15% ($150) | Leader | Submission management, blog, coordination |
| 10% ($100) | Senior Dev | Blog website, GitHub, docs |
| 10% ($100) | Celebration dinner | Team bonding 🍽️ |

*Adjust based on actual contribution. Have the conversation NOW, not after winning.*

---

## 🎬 IMMEDIATE NEXT ACTIONS (Today, June 22)

1. **Leader:** Create WhatsApp group. Add everyone. Share this document.
2. **Leader:** Create GitHub org `afrivoices-team` (or similar). Add everyone.
3. **Everyone:** Accept Kaggle competition. Download dataset.
4. **ML #1 + ML #2:** Read Tony's blog post fully.
5. **YOU + Claude:** Set up Kaggle notebook with environment.
6. **Senior Dev:** Fork Joykan's repo as reference. Start README template.
7. **All:** Fill in experiment tracking spreadsheet.
8. **All:** Agree on prize split.

---

## 🔗 KEY RESOURCES (One Place)

| What | Link |
|------|------|
| Competition | https://www.kaggle.com/competitions/afri-voices-east-africa-asr-hackathon |
| Tony's Blog (READ THIS) | https://tonykipkemboi.com/blog/fine-tuning-whisper-kalenjin |
| Tony's HF Model | https://huggingface.co/Tonykip/whisper-kalenjin-v3-turbo |
| Pre-fine-tuned Swahili Base | `cdli/whisper-small_finetuned_kenyan_swahili_nonstandard_speech_v1.0` |
| Somali Base | `hamaada/whisper-finetuned-somali-stt` |
| Joykan Reference | https://github.com/Joykan/afrivoices-asr |
| Vaibhavs10 Fast Whisper | https://github.com/Vaibhavs10/fast-whisper-finetuning |
| faster-whisper | https://github.com/SYSTRAN/faster-whisper |
| CTranslate2 | https://github.com/OpenNMT/CTranslate2 |
| jiwer (WER/CER) | https://github.com/jitsi/jiwer |

---

<div align="center">

## 🌍 Let's make East African languages heard.

**23 days. $1,000 prize. One team.**

*"Kong'oi missing."* (Thank you in Kalenjin)

</div>
