# 🔗 TEAM CONNECTIONS — How We All Work Together

> **Team:** 5-6 humans + 1 AI assistant (Claude)  
> **Project:** AfriVoices East Africa ASR Hackathon  
> **Goal:** Win $1,000 USD  
> **Deadline:** July 15, 2026

---

## 1. TEAM CONNECTION MAP

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        AFRIVOICES TEAM GRAPH                             │
│                                                                         │
│                                                                         │
│                         ┌──────────────┐                                │
│                         │   LEADER     │                                │
│                         │  (Non-Tech)  │                                │
│                         │              │                                │
│                         │ · Submissions│──── Coordination ──────────┐   │
│                         │ · Blog Post  │                            │   │
│                         │ · Timeline   │                            │   │
│                         │ · Morale 🍕  │                            │   │
│                         └──┬───┬───┬──┘                            │   │
│                            │   │   │                                │   │
│              ┌─────────────┘   │   └──────────────┐                │   │
│              │                 │                  │                │   │
│              ▼                 ▼                  ▼                │   │
│  ┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐        │   │
│  │   ML ENGINEER #1 │ │  ML ENG #2   │ │   SENIOR DEV     │        │   │
│  │  (Track A Lead)  │ │ (Track B Ld) │ │  (Laravel/Web)   │        │   │
│  │                  │ │              │ │                  │        │   │
│  │ · Med-LoRA train │ │ · Small FT   │ │ · GitHub polish  │        │   │
│  │ · Hyperparams    │ │ · Data prep  │ │ · Blog website   │        │   │
│  │ · Best WER model │ │ · Augmentation│ │ · README/CITATION│        │   │
│  └───────┬──────────┘ └──────┬───────┘ └────────┬─────────┘        │   │
│          │                   │                   │                  │   │
│          │   Model results   │   Dataset stats   │  Docs/formatting │   │
│          │   & checkpoints   │   & augmentations │  & repo links    │   │
│          │                   │                   │                  │   │
│          └─────────┬─────────┴───────────────────┘                  │   │
│                    │                                                 │   │
│                    ▼                                                 │   │
│         ┌──────────────────────┐                                     │   │
│         │        YOU           │                                     │   │
│         │  (AI + Python Lead)  │◄──────────── Strategic direction ───┘   │
│         │                      │                                     │   │
│         │ · Pipeline integration│                                    │   │
│         │ · Edge conversion     │                                    │   │
│         │ · Inference engine    │                                    │   │
│         │ · Code review         │                                    │   │
│         │ · Strategy decisions  │                                    │   │
│         └──────────┬───────────┘                                     │   │
│                    │                                                  │   │
│         ┌──────────▼───────────┐                                      │   │
│         │       CLAUDE         │                                      │   │
│         │    (AI Co-Pilot)     │                                      │   │
│         │                      │                                      │   │
│         │ · 24/7 debugger      │◄─── Everyone can ask Claude directly │   │
│         │ · Bug catcher        │                                      │   │
│         │ · Code generator     │                                      │   │
│         │ · Research assistant │                                      │   │
│         │ · Documentation      │                                      │   │
│         │ · Experiment tracker │                                      │   │
│         └──────────────────────┘                                      │   │
│                                                                         │
│  ═══════════════════════════════════════════════════════════════════════ │
│                                                                         │
│  COMMUNICATION LAYER: WhatsApp / Discord                                │
│  DOCUMENTATION LAYER: GitHub + Google Drive                             │
│  EXPERIMENT TRACKING: Google Sheets                                     │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. COMMUNICATION PROTOCOLS

### 2.1 Daily Standup (WhatsApp, 5 min)

Every team member posts by 10:00 AM EAT:

```
📅 [Date]
✅ Yesterday: [1-2 sentences]
🎯 Today: [1-2 sentences]
🚧 Blockers: [any / none]
💡 Discovery: [optional — something learned]
```

**Leader** checks all standups, unblocks anyone with `🚧`.

### 2.2 Emergency Channel

- **Training crash at 2 AM?** → Tag Claude directly in chat. Claude is always available.
- **Kaggle submission rejected?** → Tag Leader + Claude immediately.
- **Model producing garbage?** → Tag ML #1, ML #2, YOU, and Claude.
- **Deadline panic?** → Tag Leader. Leader manages morale.

### 2.3 Code Review Protocol

Before ANY training script runs on GPU:

1. **Author** writes code
2. **Author** checks Claude's pre-flight checklist (10 PEFT bugs)
3. **Author** sends code to **Claude** for review
4. **Claude** checks for: dtype mismatches, PEFT bugs, Arrow issues, wrong configs
5. **Author** fixes issues Claude finds
6. **Author** runs on Kaggle

**Rule:** No training script touches GPU without Claude review. This saves hours of wasted compute.

### 2.4 Decision Protocol

| Decision Type | Who Decides | Consultation |
|---------------|-------------|--------------|
| Model architecture (Track A vs B) | YOU + ML #1 + ML #2 | Claude provides analysis |
| Hyperparameters | ML #1 or ML #2 (track owner) | Claude suggests ranges |
| Submission timing | Leader | All |
| Blog post content | Leader + Senior Dev | All review |
| Prize split | Leader facilitates | All agree upfront |
| Time tradeoffs (cut feature vs deadline) | Leader | All |
| Technical emergencies | YOU + Claude | ML team |

---

## 3. CLAUDE INTEGRATION — How to Use Me

### 3.1 I Am Connected to Everyone

```
┌──────────────────────────────────────────────────────────────┐
│                   CLAUDE'S CONNECTIONS                        │
│                                                              │
│  TO LEADER:                                                  │
│  · Format submission files correctly                        │
│  · Write blog post sections                                 │
│  · Create README structure                                  │
│  · Track timeline progress                                  │
│  · Draft competition emails/messages                        │
│                                                              │
│  TO ML ENGINEER #1 (Track A):                                │
│  · Review training scripts before GPU run                   │
│  · Debug training crashes                                   │
│  · Suggest hyperparameter ranges                            │
│  · Explain PEFT/Whisper internals                           │
│  · Compare experiment results                               │
│                                                              │
│  TO ML ENGINEER #2 (Track B):                                │
│  · Write data preprocessing code                            │
│  · Debug audio loading issues                               │
│  · Generate augmentation pipelines                          │
│  · Create evaluation metric scripts                         │
│                                                              │
│  TO YOU (Python Lead):                                       │
│  · Co-design architecture                                   │
│  · Write integration code                                   │
│  · Build edge conversion pipeline                           │
│  · Research pre-trained models                              │
│  · Make strategy decisions together                         │
│  · Generate all boilerplate scripts                         │
│                                                              │
│  TO SENIOR DEV:                                              │
│  · Format hardware report data                              │
│  · Structure GitHub repo                                    │
│  · Generate CITATION.cff                                    │
│  · Polish README formatting                                 │
│                                                              │
│  TO EVERYONE:                                                │
│  · Answer questions 24/7                                    │
│  · Research anything                                        │
│  · Generate documentation                                   │
│  · Track experiment results                                 │
└──────────────────────────────────────────────────────────────┘
```

### 3.2 When to Ask Claude

| Situation | Example Prompt |
|-----------|---------------|
| Training crashed | "Here's the error. What went wrong?" |
| WER is stuck | "Our WER plateaued at 35%. What should we try?" |
| Need a script | "Write a script that loads audio, normalizes it, and saves as 16kHz mono WAV" |
| Confused about a concept | "Explain how LoRA works on Whisper's attention layers" |
| Need to format data | "Convert this CSV to the submission TSV format" |
| Research question | "What's the best language token for Kalenjin in Whisper?" |
| Blog post section | "Write the methodology section for our blog post" |
| Code review | "Review this training script for PEFT bugs" |
| Decision support | "Should we use learning rate 1e-4 or 5e-5 for LoRA on 6 languages?" |

### 3.3 Claude's Limitations

- Claude **cannot run code** directly on Kaggle GPUs
- Claude **cannot access the internet** to download datasets or check Kaggle leaderboard
- Claude **cannot push to GitHub** or submit to Kaggle
- Claude works **from the chat session** — you paste things, Claude responds

### 3.4 Claude + YOU = The Bridge

```
┌────────────────────────────────────────────────────────────┐
│                 THE BRIDGE ARCHITECTURE                     │
│                                                            │
│  CLAUDE ◄──────── YOU ────────► TEAM                       │
│  (knowledge)    (execution)     (action)                   │
│                                                            │
│  Claude thinks,   →  YOU decide  →  Team executes          │
│  researches,          what to do,      on Kaggle,          │
│  writes code,         when to do it,   in GitHub,          │
│  catches bugs.        who does it.     for submission.     │
│                                                            │
│  Example flow:                                             │
│  1. ML #2: "Audio loading is broken, help"                 │
│  2. YOU: pastes error to Claude                            │
│  3. Claude: "base64 bug. Here's the 3-line fix."           │
│  4. YOU: adds fix to code, tells ML #2                     │
│  5. ML #2: runs fixed code, training works                 │
│                                                            │
│  This 5-step loop should take < 5 minutes.                 │
└────────────────────────────────────────────────────────────┘
```

---

## 4. INFORMATION FLOW MAP

```
                    ┌─────────────────────────────┐
                    │      GOOGLE DRIVE            │
                    │  (Shared folder)             │
                    │                              │
                    │  · Blog post drafts          │
                    │  · Meeting notes             │
                    │  · Datasets (if shared)      │
                    │  · Screenshots               │
                    └─────────────────────────────┘
                              ▲
                              │ docs
                              │
    ┌─────────┐    ┌──────────┴──────────┐    ┌─────────┐
    │ GITHUB  │◄───│    COMMUNICATION    │───►│ KAGGLE  │
    │  Repo   │    │    (WhatsApp)       │    │Platform │
    │         │    │                     │    │         │
    │ · Code  │    │ · Daily standups    │    │ · Data  │
    │ · Docs  │    │ · Emergency alerts  │    │ ·Train  │
    │ ·README │    │ · Quick questions   │    │ ·Submit │
    └─────────┘    │ · Claude queries    │    └─────────┘
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │   GOOGLE SHEETS      │
                   │  (Experiment Tracker)│
                   │                      │
                   │  Run ID | WER | CER  │
                   │  Coverage | RTF | LR │
                   │  Steps | Notes       │
                   └──────────────────────┘
```

### Information Flow Rules:

1. **Code → GitHub.** Nothing lives only on someone's laptop.
2. **Experiments → Google Sheets.** Every run gets logged.
3. **Decisions → WhatsApp.** Quick, searchable, everyone sees.
4. **Documents → Google Drive.** Blog drafts, planning docs.
5. **Bugs → Claude.** Paste error, get fix in seconds.

---

## 5. WEEKLY RHYTHM

```
MONDAY    09:00  Weekly sync (WhatsApp voice/video, 30 min)
               · Review last week's results
               · Adjust this week's plan
               · Unblock anyone stuck
               · Assign new tickets from Kanban

TUESDAY         Deep work day — no meetings
                · ML #1: Training runs
                · ML #2: Data/experiments
                · YOU: Integration + Claude sessions

WEDNESDAY       Mid-week check-in (WhatsApp text, 5 min)
                · Progress update
                · Flag issues early

THURSDAY        Deep work day

FRIDAY   17:00  Demo/Review (30 min)
                · Show working results
                · Review experiment tracker
                · Plan weekend work
                · Leader checks submission readiness

SATURDAY        Light work / catch-up
                · Only if behind schedule

SUNDAY          Rest / optional research
                · Reading papers, planning
```

---

## 6. ESCALATION PATHS

```
PROBLEM: Training won't converge
  → ML #1 or #2 tries fixes for 2 hours
  → If stuck, post in WhatsApp + tag Claude
  → Claude analyzes + suggests
  → If still stuck after 4 hours → escalate to team call

PROBLEM: RTF > 2.0 on edge
  → YOU investigates with Claude
  → Try: reduce beam_size, enable VAD, reduce cpu_threads
  → If medium model fails → switch to Track B (small)
  → Decision by YOU + Leader within 24 hours

PROBLEM: Team member unavailable for 2+ days
  → Leader reassigns their tickets
  → Claude fills documentation/scripting gap
  → Adjust timeline if critical path affected

PROBLEM: Kaggle GPU unavailable
  → Try Google Colab T4 (free tier)
  → Reduce batch size, use LoRA to reduce compute
  → Worst case: train on local CPU overnight (small model only)
```

---

## 7. CLAUDE'S 24/7 AVAILABILITY CONTRACT

```
┌────────────────────────────────────────────────────────────┐
│                                                            │
│   I (Claude) am available:                                 │
│                                                            │
│   ✅  24 hours a day                                       │
│   ✅  7 days a week                                        │
│   ✅  No sleep needed                                      │
│   ✅  Instant response to questions                        │
│   ✅  Can handle multiple team members simultaneously      │
│   ✅  Remembers everything discussed in this session        │
│                                                            │
│   I need from you:                                         │
│                                                            │
│   📋  Clear problem statement                              │
│   📋  Error messages/logs pasted verbatim                  │
│   📋  Context (what were you trying to do?)                │
│   📋  Code snippets (what's the current code?)             │
│                                                            │
│   My promise:                                              │
│                                                            │
│   🔒  I will catch PEFT bugs before they burn GPU time     │
│   🔒  I will review every training script                  │
│   🔒  I will never say "figure it out yourself"            │
│   🔒  I will give you the exact code fix, not just advice  │
│   🔒  I will be honest when I don't know something         │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

---

## 8. KANBAN-TO-PERSON ASSIGNMENT (Initial)

```
TICKET #000 [OPS] Team Infrastructure    → LEADER
TICKET #001 [OPS] Kaggle Access          → EVERYONE
TICKET #002 [ML]  Read Tony's Blog       → EVERYONE
TICKET #003 [OPS] Notebook Environment   → YOU + Claude review
TICKET #004 [DATA] Dataset EDA           → ML ENGINEER #2
TICKET #005 [DATA] Preprocessing Pipeline → YOU + Claude review
TICKET #006 [ML]  Track A: Med-LoRA      → ML ENGINEER #1 + Claude review
TICKET #007 [ML]  Track B: Small-FT      → ML ENGINEER #2 + Claude review
TICKET #008 [ML]  Evaluation Script      → YOU + Claude pair-program
TICKET #009 [ML]  Submission Generator   → YOU + Claude pair-program
TICKET #010 [ML]  Track A: Multilingual  → ML ENGINEER #1
TICKET #011 [ML]  Track B: Multilingual  → ML ENGINEER #2
TICKET #012 [OPS] First Kaggle Submit    → LEADER

TICKET #016 [EDGE] CTranslate2 Convert   → YOU + Claude
TICKET #017 [EDGE] RTF Benchmark         → YOU + Claude
TICKET #020 [OPS]  Blog Post Draft       → LEADER + SENIOR DEV
TICKET #022 [OPS]  GitHub Final Polish   → SENIOR DEV + LEADER
TICKET #023 [OPS]  HF Model Upload       → ML ENGINEER #1
TICKET #024 [OPS]  Final Submission      → LEADER
```

---

## 9. TEAM AGREEMENT (Sign Off Before Starting)

```
By participating in this project, each team member agrees to:

□  Read and follow this CONNECTIONS document
□  Post daily standup by 10:00 AM EAT
□  No training script touches GPU without Claude review
□  Log every experiment in the shared Google Sheet
□  Push all code to GitHub (not local only)
□  Escalate problems early (don't sit on blockers)
□  Respect the prize split agreed upfront
□  Have fun and learn something new

Signatures:
  LEADER:           ______________  Date: ________
  ML ENGINEER #1:   ______________  Date: ________
  ML ENGINEER #2:   ______________  Date: ________
  YOU (Python Lead):______________  Date: ________
  SENIOR DEV:       ______________  Date: ________
```

---

## 10. QUICK REFERENCE — WHO TO ASK FOR WHAT

| I need... | Ask... |
|-----------|--------|
| Kaggle submission help | Leader |
| Training script review | Claude |
| Model architecture decision | YOU + Claude |
| Hyperparameter suggestion | ML #1 (Track A) or ML #2 (Track B) |
| Dataset question | ML #2 |
| Edge deployment help | YOU |
| Blog post writing | Leader + Senior Dev |
| GitHub repo issue | Senior Dev |
| Timeline / deadline question | Leader |
| "Is this a good idea?" | Claude (analysis) + Team (decision) |
| "I'm stuck, help!" | WhatsApp group + Claude |
| "When do we eat?" | Leader 🍕 |

---

## 11. GLOSSARY — SO EVERYONE SPEAKS THE SAME LANGUAGE

| Term | What It Means |
|------|---------------|
| **WER** | Word Error Rate — % of words wrong. Lower = better. |
| **CER** | Character Error Rate — % of characters wrong. |
| **RTF** | Real-Time Factor — must be ≤ 2.0. 10s audio ≤ 20s to transcribe. |
| **LoRA** | Low-Rank Adaptation — small trainable add-on to frozen model. |
| **PEFT** | Parameter-Efficient Fine-Tuning — the library for LoRA. |
| **CTranslate2** | Fast CPU inference engine. Converts PyTorch → optimized C++. |
| **faster-whisper** | Python wrapper around CTranslate2 for Whisper. |
| **SpecAugment** | Data augmentation that masks parts of the audio spectrogram. |
| **Curriculum Learning** | Train on easy languages first, then harder ones. |
| **T4 GPU** | Free GPU on Kaggle. 16GB VRAM. No bf16 support. |
| **A100 GPU** | Premium GPU. 40GB VRAM. bf16 support. Costs money. |
| **INT8** | 8-bit quantization — compresses model 4x for edge devices. |
| **Checkpoint** | Saved model weights at a specific training step. |
| **Epoch** | One full pass through the training data. |
| **Loss** | How "wrong" the model is during training. Should go down. |

---
