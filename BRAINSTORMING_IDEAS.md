# 💡 BRAINSTORMING IDEAS — AfriVoices ASR Hackathon

> **Goal:** Build a winning strategy that beats the competition through superior accuracy AND edge optimization.  
> **Status:** Week 1 of 4 (June 15–22) — Winding down. **Must sprint.**

---

## 🥇 WINNING STRATEGY TIERS

### TIER 1: MUST DO (Baseline for Top-10)

1. **Fine-tune Whisper-small multilingual**
   - Standard approach everyone will do
   - Use Kaggle T4 GPUs (free)
   - 4000-8000 training steps
   - WER target: <25% overall

2. **CTranslate2 INT8 quantization**
   - Standard edge deployment
   - 4x compression, 3x speedup on CPU

3. **Clean submission package**
   - All 5 deliverables complete

### TIER 2: SHOULD DO (Top-5 Differentiator)

4. **Data Augmentation Pipeline**
   - SpecAugment (time & frequency masking)
   - Speed perturbation (0.9x, 1.0x, 1.1x)
   - Background noise mixing (from MUSAN dataset)
   - Room impulse response (RIR) convolution
   - **Impact:** 5-15% WER improvement on low-resource languages

5. **Curriculum Learning**
   - Phase 1: Swahili-only (largest, best Whisper support)
   - Phase 2: Swahili + Somali (both have Whisper tokens)
   - Phase 3: Add Kikuyu + Dholuo (mid-resource, no tokens)
   - Phase 4: Add Kalenjin + 6th language (hardest)
   - **Impact:** Better convergence, less catastrophic forgetting

6. **Language Token Engineering**
   - For unsupported languages (Kalenjin, Dholuo, Kikuyu), don't just use `sw`
   - Try all 99 Whisper language tokens to find closest phonetic match
   - Create "soft" language tokens via embedding interpolation
   - **Impact:** 5-10% WER improvement on unsupported languages

7. **Whisper-medium Exploration**
   - 769M params — still under 1B limit!
   - INT8 quantization ≈ 3GB RAM — fits in 8GB
   - Test if RTF still ≤ 2.0
   - **Impact:** 10-20% WER improvement over small

### TIER 3: COULD DO (Top-3 / Winning)

8. **LoRA Fine-tuning Whisper-medium**
   - Fine-tune low-rank adapters on medium (trainable params: ~10M)
   - Merge weights for inference
   - Cheaper than full fine-tune, near-medium quality
   - **Impact:** Medium-level accuracy at small-model training cost

9. **Knowledge Distillation**
   - Teacher: Whisper-medium/large on cloud GPU
   - Student: Whisper-small with distillation loss (KL divergence + WER)
   - Transfer knowledge from large model to small model
   - **Impact:** 5-15% better than directly training small

10. **N-gram Language Model Shallow Fusion**
    - Train per-language 5-gram LMs on transcripts
    - Add LM score during beam search decoding
    - Especially powerful for low-resource languages where acoustics are noisy
    - **Impact:** 3-10% WER improvement

11. **Pseudo-Labeling + Self-Training**
    - Use best model to transcribe unlabeled East African speech data
    - Filter high-confidence predictions (e.g., WER estimate <30%)
    - Retrain with pseudo-labeled data
    - Data sources: YouTube, VOA Africa, local radio archives
    - **Impact:** 3-8% WER improvement on low-resource

12. **Ensemble of Diverse Models**
    - Train 3-5 variants: Whisper-small, medium-LoRA, small with different seeds
    - Combine via ROVER (Recognizer Output Voting Error Reduction)
    - Or simple majority voting at word level
    - **Impact:** 3-7% WER improvement (last mile gain)

### TIER 4: STRETCH (Game-Changer / Win Decisively)

13. **Conformer + Whisper Hybrid Encoder**
    - Replace Whisper's Transformer encoder with Conformer
    - Conformer better captures local acoustic patterns
    - Keep Whisper decoder for language modeling
    - **Impact:** 5-15% WER improvement, especially on tonal languages

14. **Multi-Stage ASR Pipeline**
    - Stage 1: Language Identification (LID) — classify language
    - Stage 2: Language-specific fine-tuned decoder
    - Use shared encoder, language-specific adapter layers
    - **Impact:** Better language-specific accuracy

15. **African Language-Specific Preprocessing**
    - Tone marking preservation (important for Kikuyu, Kalenjin)
    - Vowel harmony normalization
    - Dialect-aware processing
    - **Impact:** 2-5% improvement, and great blog post material

16. **Custom Decoding Strategies**
    - Language-specific beam search parameters
    - Length normalization per language
    - Multilingual beam (score in all languages, output best)
    - **Impact:** 2-5% WER improvement

17. **Synthetic Data Generation**
    - Use TTS (Coqui, XTTS, Bark) to generate speech from text
    - Augment low-resource languages (Kalenjin, Dholuo)
    - Train TTS on available data → generate more speech
    - **Impact:** 5-15% on languages with <1000 hours

---

## 🎯 RECOMMENDED WINNING STACK

Based on feasibility in 3 weeks + maximum impact:

```
┌───────────────────────────────────────────────┐
│          WINNING PIPELINE                     │
├───────────────────────────────────────────────┤
│ 1. Data Augmentation (SpecAugment + Speed)    │
│ 2. Curriculum Learning (4-phase)              │
│ 3. Whisper-medium LoRA fine-tune              │
│ 4. Language token optimization                │
│ 5. N-gram LM shallow fusion                  │
│ 6. Pseudo-labeling (if time permits)          │
│ 7. CTranslate2 INT8 quantization              │
│ 8. Ensemble (last week, if resources)         │
└───────────────────────────────────────────────┘
```

**Expected WER:** 10-18% (competitive for top-3)  
**Training time:** 8-12 hours on Kaggle T4 x2  
**Edge RTF:** <1.5x on Raspberry Pi 4

---

## 🔬 EXPERIMENT TRACKING MATRIX

Use a shared spreadsheet/Notion to track:

| Experiment | Model | Langs | Augmentation | WER | RTF | Notes |
|---|---|---|---|---|---|---|
| Baseline-1 | Whisper-small | Swahili only | None | ? | ? | First submission |
| Baseline-2 | Whisper-small | All 5 (6) | None | ? | ? | Multilingual baseline |
| Exp-1 | Whisper-small | All 5 | SpecAugment | ? | ? | Data augmentation test |
| Exp-2 | Whisper-medium | All 5 | SpecAugment | ? | ? | Model scaling test |
| Exp-3 | Whisper-medium LoRA | All 5 | SpecAugment | ? | ? | Parameter-efficient |
| Exp-4 | Whisper-small | Curriculum | SpecAugment | ? | ? | Curriculum test |
| Exp-5 | Whisper-medium LoRA | Curriculum | SpecAug + Speed | ? | ? | Combined approach |
| Exp-6 | Exp-5 + LM fusion | Curriculum | Full aug | ? | ? | + Language model |

---

## ⚡ QUICK WINS (Do This Week)

These things take <1 day and give big gains:

1. **SpecAugment** — Add to training pipeline immediately (1 hour of code)
2. **Speed perturbation** — 10 lines of torchaudio code
3. **Beam size optimization** — Try beam sizes 3, 5, 7, 10; find sweet spot per language
4. **Language token search** — Test all 99 Whisper language tokens against Kalenjin dev set
5. **VAD pre-filtering** — Remove silence from test audio before inference (faster RTF)
6. **Batch inference** — Process multiple audio files together on edge device

---

## 🔬 AREAS FOR BLOG POST INNOVATION

The blog post is a judgment criterion. Stand out by:

1. **Native speaker validation** — If any team member speaks these languages, highlight qualitative analysis
2. **Dialect coverage analysis** — Show which dialects you handle well/poorly
3. **Edge profiling** — Detailed CPU/memory profiling on Raspberry Pi
4. **Failure analysis** — Interesting error cases, what the model struggles with
5. **Sociolinguistic context** — Why East African ASR matters for inclusion
6. **Open-source contributions** — Release data preprocessing tools, evaluation scripts

---
