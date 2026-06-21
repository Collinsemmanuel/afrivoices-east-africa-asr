# 🎙️ AfriVoices East Africa ASR Hackathon — Full Research Brief

> **Competition URL:** https://www.kaggle.com/competitions/afri-voices-east-africa-asr-hackathon  
> **Organizers:** Africa Next Voice & KenCorpus Consortium  
> **Launch:** June 15, 2026  
> **Deadline:** July 15, 2026 (4 weeks total)  
> **Current Date:** June 21, 2026 — **Week 1 is closing! 23 days remain.**  
> **Winners Announced:** August 3, 2026

---

## 1. COMPETITION OVERVIEW

### Core Challenge
Build a **single unified ASR model** capable of recognizing speech across **6 East African languages**, with a **strong emphasis on edge deployment** — i.e., the model must run on CPU-only devices (Raspberry Pi, Android phones) with no internet connection.

### Target Languages (6)
| # | Language | Dataset Hours | Whisper Support? |
|---|----------|:---:|:---:|
| 1 | **Swahili** (Kiswahili) | ~2,979 hrs | ✅ `sw` token |
| 2 | **Somali** (Af-Soomaali) | ~1,002 hrs | ✅ `so` token |
| 3 | **Kikuyu** (Gĩkũyũ) | ~754 hrs | ❌ No token |
| 4 | **Dholuo** (Luo) | ~723 hrs | ❌ No token |
| 5 | **Kalenjin** (Nandi/Kipsigis/Tugen) | ~521 hrs | ❌ No token |
| 6 | **6th language** (possibly Amharic, Oromo, Luganda, Kinyarwanda, Tigrinya, or Runyankore) | TBD | TBD |

> **Note:** Joykan's repo uses 5 languages. The Kaggle meta mentions 6. We need to verify the 6th language from the actual dataset once we access it. Likely candidates from East Africa: **Amharic** (Ethiopia), **Oromo** (Ethiopia/Kenya), **Luganda** (Uganda), **Kinyarwanda** (Rwanda), **Tigrinya** (Eritrea/Ethiopia).

### Dataset: AfriVoices-KE
- Released by **KenCorpus Consortium** (Kenya Language Corpus)
- Released under **CC BY 4.0** license
- Total: **~6,000+ hours** across all languages
- Format: 16kHz mono WAV/FLAC with TSV manifests
- Columns: `audio_path`, `transcript`, `language`, `dialect`

---

## 2. EVALUATION & SCORING

### Primary Metric: **Word Error Rate (WER)**
```
WER = (Substitutions + Deletions + Insertions) / Total_Reference_Words × 100%
```
- **Lower = better**
- Target: **<15% for Swahili**, **<30% for Kalenjin** and other low-resource languages
- Overall WER weighted across all languages

### Edge Deployment Constraints (ALL must be met)
| Constraint | Requirement | Notes |
|---|---|---|
| Model Parameters | **< 1 Billion** | Whisper-small = 244M ✅ |
| RAM Usage | **≤ 8 GB** | CTranslate2 INT8 ≈ 1.2 GB ✅ |
| Inference | **CPU only** | No GPU/TPU at inference |
| Real-Time Factor (RTF) | **≤ 2.0** | 10s audio ≤ 20s inference |
| Offline | **100% offline** | No internet dependency |

**RTF Formula:** `RTF = inference_time / audio_duration`

---

## 3. SUBMISSION REQUIREMENTS

Your final submission must include ALL of:

1. **`submission.tsv`** — Tab-separated: `audio_id \t transcript`
2. **Public GitHub repository** — Apache 2.0 or MIT license
3. **Technical blog post / workshop paper (PDF)** — Explaining your approach
4. **`hardware_report.tsv`** — Inference latency for every test file showing RTF ≤ 2.0
5. **Model checkpoint on HuggingFace Hub** — Publicly accessible

---

## 4. KNOWN COMPETITOR ANALYSIS

### Team "Joykan" (Kandie Joy Jepkorir)
- **Repo:** https://github.com/Joykan/afrivoices-asr
- **Approach:**
  - Fine-tunes `openai/whisper-small` (244M params)
  - CTranslate2 INT8 quantization for edge
  - faster-whisper for CPU inference
  - Native Kalenjin speaker — advantage on hardest language
- **Pipeline:** HuggingFace Trainer → CTranslate2 conversion → faster-whisper inference
- **Training:** Kaggle T4 GPU x2, ~4-6 hours, 4000 steps
- **Strategy:**
  - Phase 1: Swahili-only fine-tune (largest dataset)
  - Phase 2: Multilingual joint training on all 5 languages
  - Unsupported languages use Swahili token conditioning
- **Weaknesses:**
  - Uses only Whisper-small (no larger model exploration)
  - No data augmentation mentioned
  - No language model fusion (shallow scoring)
  - Simple tokenization strategy for unsupported languages
  - No curriculum learning
  - No ensemble methods

### Other Competitors
- The hackathon is on Kaggle — expect teams from African ML communities (Zindi, Deep Learning Indaba, Masakhane)
- Likely approaches: Whisper variants (small/medium/large), wav2vec2, XLS-R, MMS (Meta)
- **Key differentiator will be EDGE OPTIMIZATION** — this is where most teams will struggle

---

## 5. TECHNICAL LANDSCAPE

### State-of-the-Art Models for Multilingual ASR

| Model | Params | Multilingual? | Edge-Friendly? | Notes |
|---|---|---|---|---|
| **Whisper-small** | 244M | ✅ 99 langs | ✅ w/ CTranslate2 | Best balance |
| **Whisper-medium** | 769M | ✅ 99 langs | ⚠️ Borderline | ~3GB RAM INT8 |
| **Whisper-large-v3** | 1.55B | ✅ 99 langs | ❌ Too large | >1B limit |
| **Whisper-tiny** | 39M | ✅ 99 langs | ✅ Very small | Lower accuracy |
| **MMS (Meta)** | 1B | ✅ 1000+ langs | ⚠️ Borderline | Covers more African langs |
| **XLS-R (wav2vec2)** | 300M-1B | ✅ 128 langs | ⚠️ CPU heavy | Needs CTC decoder |
| **Distil-Whisper** | 165M | ❌ English only | ✅ | Not applicable |
| **Whisper-large-v3-turbo** | 809M | ✅ 99 langs | ⚠️ Borderline | Faster large variant |

### Key Techniques to Consider

1. **LoRA / QLoRA Fine-tuning** — Fine-tune with minimal compute, merge weights
2. **Data Augmentation** — SpecAugment, noise injection, speed perturbation
3. **Curriculum Learning** — Start with easiest language, progressively add harder ones
4. **Language-Specific Adapters** — Lightweight adapters per language
5. **Knowledge Distillation** — Teacher (large model) → Student (small model)
6. **N-gram LM Fusion** — Shallow fusion for low-resource languages
7. **Conformer Encoder** — Replace Whisper encoder with Conformer (better for speech)
8. **SpecAugment + Time Masking** — Standard ASR augmentation
9. **Pseudo-labeling** — Generate labels for unlabeled data, retrain
10. **Ensemble** — Average predictions from multiple models
11. **ONNX Runtime** — Alternative to CTranslate2 for edge deployment
12. **VAD (Voice Activity Detection)** — Skip silence, faster inference

---

## 6. EDGE DEPLOYMENT OPTIONS

| Framework | Pros | Cons |
|---|---|---|
| **CTranslate2 + faster-whisper** | Battle-tested, INT8 support, 4x compression | Limited to Whisper architecture |
| **ONNX Runtime** | Broad framework support, quantization | Requires manual conversion |
| **TensorFlow Lite** | Mobile-optimized, Android NN API | No Whisper TFLite model |
| **llama.cpp style** | CPU-optimized C++ inference | Whisper.cpp exists but limited |
| **whisper.cpp** | C++ port of Whisper, ARM NEON | Good fallback option |

---

## 7. KEY COMPETITION RULES

- Max team size: **TBD** (check Kaggle rules page)
- External data: **Allowed** (public datasets only)
- Pre-trained models: **Allowed** (must be publicly available)
- Must be reproducible — all code in public GitHub repo
- Must pass edge deployment constraints (RTF ≤ 2.0)
- Model size < 1B parameters
- License: Apache 2.0 or MIT

---

## 8. RESOURCE REQUIREMENTS

| Resource | Needed? | Options |
|---|---|---|
| GPU for training | ✅ Yes | Kaggle T4 x2 (free), Google Colab, Lambda Labs |
| HuggingFace account | ✅ Yes | Upload model checkpoint |
| Kaggle account | ✅ Yes | Access dataset, submit |
| GitHub account | ✅ Yes | Public repo |
| Python env | ✅ Yes | requirements.txt provided |
| Test hardware | ⚠️ Recommended | Raspberry Pi 4 or Android phone |

---

## 9. CRITICAL SUCCESS FACTORS

To **beat** this hackathon, a winning team needs:

1. **Lowest overall WER** — This is the primary ranking metric
2. **Edge validation passes** — RTF ≤ 2.0 on ALL test files (many teams will fail here)
3. **Strong low-resource language performance** — Kalenjin, Dholuo will differentiate
4. **Novelty in approach** — Blog post must highlight innovation
5. **Complete submission package** — All 5 deliverables, on time
6. **Reproducibility** — Clean code, documented pipeline

---
