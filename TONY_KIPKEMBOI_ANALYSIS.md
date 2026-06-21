# 🔬 Tony Kipkemboi's Kalenjin LoRA Experiment — Full Analysis & Borrowing Guide

> **Source:** https://tonykipkemboi.com/blog/fine-tuning-whisper-kalenjin  
> **Author:** Tony Kipkemboi — native Kalenjin speaker, independent ML engineer  
> **Date:** April 27, 2026  
> **Cost:** ~$25 total on Modal GPUs  
> **Status:** Complete, open-source (MIT license), published on HuggingFace

---

## 📊 WHAT HE ACHIEVED

| Milestone | Data | LoRA Targets | GPU | WER (Scripted) | Cost |
|---|---|---|---|---|---|
| Zero-shot | 0 (vanilla Whisper) | — | — | **124%** | $0 |
| T1 Smoke | 4K clips | q, v | A10G | **68.8%** | $0.55 |
| T2 | 20K clips | q,k,v,out,fc1,fc2 | A100 | **60.5%** | ~$2 |
| **T3 Best** | **All 41 scripted shards** | q,k,v,out,fc1,fc2 | A100 | **56.20%** | ~$10 |
| T4 probes | 40 unscripted | q,k,v,out,fc1,fc2 | A100 | flat (regression) | ~$11 |

**On HuggingFace:**
- `Tonykip/whisper-kalenjin-lora-v3-turbo` — 50 MB LoRA adapter
- `Tonykip/whisper-kalenjin-v3-turbo` — 1.6 GB merged model

---

## 🧬 THE RECIPE WE CAN DIRECTLY BORROW

### 1. Model Choice: `whisper-large-v3-turbo` + LoRA

Tony used **large-v3-turbo (809M params)** — NOT small, NOT medium. This is a bold choice:

| Model | Params | Under 1B? | RTF Risk? |
|---|---|---|---|
| Whisper-small | 244M | ✅ | Low |
| Whisper-medium | 769M | ✅ | Medium |
| **Whisper-large-v3-turbo** | **809M** | ✅ | **Higher — test early!** |

> ⚠️ **Critical note for the hackathon:** Tony used large-v3-turbo because he was doing a solo project with no RTF constraint. WE have an RTF ≤ 2.0 deadline. We must **benchmark RTF on CPU** before committing to large-v3-turbo. If RTF fails, fall back to whisper-medium (769M).

### 2. LoRA Configuration (Tony's Final, Most Effective)

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,                              # Rank — higher = more capacity
    lora_alpha=32,                     # Usually 2x r
    target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    # Started with just q,v → expanded to all 6 for T2/T3
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_2_SEQ_LM",          # ⚠️ Must set explicitly!
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
# Trainable: ~15.7M / 809M = 1.94%
```

**Key insight:** Expanding LoRA targets from `q,v` → `q,k,v,out,fc1,fc2` gave 8+ WER points improvement. Start with the full set.

### 3. Language Token: Use `sw` (Swahili)

```python
# Kalenjin is NOT in Whisper's 99 languages
# Use Swahili as closest Bantu-family proxy
processor = WhisperProcessor.from_pretrained(
    MODEL_NAME,
    language="sw",
    task="transcribe"
)

# For unsupported languages in our pipeline:
WHISPER_LANG_MAP = {
    "swahili":  "sw",   # ✅ Supported
    "somali":   "so",   # ✅ Supported
    "kalenjin": "sw",   # Proxy: Swahili (phonetically closest)
    "kikuyu":   "sw",   # Proxy: Swahili (Bantu family)
    "dholuo":   "sw",   # Proxy: Swahili (Nilotic, shared region)
    # 6th language — test sw vs en vs hi
}
```

### 4. Training Hyperparameters (Tony's T3 Configuration)

```python
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-kalenjin-lora",
    per_device_train_batch_size=16,       # A100 can handle this
    gradient_accumulation_steps=2,        # Effective batch = 32
    learning_rate=1e-4,                   # ⚠️ T3 used 1e-4 (higher than typical)
    warmup_steps=500,
    max_steps=10000,                      # ~2 epochs on all scripted data
    fp16=False,                           # ⚠️ He used bf16 on A100
    bf16=True,                            # A100 supports bf16 (T4 does NOT!)
    gradient_checkpointing=True,
    evaluation_strategy="steps",
    eval_steps=500,
    save_steps=500,
    logging_steps=25,
    load_best_model_at_end=False,         # ⚠️ BROKEN with PEFT!
    predict_with_generate=True,
    generation_max_length=225,
    metric_for_best_model="wer",
    greater_is_better=False,
)
```

> ⚠️ **Kaggle T4 warning:** T4 GPUs do NOT support bf16. Use `fp16=True` instead. Also, batch size may need reduction to 8 or 4.

### 5. THE RECOMMENDED INFERENCE RECIPE (Most Critical Section)

This is the part Tony discovered LATE and it reshaped all his numbers:

```python
# DON'T do sequential decoding on long audio:
# transcript = model.generate(input_features)  # Drops 46% of words!

# DO chunked long-form inference:
result = model.generate(
    input_features,
    # Chunked long-form (fixes the 30s encoder window):
    return_timestamps=True,              # Required for chunking
    chunk_length_s=30,                   # Process in 30s chunks
    stride_length_s=(5,),                # 5s overlap between chunks
    
    # Hallucination mitigation:
    compression_ratio_threshold=1.35,    # Detect repetition loops
    temperature=0.0,                     # Greedy first
    temperature_fallback=0.4,            # If compression fails, retry
    
    # Beam search:
    num_beams=5,
    
    # Language:
    language="sw",
    task="transcribe",
)
```

**This alone improved coverage from 68% → 91% and dropped WER significantly.**

### 6. The PEFT Bugs You WILL Hit (And How to Fix Them)

#### Bug 1: `load_best_model_at_end=True` silently broken
```python
# ❌ Don't do this:
training_args = Seq2SeqTrainingArguments(
    load_best_model_at_end=True,  # PEFT doesn't save model.safetensors
)

# ✅ Do this instead:
training_args = Seq2SeqTrainingArguments(
    load_best_model_at_end=False,
)
# Then manually pick best checkpoint after training:
# Look at eval WER at each checkpoint, load the best one
```

#### Bug 2: bf16 eval crash
```python
from torch import autocast

class SafeWhisperTrainer(Seq2SeqTrainer):
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Wrap generate() in autocast to match bf16 training
        with autocast("cuda", dtype=torch.bfloat16):
            return super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys
            )

# Or for fp16 on T4:
# with autocast("cuda", dtype=torch.float16):
```

#### Bug 3: `enable_input_require_grads()` hooks wrong module
```python
# ❌ Standard PEFT way — FAILS on Whisper:
model.enable_input_require_grads()

# ✅ Whisper-specific fix:
def make_inputs_require_grad(module, input, output):
    output.requires_grad_(True)

model.model.encoder.conv1.register_forward_hook(make_inputs_require_grad)
```

#### Bug 4: base64-encoded audio in dataset
```python
# Some audio bytes are base64-encoded (starts with UklG instead of RIFF)
import base64

def safe_decode_audio(audio_bytes):
    if audio_bytes[:4] == b"UklG":  # base64 of "RIFF"
        audio_bytes = base64.b64decode(audio_bytes)
    return audio_bytes
```

#### Bug 5: Arrow binary corruption with DataLoader workers
```python
# Force deep copy of audio bytes before DataLoader:
audio_bytes = bytes(bytearray(raw_bytes))  # CPython allocates new memory
```

#### Bug 6: HF datasets `.map()` corrupts binary
```python
# ❌ Don't use HuggingFace datasets for audio bytes:
dataset = Dataset.from_list([{"audio_bytes": ...}])
dataset = dataset.map(decode_fn)  # Arrow cache corrupts bytes

# ✅ Use plain PyTorch Dataset subclass:
class AudioDataset:
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): 
        return decode_audio(self.samples[idx]["audio_bytes"])
```

### 7. Text Normalization (Crucial for Unscripted Data)

```python
import re

def normalize_transcript(text: str) -> str:
    """Strip [cs] markup, [pause] tokens, normalize punctuation."""
    # Remove code-switch markers but keep inner text
    text = re.sub(r'\[cs\](.*?)\[cs\]', r'\1', text)
    # Remove pause markers
    text = re.sub(r'\[pause\]', '', text)
    # Remove disfluency markers
    text = re.sub(r'\[.*?\]', '', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Lowercase
    text = text.lower()
    return text
```

### 8. Use Both WER AND CER + Coverage

```python
from jiwer import wer, cer

def evaluate_full(predictions, references):
    return {
        "wer": wer(references, predictions),
        "cer": cer(references, predictions),
        "coverage": sum(len(p.split()) for p in predictions) / 
                    sum(len(r.split()) for r in references),
    }

# For Kalenjin specifically:
# CER tracks human judgment ~5 points better than WER
# Coverage < 0.6 = severe truncation problem
```

---

## 🧭 HOW WE ADAPT THIS FOR THE HACKATHON

### What We Can Copy Directly:

| Element | Copy? | Notes |
|---|---|---|
| LoRA config (r=16, all 6 targets) | ✅ YES | Proven optimal for his setup |
| sw language token for unsupported langs | ✅ YES | His finding, extensively tested |
| Chunked inference recipe | ✅ YES | This alone is worth 15+ WER points |
| base64 audio fix | ✅ YES | Same dataset — same bug |
| Text normalizer | ✅ YES | Strip [cs]/[pause] markers |
| CER + Coverage metrics | ✅ YES | Better diagnostics than WER alone |
| bf16/fp16 eval fix | ✅ YES | Subclass Seq2SeqTrainer |
| PEFT load_best fix | ✅ YES | Manual checkpoint selection |
| DataLoader + Arrow fixes | ✅ YES | Avoid HF datasets for audio bytes |

### What We Need to Adapt:

| Element | Tony's Approach | Our Adaptation |
|---|---|---|
| **Model** | Large-v3-turbo (809M) | Medium (769M) if RTF constraint tight; large-v3-turbo if RTF passes |
| **Languages** | Kalenjin only | 6 languages with curriculum learning |
| **Base model** | Vanilla Whisper-large-v3-turbo | **Pre-fine-tuned cdli/whisper-small-kenyan-swahili** for better starting point |
| **GPU** | A100 (bf16) | Kaggle T4 (fp16) — batch size must drop to 8 |
| **Scale** | ~10K steps on 41 shards | ~4-6K steps with 6 languages × merging |
| **Dialect handling** | Kipsigis vs Nandi stratification | Per-language dialect stratification for all 6 |
| **LM fusion** | Not used | Add N-gram LM for low-resource languages |
| **Edge deploy** | Not needed | CTranslate2 + faster-whisper INT8 |

### Our Winning Pipeline (Merging Both Approaches):

```
┌──────────────────────────────────────────────────────────────┐
│                                                              │
│  BASE: cdli/whisper-small-kenyan-swahili (pre-tuned)        │
│        OR whisper-medium (769M) with LoRA                    │
│                                                              │
│  TECHNIQUES (directly from Tony):                            │
│    ✅ LoRA r=16, targets q/k/v/out/fc1/fc2                  │
│    ✅ sw token for Kalenjin, Kikuyu, Dholuo                  │
│    ✅ Chunked inference (30s chunks, 5s stride)             │
│    ✅ Beam=5, compression_ratio_threshold=1.35              │
│    ✅ Text normalization ([cs]/[pause] strip)               │
│    ✅ CER + Coverage metrics alongside WER                  │
│    ✅ All PEFT bug fixes documented above                   │
│                                                              │
│  TECHNIQUES (our additions):                                 │
│    ✅ Curriculum learning across 6 languages                 │
│    ✅ SpecAugment + speed perturbation                      │
│    ✅ N-gram LM shallow fusion                              │
│    ✅ CTranslate2 INT8 edge conversion                      │
│    ✅ Dialect stratification per language                   │
│                                                              │
│  EXPECTED: 15-25% overall WER, RTF < 1.5, $0 budget        │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## 📊 TONY'S FULL METRICS TABLE (Reference)

| Model | Scripted WER | Scripted CER | Unscripted WER (B5-chunk norm) | Unscripted CER (B5-chunk norm) |
|---|---|---|---|---|
| Zero-shot (large-v3-turbo) | 124% | — | — | — |
| T1 smoke (4K, q/v only) | 68.8% | — | — | — |
| T2 best (20K, 6 targets) | 60.5% | — | — | — |
| **T3 best (all scripted)** | **56.20%** | — | **65.56%** | **21.10%** |

**Per-dialect (T3, B5-chunk, normalized):**
| Dialect | Samples | WER | CER |
|---|---|---|---|
| Kipsigis | 156 | 65.51% | 21.40% |
| Nandi | 42 | 66.08% | 20.21% |

**Per-dialect (T4c, B5-chunk, normalized):**
| Dialect | Samples | WER | CER |
|---|---|---|---|
| Kipsigis | 156 | 79.14% | 34.62% |
| Nandi | 42 | 56.99% | 26.32% |

---

## ⚡ LESSONS LOG (Direct From Tony — Read These Before Running ANYTHING)

1. **"Read the script before you run it."** — Dtype mismatch costs money.
2. **HF `datasets.Dataset` + `.map()` mangles binary audio.** — Use plain PyTorch Dataset.
3. **DataLoader workers + soundfile + pyarrow fork poorly.** — Use `num_workers=0`.
4. **`load_best_model_at_end=True` is silently broken with PEFT.** — Pick best manually.
5. **Two reviewers beat one.** — Code review your training script with fresh eyes.
6. **Whisper's `enable_input_require_grads()` hooks the wrong module.** — Forward hook on `encoder.conv1`.
7. **bf16 autocast wraps training, NOT `generate()`.** — Subclass Seq2SeqTrainer.
8. **Whisper's `bos_token_id` ≠ `decoder_start_token_id`.** — Check both in collator.
9. **First samples lie. Query the metadata column.** — Random sampling can land in domain pockets.
10. **Language-token choice for unseen languages is a free hyperparameter.** — Test `sw` vs `en` vs `hi`.

---

## 🔗 KEY LINKS FROM TONY'S WORK

| Resource | URL |
|---|---|
| LoRA adapter | https://huggingface.co/Tonykip/whisper-kalenjin-lora-v3-turbo |
| Merged model | https://huggingface.co/Tonykip/whisper-kalenjin-v3-turbo |
| Training code | https://github.com/Tonykip/whisper-kalenjin (inferred) |
| Vaibhavs10 fast-whisper (reference) | https://github.com/Vaibhavs10/fast-whisper-finetuning |
| PEFT 0.13.2 release notes | https://github.com/huggingface/peft/releases |
