# 🏗️ ARCHITECTURE & FULL TECHNICAL PLAN — AfriVoices ASR

> **Project:** AfriVoices East Africa ASR Hackathon  
> **Deadline:** July 15, 2026  
> **Prize:** $1,000 USD  
> **Compute:** Kaggle T4 x2 (free)  
> **Repository:** GitHub (Apache 2.0)

---

## 1. HIGH-LEVEL ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        AFRIVOICES ASR SYSTEM                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐ │
│  │ RAW DATA │──▶│ PREPROCESSING│──▶│   TRAINING   │──▶│   EVALUATION    │ │
│  │ 6 langs  │   │   PIPELINE   │   │  Two Tracks  │   │ WER/CER/Coverage│ │
│  │ ~6000hrs │   │              │   │              │   │                  │ │
│  └──────────┘   └──────────────┘   └──────┬───────┘   └────────┬─────────┘ │
│                                           │                     │          │
│                          ┌────────────────┴─────────────────────┘          │
│                          ▼                                                  │
│                   ┌──────────────┐                                          │
│                   │   EDGE DEPLOY │                                         │
│                   │ CTranslate2   │                                         │
│                   │ INT8 / CPU    │                                         │
│                   │ RTF ≤ 2.0     │                                         │
│                   └──────────────┘                                          │
│                                                                             │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                      CONTINUOUS LAYER                                 │  │
│  │  Claude AI → Code Review · Bug Catching · Research · Docs · Scripts  │  │
│  │  Leader   → Submissions · Blog · Coordination · Timeline             │  │
│  │  Senior Dev → GitHub · Blog Site · Polish                            │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. DATA PIPELINE ARCHITECTURE

```
                         ┌─────────────────────┐
                         │   AfriVoices-KE      │
                         │   Dataset (Kaggle)    │
                         │                       │
                         │   6 Languages:        │
                         │   · Swahili  ~2979h   │
                         │   · Somali   ~1002h   │
                         │   · Kikuyu   ~754h    │
                         │   · Dholuo   ~723h    │
                         │   · Kalenjin ~521h    │
                         │   · 6th Lang ~???h    │
                         │                       │
                         │   Formats: WAV/FLAC   │
                         │   16kHz mono expected │
                         └──────────┬────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────┐
│                    PREPROCESSING PIPELINE                          │
│                                                                   │
│  STEP 1: SAFE AUDIO DECODE                                       │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ def safe_decode(audio_bytes):                                │ │
│  │     # Tony's base64 fix                                     │ │
│  │     if audio_bytes[:4] == b"UklG":                          │ │
│  │         audio_bytes = base64.b64decode(audio_bytes)         │ │
│  │     # Deep copy to prevent Arrow fork corruption            │ │
│  │     audio_bytes = bytes(bytearray(audio_bytes))             │ │
│  │     wav, sr = soundfile.read(io.BytesIO(audio_bytes))       │ │
│  │     if sr != 16000: wav = librosa.resample(wav, sr, 16000) │ │
│  │     return wav.astype(np.float32)                            │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                   │
│  STEP 2: FILTERING                                               │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ · Reject: duration < 0.5s or > 30.0s                        │ │
│  │ · Warn:   sample_rate != 16000 (auto-resample)              │ │
│  │ · Skip:   decode failures (log, continue)                   │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                   │
│  STEP 3: TEXT NORMALIZATION                                      │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ · Strip [cs]...[cs] markers (keep inner text)               │ │
│  │ · Strip [pause] markers                                     │ │
│  │ · Strip [unk] [noise] disfluency tokens                     │ │
│  │ · Lowercase                                                 │ │
│  │ · Normalize whitespace                                      │ │
│  │ · Skip rows that normalize to empty string                  │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                   │
│  STEP 4: FEATURE EXTRACTION (Log-Mel Spectrogram)                │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ · WhisperFeatureExtractor (80-channel log-mel)              │ │
│  │ · 25ms window, 10ms stride                                  │ │
│  │ · Normalize to zero-mean unit-variance per utterance        │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                   │
│  STEP 5: TOKENIZATION                                            │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ · WhisperTokenizer with language tokens:                    │ │
│  │     swahili  → sw   (native)                                │ │
│  │     somali   → so   (native)                                │ │
│  │     kalenjin → sw   (proxy: closest Bantu-family)           │ │
│  │     kikuyu   → sw   (proxy: Bantu family)                   │ │
│  │     dholuo   → sw   (proxy: Nilotic, shared region)         │ │
│  │     6th_lang → sw   (test sw vs en vs hi)                   │ │
│  │ · Labels: truncation=True, max_length=448                   │ │
│  │ · Skip rows with empty tokenized labels                     │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                   │
│  STEP 6: DATA AUGMENTATION (Training Only)                       │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ · SpecAugment: frequency mask (F=20, 2 masks)               │ │
│  │               time mask (T=40, 2 masks)                     │ │
│  │ · Speed Perturbation: 0.9x, 1.0x, 1.1x (on-the-fly)       │ │
│  │ · (Optional) Noise injection from MUSAN                     │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                   │
│  STEP 7: BATCHING                                                │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ · PyTorch DataLoader (NOT HF datasets — Arrow corrupts)      │ │
│  │ · num_workers=0 initially (avoids fork+pyarrow crash)       │ │
│  │ · Collate: pad spectrograms, pad labels to -100             │ │
│  │ · Batch size: 8 (T4 fp16) or 4 (Large on T4)                │ │
│  └─────────────────────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────┘
```

---

## 3. MODEL ARCHITECTURE — TWO TRACKS

### Track A: Whisper-medium LoRA (Best Accuracy)

```
┌──────────────────────────────────────────────────┐
│           TRACK A: MEDIUM LORA                    │
│                                                  │
│  Base: openai/whisper-medium (769M params)       │
│  OR: cdli/whisper-small-kenyan-swahili           │
│                                                  │
│  LoRA Adapter (PEFT)                             │
│  ┌────────────────────────────────────────────┐  │
│  │  r = 16                                    │  │
│  │  lora_alpha = 32                           │  │
│  │  Target Modules:                           │  │
│  │    · q_proj  (query projection)            │  │
│  │    · k_proj  (key projection)              │  │
│  │    · v_proj  (value projection)            │  │
│  │    · out_proj (output projection)          │  │
│  │    · fc1     (feed-forward layer 1)        │  │
│  │    · fc2     (feed-forward layer 2)        │  │
│  │  lora_dropout = 0.05                       │  │
│  │  task_type = "SEQ_2_SEQ_LM"  ⚠️ MUST SET  │  │
│  │                                            │  │
│  │  Trainable: ~15.7M / 769M = 2.04%         │  │
│  │  Adapter size: ~60 MB                      │  │
│  └────────────────────────────────────────────┘  │
│                                                  │
│  Training Config:                                │
│  · Optimizer: AdamW                              │
│  · LR: 1e-4 (T3 recipe)                          │
│  · Scheduler: linear warmup 500 steps → constant │
│  · Batch: 16 eff (8 × grad_accum=2)              │
│  · fp16: True (T4 no bf16)                       │
│  · Gradient checkpointing: True                   │
│  · Max steps: ~6000 (3 curriculum phases)         │
│                                                  │
│  PEFT BUG FIXES (Tony's findings):               │
│  · ✅ load_best_model_at_end=False                │
│  · ✅ Forward hook on encoder.conv1               │
│  · ✅ Subclass Seq2SeqTrainer for eval autocast   │
│  · ✅ bos_token_id ≠ decoder_start_token_id      │
│  · ✅ task_type="SEQ_2_SEQ_LM" in adapter_config │
└──────────────────────────────────────────────────┘
```

### Track B: Whisper-small Full Fine-tune (Guaranteed RTF)

```
┌──────────────────────────────────────────────────┐
│           TRACK B: SMALL FULL FT                  │
│                                                  │
│  Base: cdli/whisper-small-kenyan-swahili         │
│        (244M params, pre-tuned on Kenyan speech) │
│                                                  │
│  Full fine-tune (all weights trainable)           │
│                                                  │
│  Training Config:                                │
│  · Optimizer: AdamW                              │
│  · LR: 1e-5 (lower — full model is sensitive)     │
│  · Scheduler: linear warmup 500 steps             │
│  · Batch: 32 eff (16 × grad_accum=2)              │
│  · fp16: True                                     │
│  · Gradient checkpointing: True                   │
│  · Max steps: ~4000-6000                          │
│                                                  │
│  Model size: 244M → INT8 ~350MB → RTF < 1.5 ✅   │
└──────────────────────────────────────────────────┘
```

### Curriculum Learning Strategy (Both Tracks)

```
PHASE 1: Swahili + Somali  (2,000 steps)
  │  Languages with Whisper tokens
  │  Largest datasets — fastest convergence
  │  Mix: 70% Swahili, 30% Somali
  │
  ▼
PHASE 2: + Kikuyu + Dholuo  (2,000 steps)
  │  Mid-resource, no Whisper tokens
  │  Mix: 40% Sw, 20% So, 20% Ki, 20% Dh
  │
  ▼
PHASE 3: + Kalenjin + 6th  (2,000 steps)
  │  Lowest resource, hardest
  │  Mix: equal across all 6 languages
  │  Full training data
```

---

## 4. INFERENCE ARCHITECTURE

```
┌──────────────────────────────────────────────────────────────┐
│                   RECOMMENDED INFERENCE RECIPE               │
│                   (Tony Kipkemboi's Final Recipe)            │
│                                                              │
│  model.generate(                                             │
│      input_features,                                         │
│                                                              │
│      // Chunked long-form (FIXES the 30s window problem)    │
│      return_timestamps=True,                                │
│      chunk_length_s=30,          // 30s chunks              │
│      stride_length_s=(5,),       // 5s overlap              │
│                                                              │
│      // Hallucination suppression                           │
│      compression_ratio_threshold=1.35,                       │
│      temperature=0.0,             // Greedy first            │
│      temperature_fallback=0.4,    // Retry if compression fail│
│                                                              │
│      // Beam search                                         │
│      num_beams=5,                                           │
│                                                              │
│      // Language forcing                                     │
│      language="sw",                                         │
│      task="transcribe",                                     │
│  )                                                           │
│                                                              │
│  ⚠️ CRITICAL: Sequential decoding drops ~46% of words        │
│     on clips >30s. ALWAYS use chunked inference.             │
└──────────────────────────────────────────────────────────────┘
```

---

## 5. EDGE DEPLOYMENT PIPELINE

```
┌──────────────────────────────────────────────────────────────┐
│                  EDGE DEPLOYMENT PIPELINE                     │
│                                                              │
│  STEP 1: Model Conversion                                    │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ HuggingFace Whisper (.safetensors, fp16)               │ │
│  │         │                                              │ │
│  │         ▼                                              │ │
│  │ ct2-transformers-converter                             │ │
│  │   --model ./models/whisper-afrivoices-best             │ │
│  │   --output_dir ./models/whisper-afrivoices-ct2         │ │
│  │   --quantization int8                                  │ │
│  │         │                                              │ │
│  │         ▼                                              │ │
│  │ CTranslate2 model (~350MB INT8 for small)              │ │
│  │ CTranslate2 model (~1.2GB INT8 for medium)             │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  STEP 2: Edge Inference (faster-whisper)                     │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ model = WhisperModel(                                   │ │
│  │     model_path,                                         │ │
│  │     device="cpu",            // CPU ONLY               │ │
│  │     compute_type="int8",     // INT8 quantization       │ │
│  │     cpu_threads=4,           // Tuned for RPi 4         │ │
│  │     num_workers=2,                                      │ │
│  │ )                                                       │ │
│  │                                                         │ │
│  │ segments, info = model.transcribe(                      │ │
│  │     audio,                                              │ │
│  │     language=None,           // Auto-detect              │ │
│  │     beam_size=5,             // Balance accuracy/speed   │ │
│  │     vad_filter=True,         // Skip silence             │ │
│  │     vad_parameters=dict(                                │ │
│  │         min_silence_duration_ms=500,                    │ │
│  │         speech_pad_ms=200,                              │ │
│  │     ),                                                  │ │
│  │     without_timestamps=True, // Faster                  │ │
│  │ )                                                       │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  STEP 3: RTF Validation                                     │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ for each test file:                                     │ │
│  │     duration = len(audio) / 16000                       │ │
│  │     start = time.time()                                 │ │
│  │     transcript = model.transcribe(audio)                │ │
│  │     latency = time.time() - start                       │ │
│  │     rtf = latency / duration                            │ │
│  │     assert rtf <= 2.0, f"RTF {rtf} exceeds limit"      │ │
│  │                                                         │ │
│  │ Output: hardware_report.tsv                             │ │
│  │ Columns: audio_id | duration_s | latency_s | rtf        │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  EDGE TARGETS:                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ · Raspberry Pi 4 (8GB RAM): RTF < 1.5 (small)          │ │
│  │ · Android phone (8GB RAM):  RTF < 1.5 (small)          │ │
│  │ · x86 Laptop CPU:            RTF < 0.5 (both)          │ │
│  │ · Model size:                < 2GB (under 8GB RAM)     │ │
│  └────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## 6. EVALUATION ARCHITECTURE

```
┌──────────────────────────────────────────────────────────────┐
│                   EVALUATION PIPELINE                         │
│                                                              │
│  Metrics (computed per language):                            │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ WER (Word Error Rate)                                  │ │
│  │   = (S + D + I) / N × 100%                             │ │
│  │   Primary competition metric                           │ │
│  │   Target: <20% overall                                 │ │
│  │                                                         │ │
│  │ CER (Character Error Rate)                              │ │
│  │   = char_edit_distance / reference_chars × 100%         │ │
│  │   Better for agglutinative languages (Kalenjin!)        │ │
│  │   Correlates ~5pts better with human judgment           │ │
│  │                                                         │ │
│  │ Coverage (predicted / reference word count)             │ │
│  │   < 0.6 = severe truncation                            │ │
│  │   > 1.4 = over-generation (hallucination loop)         │ │
│  │   Target: 0.8 - 1.2                                    │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  Output Format:                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ Language    | n    | WER   | CER   | Coverage           │ │
│  │ ------------|------|-------|-------|----------          │ │
│  │ swahili     | 1200 | 12.3% | 5.1%  | 0.95              │ │
│  │ somali      | 800  | 18.7% | 8.2%  | 0.91              │ │
│  │ kikuyu      | 600  | 28.4% | 12.1% | 0.87              │ │
│  │ dholuo      | 550  | 31.2% | 14.5% | 0.84              │ │
│  │ kalenjin    | 400  | 38.1% | 18.3% | 0.79              │ │
│  │ 6th_lang    | 350  | 35.7% | 16.8% | 0.81              │ │
│  │ ------------|------|-------|-------|----------          │ │
│  │ OVERALL     | 3900 | 22.4% | 9.8%  | 0.88              │ │
│  └────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## 7. FILE STRUCTURE

```
afrivoices-east-africa-asr/
├── README.md                       # Project overview, quick start
├── LICENSE                         # Apache 2.0
├── CITATION.cff                    # How to cite
├── requirements.txt                # Python dependencies
│
├── notebooks/
│   ├── 00_eda.ipynb               # Dataset exploration
│   ├── 01_baseline_swahili.ipynb  # Track A/B Swahili baseline
│   ├── 02_multilingual.ipynb      # All 6 languages
│   └── 03_edge_benchmark.ipynb    # RTF profiling
│
├── scripts/
│   ├── prepare_data.py            # Preprocessing pipeline
│   ├── train_track_a.py           # Medium LoRA training
│   ├── train_track_b.py           # Small full FT training
│   ├── evaluate.py                # WER/CER/Coverage
│   ├── generate_submission.py     # submission.tsv
│   ├── benchmark_rtf.py           # hardware_report.tsv
│   └── utils.py                   # Shared utilities
│
├── configs/
│   ├── lora_config.py             # LoRA hyperparameters
│   ├── training_config.py         # Seq2SeqTrainingArguments
│   └── language_map.py            # Language token mapping
│
├── outputs/
│   ├── submission.tsv             # Final submission file
│   └── hardware_report.tsv        # RTF validation
│
├── models/                        # (gitignored, large files)
│   ├── whisper-afrivoices-best/   # Best checkpoint
│   └── whisper-afrivoices-ct2/    # CTranslate2 converted
│
├── docs/
│   ├── blog_post.pdf              # Competition blog post
│   ├── methodology.md             # Detailed methodology
│   └── results.md                 # Full results table
│
└── planning/                      # Our planning documents
    ├── COMPETITION_RESEARCH.md
    ├── BRAINSTORMING_IDEAS.md
    ├── FIRST_MEETING_GUIDE.md
    ├── STRATEGY_PRE_FINETUNED_BASE.md
    ├── TONY_KIPKEMBOI_ANALYSIS.md
    ├── WINNING_TEAM_PLAN.md
    ├── KANBAN_TICKETS.md
    ├── PLAN.md                    # ← THIS FILE
    └── CONNECTIONS.md             # ← TEAM CONNECTIONS
```

---

## 8. CRITICAL PATH (23-Day Schedule)

```
Day 1-2   ██ SETUP ██
          · Kaggle access, GitHub repo, environment
          · Dataset EDA, Tony's blog read by all
          · Claude: code review checklist
          
Day 3-6   ████ BASELINES ████
          · Track A: Med-LoRA Swahili only
          · Track B: Small-FT Swahili only
          · Evaluation scripts built
          · Compare tracks → pick architecture
          
Day 7-11  █████ FIRST SUBMIT █████
          · Both tracks: multilingual with curriculum
          · SpecAugment integrated
          · FIRST KAGGLE SUBMISSION 🚀
          · Language token sweep
          · Speed perturbation
          
Day 12-17 ██████ EDGE + OPTIMIZE ██████
          · CTranslate2 conversion
          · RTF benchmark (MUST PASS by Day 17)
          · N-gram LM training + fusion
          · Blog post first draft
          
Day 18-23 ██████ FINAL PUSH ██████
          · Ensemble candidates
          · Final hardware report
          · HuggingFace upload
          · Blog post final
          · GitHub polish
          · FINAL SUBMISSION (July 15)
```

---

## 9. DECISION TREE: Which Model to Submit?

```
                    ┌──────────────────┐
                    │ Train both tracks │
                    │  A: Med-LoRA     │
                    │  B: Small-FT     │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │ Compare WER      │
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        A >> B          A ≈ B          B >> A
        (A wins)        (tie)          (B wins)
              │              │              │
              ▼              ▼              ▼
    ┌─────────────┐  ┌──────────┐  ┌─────────────┐
    │ Test RTF on │  │ Submit B │  │ Submit B ✅ │
    │ Track A's   │  │ (safer)  │  │ (safer +    │
    │ medium model│  └──────────┘  │  better WER) │
    └──────┬──────┘                └─────────────┘
           │
    ┌──────▼──────┐
    │ RTF ≤ 2.0?  │
    └──┬──────┬───┘
       │ YES  │ NO
       ▼      ▼
  ┌────────┐ ┌─────────────┐
  │Submit A│ │Fallback to B│
  │ ✅     │ │Submit B ✅  │
  └────────┘ └─────────────┘
```

---

## 10. TONY KIPKEMBOI'S BUG FIXES — PRE-FLIGHT CHECKLIST

Run this before EVERY training launch:

```
[ ] base64 audio fix: check audio_bytes[:4] == b"UklG"
[ ] Deep copy bytes: bytes(bytearray(raw_bytes))
[ ] No HF datasets.Dataset for audio (Arrow corrupts)
[ ] num_workers=0 for first run
[ ] load_best_model_at_end=False (PEFT bug)
[ ] task_type="SEQ_2_SEQ_LM" in LoraConfig
[ ] Forward hook on encoder.conv1 (not enable_input_require_grads())
[ ] Subclass Seq2SeqTrainer wraps prediction_step in autocast
[ ] bos_token_id ≠ decoder_start_token_id check in collator
[ ] Labels: truncation=True, max_length=448
[ ] bf16=False on T4, fp16=True on T4
[ ] tokenizer=feature_extractor → processing_class=processor
[ ] generation_config set on BOTH PEFT wrapper AND base model
```

---

## 11. TEAM DEPENDENCY MAP

```
┌─────────────────────────────────────────────────────────────┐
│                     DEPENDENCY GRAPH                         │
│                                                             │
│  #001 Dataset  ─┬──▶ #004 EDA                               │
│                 │                                           │
│  #003 Env      ─┼──▶ #005 Preprocess ──▶ #006 Track A      │
│                 │                    ──▶ #007 Track B       │
│  #000 Infra    ─┤                         │                 │
│                 │                         ├──▶ #008 Eval    │
│  #002 Tony Blog─┘                         │                 │
│                                           ├──▶ #009 Submit  │
│                                           │         │       │
│                                           │    #012 Kaggle  │
│                                           │         │       │
│  #013 Lang Sweep ◀────────────────────────┤         │       │
│  #014 Data Aug   ◀────────────────────────┤         │       │
│  #015 N-gram LM  ◀────────────────────────┘         │       │
│                                                     │       │
│  #016 CTranslate2 ◀── best model ──────────────────┘       │
│  #017 RTF Bench   ◀── #016                                │
│  #020 Blog Post   ◀── results from all above               │
│  #023 HF Upload   ◀── best checkpoint                     │
│  #024 Final Submit ◀── ALL                                 │
└─────────────────────────────────────────────────────────────┘
```

---
