# 📋 KANBAN BOARD — AfriVoices ASR Hackathon Tickets

> **How to use:** Copy these into GitHub Projects, Trello, Notion, or Linear.  
> **Columns:** 🔵 Backlog → 🟡 Ready → 🟢 In Progress → 🟣 Review → ✅ Done  
> **Swimlanes:** Phase 0 · Phase 1 · Phase 2 · Phase 3 · Phase 4 · Continuous  
> **Labels:** `P0-critical` `P1-high` `P2-medium` `P3-nice-to-have` `ml` `data` `edge` `docs` `ops`

---

## 🟢 READY TO PICK UP (Priority Order — Start Here)

---

### TICKET #000 — [OPS] Team Infrastructure Setup
```
Priority: P0-CRITICAL ⚡
Label: ops
Owner: Leader
Depends on: Nothing
Estimate: 2 hours
```
**Description:**
Set up everything the team needs to collaborate.

**Tasks:**
- [ ] Create GitHub organization or repo: `afrivoices-east-africa-asr`
- [ ] License: Apache 2.0
- [ ] Add all team members as collaborators
- [ ] Create WhatsApp/Discord group
- [ ] Create shared Google Drive folder
- [ ] Create Google Sheet for experiment tracking (use template from plan)
- [ ] Pin key links in chat (competition URL, Tony's blog, our docs)

**Acceptance Criteria:**
- Everyone can push to GitHub
- Everyone is in chat group
- Experiment sheet is empty and ready

---

### TICKET #001 — [OPS] Kaggle Access + Dataset Download
```
Priority: P0-CRITICAL ⚡
Label: ops
Owner: All members individually
Depends on: Nothing
Estimate: 1 hour each
```
**Description:**
Everyone needs Kaggle access and the dataset downloaded.

**Tasks:**
- [ ] Create/verify Kaggle account
- [ ] Accept competition rules at: https://www.kaggle.com/competitions/afri-voices-east-africa-asr-hackathon
- [ ] Verify phone number if required
- [ ] Download AfriVoices-KE dataset to Kaggle notebook
- [ ] Confirm dataset size (~6,000 hours across all languages)
- [ ] Note the 6th language (verify which language it is)

**Acceptance Criteria:**
- Dataset visible in Kaggle notebook input directory
- Team knows what the 6th language is
- Dataset size confirmed

---

### TICKET #002 — [ML] Read Tony Kipkemboi's Blog Post + Summarize
```
Priority: P0-CRITICAL ⚡
Label: ml, research
Owner: Everyone (mandatory reading)
Depends on: Nothing
Estimate: 1.5 hours
```
**Description:**
Read the complete Kalenjin LoRA experiment at https://tonykipkemboi.com/blog/fine-tuning-whisper-kalenjin

**Tasks:**
- [ ] Read full blog post (67 min read)
- [ ] Note the 10 PEFT bugs he found
- [ ] Note the recommended inference recipe (chunked, beam=5, compression_ratio_threshold=1.35)
- [ ] Note his LoRA config (r=16, targets: q,k,v,out,fc1,fc2)
- [ ] Note language token strategy (sw for Kalenjin)
- [ ] Note base64 audio bug fix
- [ ] Note CER + Coverage metrics
- [ ] One person: write 1-page summary in shared doc

**Acceptance Criteria:**
- Every team member can explain Tony's approach in 2 minutes
- Summary doc shared

---

### TICKET #003 — [OPS] Kaggle Notebook Environment Setup
```
Priority: P0-CRITICAL ⚡
Label: ops, ml
Owner: YOU (Python lead) + Claude review
Depends on: #001
Estimate: 2 hours
```
**Description:**
Create the working Kaggle notebook with all dependencies.

**Tasks:**
- [ ] Create new Kaggle notebook
- [ ] Add AfriVoices dataset as input
- [ ] Set accelerator to GPU T4 x2
- [ ] Install all requirements:
```bash
!pip install torch torchaudio transformers datasets accelerate evaluate jiwer
!pip install librosa soundfile faster-whisper ctranslate2
!pip install peft bitsandbytes wandb
```
- [ ] Verify imports work
- [ ] Test GPU detection (`torch.cuda.is_available()`)
- [ ] Test whisper-small loads without error
- [ ] Set persistence to save variables and files
- [ ] Commit notebook to GitHub

**Acceptance Criteria:**
- `import torch; print(torch.cuda.get_device_name(0))` shows T4
- `WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")` succeeds
- Notebook saved to GitHub

---

### TICKET #004 — [DATA] Dataset EDA (Exploratory Data Analysis)
```
Priority: P0-CRITICAL ⚡
Label: data
Owner: ML Engineer #2
Depends on: #001, #003
Estimate: 4 hours
```
**Description:**
Understand the dataset before training anything.

**Tasks:**
- [ ] Load all manifests (train.tsv, dev.tsv, test.tsv)
- [ ] Language distribution: hours per language, clip count per language
- [ ] Duration distribution: histogram, min, max, mean, median
- [ ] Identify the 6th language
- [ ] Sample rate check: confirm all audio is 16kHz or needs resampling
- [ ] Audio format check: WAV vs FLAC, mono vs stereo
- [ ] Transcript analysis: average word count, vocabulary size per language
- [ ] Check for dialect labels in metadata
- [ ] Check for `[cs]` and `[pause]` markers in transcripts
- [ ] Run Tony's base64 detector on a sample of audio files
- [ ] Identify any domain labels (Healthcare, Agriculture, etc.)
- [ ] Create visualizations (bar charts, histograms)
- [ ] Push EDA notebook to GitHub

**Acceptance Criteria:**
- EDA notebook pushed with all statistics
- Team knows exact data profile
- 6th language identified
- base64-encoded audio count estimated

---

### TICKET #005 — [DATA] Preprocessing Pipeline
```
Priority: P0-CRITICAL ⚡
Label: data
Owner: YOU + Claude code review
Depends on: #004
Estimate: 4 hours
```
**Description:**
Build the data preprocessing pipeline that feeds training.

**Tasks:**
- [ ] Create `scripts/prepare_data.py`
- [ ] Implement `safe_decode_audio()` with base64 fix:
```python
def safe_decode_audio(audio_bytes):
    if audio_bytes[:4] == b"UklG":
        audio_bytes = base64.b64decode(audio_bytes)
    # Force deep copy to avoid Arrow fork corruption
    audio_bytes = bytes(bytearray(audio_bytes))
    return audio_bytes
```
- [ ] Implement normalize_transcript() to strip [cs] and [pause]
- [ ] Filter invalid audio (<0.5s, >30s)
- [ ] Create PyTorch Dataset class (NOT HF datasets — avoids Arrow corruption):
```python
class AfriVoicesDataset:
    def __init__(self, manifest_path, data_root, sample_rate=16000):
        ...
    def __len__(self): ...
    def __getitem__(self, idx): ...  # Returns mel features + tokenized labels
```
- [ ] Add SpecAugment option (time + frequency masking)
- [ ] Add speed perturbation option (0.9x, 1.0x, 1.1x)
- [ ] Add language token mapping:
```python
LANG_TOKEN = {
    "swahili": "sw", "somali": "so",
    "kalenjin": "sw", "kikuyu": "sw", "dholuo": "sw",
}
```
- [ ] Create train/val split
- [ ] Test with a small batch end-to-end

**Acceptance Criteria:**
- `prepare_data.py` loads 100 clips without error
- Base64 audio correctly decoded
- [cs] markers stripped from transcripts
- PyTorch DataLoader works with batch_size=8

---

### TICKET #006 — [ML] Track A: Whisper-medium LoRA Baseline — Swahili Only
```
Priority: P1-HIGH
Label: ml, track-a
Owner: ML Engineer #1
Depends on: #003, #005
Estimate: 4 hours
```
**Description:**
First training run. Single language, fast feedback loop.

**Tasks:**
- [ ] Load `openai/whisper-medium` (769M params)
- [ ] OR try `cdli/whisper-small_finetuned_kenyan_swahili_nonstandard_speech_v1.0` first
- [ ] Configure LoRA:
```python
LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    lora_dropout=0.05,
    task_type="SEQ_2_SEQ_LM",  # MUST set this!
)
```
- [ ] Apply Tony's fixes:
  - [ ] Forward hook on `encoder.conv1` (not `enable_input_require_grads()`)
  - [ ] `load_best_model_at_end=False` (PEFT bug)
  - [ ] Subclass Seq2SeqTrainer for autocast in `prediction_step`
- [ ] Train on Swahili only (2,979 hrs — fastest convergence)
- [ ] 500-1000 steps, learning_rate=1e-4
- [ ] fp16=True (Kaggle T4 doesn't support bf16)
- [ ] batch_size=8, gradient_accumulation_steps=4
- [ ] Evaluate WER on Swahili dev set
- [ ] Record results in experiment tracker

**Acceptance Criteria:**
- Training completes without crash
- Swahili WER < 25%
- Model checkpoint saved

---

### TICKET #007 — [ML] Track B: Whisper-small Full Fine-tune — Swahili Only
```
Priority: P1-HIGH
Label: ml, track-b
Owner: ML Engineer #2
Depends on: #003, #005
Estimate: 4 hours
```
**Description:**
Parallel track using Whisper-small. Full fine-tune (no LoRA).

**Tasks:**
- [ ] Load `cdli/whisper-small_finetuned_kenyan_swahili_nonstandard_speech_v1.0` (pre-fine-tuned!)
- [ ] Full fine-tune (not LoRA) on Swahili only
- [ ] learning_rate=1e-5, batch_size=16, gradient_accum=2
- [ ] fp16=True
- [ ] 2000-3000 steps
- [ ] Evaluate WER on Swahili dev set
- [ ] Compare with Track A (#006) results

**Acceptance Criteria:**
- Training completes without crash
- Swahili WER recorded
- Track A vs Track B comparison documented

---

### TICKET #008 — [ML] Evaluation Script (WER + CER + Coverage)
```
Priority: P1-HIGH
Label: ml
Owner: YOU
Depends on: #005
Estimate: 3 hours
```
**Description:**
Build the evaluation pipeline. Must compute WER, CER, and coverage per language.

**Tasks:**
- [ ] Create `scripts/evaluate.py`
- [ ] Implement chunked inference (Tony's recommended recipe):
```python
result = model.generate(
    input_features,
    return_timestamps=True,
    chunk_length_s=30,
    stride_length_s=(5,),
    num_beams=5,
    compression_ratio_threshold=1.35,
    temperature=0.0,
    temperature_fallback=0.4,
    language="sw",
    task="transcribe",
)
```
- [ ] Compute WER, CER, Coverage per language
- [ ] Compute per-dialect if labels available
- [ ] Output formatted table
- [ ] Test with baseline model on 10 samples

**Acceptance Criteria:**
- WER, CER, Coverage computed correctly
- Per-language breakdown works
- Chunked inference doesn't crash
- Output format matches example

---

### TICKET #009 — [ML] Submission TSV Generator
```
Priority: P1-HIGH
Label: ml, ops
Owner: YOU
Depends on: #008
Estimate: 2 hours
```
**Description:**
Generate the Kaggle submission file.

**Tasks:**
- [ ] Create `scripts/generate_submission.py`
- [ ] Load test audio files
- [ ] Run inference with chunked recipe
- [ ] Output tab-separated: `audio_id \t transcript`
- [ ] Validate format (no extra columns, correct separator)
- [ ] Test with 10 samples

**Acceptance Criteria:**
- `submission.tsv` generated
- Format matches competition spec
- Pipeline runs end-to-end on 10 test files

---

### TICKET #010 — [ML] Track A: Multilingual Training — All 6 Languages
```
Priority: P1-HIGH
Label: ml, track-a
Owner: ML Engineer #1
Depends on: #006, #008
Estimate: 5 hours
```
**Description:**
Scale up Track A to all 6 languages with curriculum learning.

**Tasks:**
- [ ] Phase 1: Swahili + Somali (both have Whisper tokens) — 2000 steps
- [ ] Phase 2: Add Kikuyu + Dholuo — 2000 steps
- [ ] Phase 3: Add Kalenjin + 6th language — 2000 steps
- [ ] Mix ratios: equal sampling across languages
- [ ] Use SpecAugment throughout
- [ ] Evaluate after each phase
- [ ] Record per-language WER after each phase
- [ ] Save best checkpoint

**Acceptance Criteria:**
- Training completes all 3 phases
- Per-language WER recorded for each phase
- Best checkpoint identified
- WER < 30% on Swahili, < 50% on Kalenjin

---

### TICKET #011 — [ML] Track B: Multilingual Training — All 6 Languages
```
Priority: P1-HIGH
Label: ml, track-b
Owner: ML Engineer #2
Depends on: #007, #008
Estimate: 5 hours
```
**Description:**
Scale up Track B to all 6 languages.

**Tasks:**
- [ ] Same curriculum phases as #010
- [ ] Full fine-tune with SpecAugment
- [ ] Compare results with Track A
- [ ] Determine which track produces better WER

**Acceptance Criteria:**
- Per-language WER recorded
- Track A vs Track B final comparison
- Decision: which model architecture to pursue

---

### TICKET #012 — [OPS] First Kaggle Submission
```
Priority: P0-CRITICAL ⚡
Label: ops
Owner: Leader
Depends on: #009, #010, #011
Estimate: 1 hour
```
**Description:**
Submit our first results to the Kaggle leaderboard.

**Tasks:**
- [ ] Pick best model from Track A vs Track B
- [ ] Run submission generator on test set
- [ ] Upload `submission.tsv` to Kaggle
- [ ] Screenshot leaderboard position
- [ ] Share results with team
- [ ] Note where we rank

**Acceptance Criteria:**
- Submission accepted by Kaggle
- Leaderboard position known
- Team debriefed on results

---

## 🟡 BACKLOG (Pick up after first submission)

---

### TICKET #013 — [ML] Language Token Sweep
```
Priority: P2-MEDIUM
Label: ml
Owner: Any ML team member
Depends on: #010, #011
Estimate: 3 hours
```
**Description:**
Test different language tokens for unsupported languages.

**Tasks:**
- [ ] For each unsupported language (Kalenjin, Dholuo, Kikuyu, 6th):
  - [ ] Test with `sw` (Swahili — current default)
  - [ ] Test with `en` (English)
  - [ ] Test with `hi` (Hindi — Tony's alternative suggestion)
  - [ ] Test with no language token (auto-detect)
- [ ] Run on 50 samples each
- [ ] Record WER for each combination
- [ ] Pick best token per language

**Acceptance Criteria:**
- Best language token identified for each unsupported language
- WER improvement documented (or confirmation that `sw` is best)

---

### TICKET #014 — [DATA] Data Augmentation Expansion
```
Priority: P2-MEDIUM
Label: data
Owner: ML Engineer #2
Depends on: #005
Estimate: 3 hours
```
**Description:**
Add more augmentation types beyond SpecAugment.

**Tasks:**
- [ ] Speed perturbation (0.9x, 1.0x, 1.1x)
- [ ] Add to preprocessing pipeline
- [ ] Test: does training with speed perturbation improve WER?
- [ ] (Optional) Background noise mixing from MUSAN dataset
- [ ] (Optional) Room impulse response convolution

**Acceptance Criteria:**
- Speed perturbation integrated and tested
- WER comparison: with vs without speed perturbation

---

### TICKET #015 — [ML] N-gram Language Model Training
```
Priority: P2-MEDIUM
Label: ml
Owner: Any ML team member
Depends on: #005
Estimate: 4 hours
```
**Description:**
Train per-language N-gram LMs for shallow fusion decoding.

**Tasks:**
- [ ] Extract all transcripts per language from training data
- [ ] Train 5-gram KenLM model per language
- [ ] Integrate LM score into beam search decoding
- [ ] Test WER with LM fusion vs without
- [ ] Focus on Kalenjin and the 6th language (lowest resource)

**Acceptance Criteria:**
- At least 1 LM trained (Kalenjin)
- WER comparison with/without LM fusion
- LM fusion doesn't break RTF constraint

---

### TICKET #016 — [EDGE] CTranslate2 Model Conversion
```
Priority: P1-HIGH
Label: edge
Owner: YOU
Depends on: #010 or #011 (best model)
Estimate: 2 hours
```
**Description:**
Convert best model to CTranslate2 format for edge deployment.

**Tasks:**
- [ ] Install ctranslate2
- [ ] Convert model:
```bash
ct2-transformers-converter \
  --model ./models/whisper-afrivoices-best \
  --output_dir ./models/whisper-afrivoices-ct2 \
  --quantization int8
```
- [ ] Verify model size (< 500MB for small, < 1.5GB for medium)
- [ ] Test inference with faster-whisper
- [ ] Measure CPU latency on your laptop

**Acceptance Criteria:**
- CTranslate2 model loads with faster-whisper
- Inference produces text (even if slow initially)
- Model size confirmed under limits

---

### TICKET #017 — [EDGE] RTF Benchmark + Optimization
```
Priority: P0-CRITICAL ⚡
Label: edge
Owner: YOU
Depends on: #016
Estimate: 5 hours
```
**Description:**
Measure and optimize Real-Time Factor on CPU.

**Tasks:**
- [ ] Create `scripts/benchmark_rtf.py`
- [ ] Run inference on all test files with faster-whisper
- [ ] Measure: audio_duration, latency, RTF
- [ ] Enable VAD filter (`vad_filter=True`)
- [ ] Tune cpu_threads (try 2, 4, 8)
- [ ] Tune beam_size (try 1, 3, 5)
- [ ] If RTF > 2.0 on medium, switch to small model
- [ ] Output `hardware_report.tsv`
- [ ] TRACK: RTF for EVERY file

**Acceptance Criteria:**
- RTF ≤ 2.0 for ALL test files
- `hardware_report.tsv` generated
- If RTF fails, fallback model identified and tested

---

### TICKET #018 — [ML] Pseudo-Labeling Pipeline (Stretch)
```
Priority: P3-NICE-TO-HAVE
Label: ml, data
Owner: Any ML team member
Depends on: #010 (best model)
Estimate: 6 hours
```
**Description:**
Use best model to label unlabeled East African speech, retrain on expanded data.

**Tasks:**
- [ ] Find public East African speech data (YouTube, VOA, local radio archives)
- [ ] Transcribe with best model
- [ ] Filter high-confidence predictions (coverage > 0.8, compression_ratio < 1.4)
- [ ] Add pseudo-labeled data to training set
- [ ] Retrain and compare WER

**Acceptance Criteria:**
- At least 100 new training samples added
- WER comparison with/without pseudo-labeling
- (Can be skipped if time runs out)

---

### TICKET #019 — [ML] Ensemble Candidates
```
Priority: P2-MEDIUM
Label: ml
Owner: ML #1 + ML #2
Depends on: #010, #011, #015
Estimate: 5 hours
```
**Description:**
Train 2-3 model variants and ensemble their predictions.

**Tasks:**
- [ ] Variant A: Best Track A model
- [ ] Variant B: Best Track B model
- [ ] Variant C: Same as A but different random seed
- [ ] Implement ROVER or simple majority voting
- [ ] Combine predictions on test set
- [ ] Compare ensemble WER vs single model

**Acceptance Criteria:**
- Ensemble WER better than best single model
- (If not, submit best single model)

---

### TICKET #020 — [OPS] Blog Post — First Draft
```
Priority: P1-HIGH
Label: docs
Owner: Leader + Senior Dev
Depends on: #010, #011 (have numbers)
Estimate: 8 hours total
```
**Description:**
Write the technical blog post / workshop paper.

**Sections:**
- [ ] **Introduction:** Why East African ASR matters, the problem
- [ ] **Dataset:** AfriVoices-KE overview, language distribution, challenges
- [ ] **Methodology:** Model architecture, LoRA, curriculum learning, data augmentation
- [ ] **Experiments:** Per-language results, ablation studies, what worked/didn't
- [ ] **Edge Deployment:** CTranslate2, INT8 quantization, RTF results, Raspberry Pi
- [ ] **Dialect Analysis:** Per-dialect performance (if data available)
- [ ] **Challenges:** What we tried that failed, lessons learned (borrow Tony's honesty)
- [ ] **Conclusion:** Impact, future work, call for more African language data
- [ ] **References:** Papers cited, tools used
- [ ] **Team:** Credits, contributions

**Acceptance Criteria:**
- All sections drafted
- At least one round of team review
- Screenshots and figures included
- PDF version ready

---

### TICKET #021 — [OPS] Blog Post — Final Polish
```
Priority: P1-HIGH
Label: docs
Owner: Leader + Senior Dev
Depends on: #020
Estimate: 4 hours
```
**Tasks:**
- [ ] Proofread entire document
- [ ] Add figures/charts from EDA and experiments
- [ ] Format as PDF (LaTeX or Markdown → PDF)
- [ ] Add team photo (optional)
- [ ] Upload to blog site
- [ ] Share on social media (Twitter/X, LinkedIn)

**Acceptance Criteria:**
- PDF ready for submission
- Blog post live on website
- Team reviewed and approved

---

### TICKET #022 — [OPS] GitHub Repo Final Polish
```
Priority: P1-HIGH
Label: docs, ops
Owner: Senior Dev + Leader
Depends on: All code done
Estimate: 4 hours
```
**Tasks:**
- [ ] Write comprehensive README:
  - [ ] Project overview
  - [ ] Quick start guide
  - [ ] Training instructions
  - [ ] Edge deployment instructions
  - [ ] Results table
  - [ ] Team credits
- [ ] Clean up repository structure
- [ ] Remove secrets, API keys, junk files
- [ ] Add `.gitignore`
- [ ] Verify Apache 2.0 license
- [ ] Add CITATION.cff
- [ ] Tag final release: `v1.0-submission`
- [ ] Make repo public

**Acceptance Criteria:**
- README is polished and complete
- Repo is public
- Someone unfamilar can reproduce from README alone

---

### TICKET #023 — [OPS] HuggingFace Model Upload
```
Priority: P1-HIGH
Label: ops, ml
Owner: ML Engineer #1
Depends on: Best model checkpoint
Estimate: 1 hour
```
**Tasks:**
- [ ] Upload best LoRA adapter to HF Hub
- [ ] Upload merged full model to HF Hub
- [ ] Write model card with:
  - [ ] Languages supported
  - [ ] WER numbers
  - [ ] Usage instructions
  - [ ] License
  - [ ] Citation
- [ ] Verify model loads with `from_pretrained()`

**Acceptance Criteria:**
- Model publicly accessible on HuggingFace
- Model card complete
- Loading with transformers works

---

### TICKET #024 — [OPS] Final Submission Package
```
Priority: P0-CRITICAL ⚡
Label: ops
Owner: Leader
Depends on: #009, #017, #021, #022, #023
Estimate: 3 hours
```
**Description:**
Compile and submit ALL 5 deliverables.

**Tasks:**
- [ ] `submission.tsv` — verify format, verify no missing files
- [ ] `hardware_report.tsv` — verify all RTF ≤ 2.0
- [ ] GitHub repo URL — verify public, verify license
- [ ] Blog post PDF — verify readable
- [ ] HuggingFace model link — verify public
- [ ] Upload submission.tsv to Kaggle
- [ ] Fill in all competition submission fields
- [ ] CONFIRM SUBMISSION before deadline
- [ ] Screenshot confirmation page

**Acceptance Criteria:**
- All 5 deliverables submitted
- Kaggle confirms submission received
- Confirmation screenshot saved

---

## 🔵 ICEBOX (Do if time — after critical path)

---

### TICKET #025 — [ML] Try whisper-large-v3-turbo + LoRA
```
Priority: P3-NICE-TO-HAVE
Label: ml
Owner: Any ML
Estimate: 4 hours
```
Same as Track A but with large-v3-turbo (809M). Only if RTF passes on CPU.

---

### TICKET #026 — [ML] Knowledge Distillation
```
Priority: P3-NICE-TO-HAVE
Label: ml
Owner: Any ML
Estimate: 6 hours
```
Use large-v3-turbo as teacher, teach small model.

---

### TICKET #027 — [EDGE] ONNX Runtime Alternative
```
Priority: P3-NICE-TO-HAVE
Label: edge
Owner: Senior Dev (Rust experience useful)
Estimate: 4 hours
```
Convert to ONNX, benchmark vs CTranslate2. Blog post comparison.

---

### TICKET #028 — [EDGE] whisper.cpp Test
```
Priority: P3-NICE-TO-HAVE
Label: edge
Owner: Senior Dev
Estimate: 3 hours
```
Test whisper.cpp as edge alternative. C++ experience useful.

---

### TICKET #029 — [DATA] Dialect Analysis
```
Priority: P3-NICE-TO-HAVE
Label: data, docs
Owner: Any team member
Estimate: 3 hours
```
Per-dialect WER for all languages that have dialect labels. Rich blog material.

---

### TICKET #030 — [OPS] Demo Video
```
Priority: P3-NICE-TO-HAVE
Label: docs
Owner: Leader
Estimate: 3 hours
```
Record 2-minute demo: speak Kalenjin into phone → transcription appears. Great for blog.

---

## 📊 KANBAN BOARD SUMMARY

| Column | Count | What |
|--------|:-----:|------|
| 🟢 Ready | 13 | Tickets #000–#012 (Phase 0-1) |
| 🟡 Backlog | 12 | Tickets #013–#024 (Phase 2-4) |
| 🔵 Icebox | 6 | Tickets #025–#030 (Stretch) |

---

## 🏷️ QUICK LABEL REFERENCE

| Label | Meaning |
|-------|---------|
| `P0-CRITICAL` | Must be done NOW. Blocks everything else. |
| `P1-HIGH` | Must be done this week. |
| `P2-MEDIUM` | Important but can wait a few days. |
| `P3-NICE-TO-HAVE` | Do if time allows. Won't block submission. |
| `ml` | Model training, evaluation, ML code |
| `data` | Dataset, preprocessing, augmentation |
| `edge` | CTranslate2, faster-whisper, RTF, CPU inference |
| `docs` | Blog post, README, documentation |
| `ops` | GitHub, Kaggle, submissions, coordination |

---

## 🎯 HOW TO PICK YOUR FIRST CARD

1. **Leader:** Pick `#000` + `#001` — set up infrastructure
2. **ML #1:** Pick `#006` — Track A baseline
3. **ML #2:** Pick `#004` — Dataset EDA, then `#007` — Track B baseline
4. **YOU:** Pick `#003` — Environment, then `#005` — Preprocessing pipeline
5. **Senior Dev:** Pick `#022` (start README) + help Leader with `#001`
6. **Everyone:** Pick `#002` — Read Tony's blog (mandatory!)

---

*Move cards to 🟢 In Progress when you start. Move to 🟣 Review when done. Tag Claude for code review on any `ml` or `data` card.*
