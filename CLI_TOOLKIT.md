# 🔧 CLI TOOLKIT — Everything We Need for the Hackathon

> **Status:** Fresh environment — nothing installed yet. Let's fix that.  
> **OS:** Linux (Python 3.14)  
> **Kaggle GPUs:** T4 x2 (free tier)

---

## 1. COMPLETE CLI INVENTORY

### ⚡ Critical Path (Install First)

| CLI | Purpose | Install Command | We Have It? |
|-----|---------|----------------|:-----------:|
| **Kaggle CLI** | Download dataset, submit predictions, manage notebooks | `pip install kaggle` | ❌ |
| **HuggingFace CLI** | Upload/download models, manage Hub repos | `pip install huggingface-hub` | ❌ |
| **Git** | Version control, push to GitHub | Pre-installed | ✅ |
| **Python + pip** | Everything | `python3 -m pip` | ✅ ⚠️ |

### 🧠 ML Training

| CLI | Purpose | Install | Have? |
|-----|---------|---------|:-----:|
| **PyTorch + CUDA** | GPU training on Kaggle T4 | `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121` | ❌ |
| **Transformers** | Whisper model loading, training | `pip install transformers` | ❌ |
| **PEFT** | LoRA adapters | `pip install peft` | ❌ |
| **Datasets** | HF datasets (only for non-audio) | `pip install datasets` | ❌ |
| **Accelerate** | Multi-GPU training | `pip install accelerate` | ❌ |
| **BitsAndBytes** | 4-bit/8-bit quantization (optional) | `pip install bitsandbytes` | ❌ |

### 📊 Evaluation & Audio

| CLI | Purpose | Install | Have? |
|-----|---------|---------|:-----:|
| **jiwer** | WER/CER calculation | `pip install jiwer` | ❌ |
| **evaluate** | HF evaluation metrics | `pip install evaluate` | ❌ |
| **librosa** | Audio loading, resampling | `pip install librosa` | ❌ |
| **soundfile** | WAV/FLAC I/O | `pip install soundfile` | ❌ |

### ⚡ Edge Deployment

| CLI | Purpose | Install | Have? |
|-----|---------|---------|:-----:|
| **faster-whisper** | CPU-optimized Whisper inference | `pip install faster-whisper` | ❌ |
| **CTranslate2** | Model conversion to INT8 | `pip install ctranslate2` | ❌ |
| **ct2-transformers-converter** | CLI tool to convert HF→CT2 | Comes with ctranslate2 | ❌ |

### 🛠️ Utilities

| CLI | Purpose | Install | Have? |
|-----|---------|---------|:-----:|
| **wandb** | Experiment tracking (optional) | `pip install wandb` | ❌ |
| **tensorboard** | Training visualization | Comes with torch | ❌ |
| **matplotlib + seaborn** | EDA visualizations | `pip install matplotlib seaborn` | ❌ |
| **tqdm** | Progress bars | `pip install tqdm` | ❌ |

---

## 2. ONE-SHOT SETUP SCRIPT

Copy-paste this into your terminal NOW:

```bash
# ============================================
# AfriVoices ASR Hackathon — Full Environment
# ============================================

# Fix pip (Python 3.14)
python3 -m ensurepip --upgrade 2>/dev/null || true
alias pip='python3 -m pip'

# ─── Core ML Stack ──────────────────────────
python3 -m pip install --upgrade pip setuptools wheel

python3 -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

python3 -m pip install \
    transformers>=4.46.0 \
    datasets>=2.18.0 \
    accelerate>=0.27.0 \
    peft>=0.13.0 \
    evaluate>=0.4.0

# ─── Audio Processing ────────────────────────
python3 -m pip install \
    librosa>=0.10.0 \
    soundfile>=0.12.0

# ─── Evaluation ──────────────────────────────
python3 -m pip install jiwer>=3.0.0

# ─── Edge Inference ──────────────────────────
python3 -m pip install \
    faster-whisper>=1.0.0 \
    ctranslate2>=4.0.0

# ─── Platform CLIs ───────────────────────────
python3 -m pip install \
    kaggle \
    huggingface-hub

# ─── Utilities ───────────────────────────────
python3 -m pip install \
    matplotlib>=3.7.0 \
    seaborn \
    tqdm>=4.65.0 \
    numpy>=1.24.0

# ─── Verify ──────────────────────────────────
python3 -c "
import torch; print(f'✅ PyTorch {torch.__version__}')
print(f'✅ CUDA available: {torch.cuda.is_available()}')
import transformers; print(f'✅ Transformers {transformers.__version__}')
import peft; print(f'✅ PEFT installed')
import faster_whisper; print(f'✅ faster-whisper installed')
import ctranslate2; print(f'✅ CTranslate2 {ctranslate2.__version__}')
import jiwer; print(f'✅ jiwer installed')
import librosa; print(f'✅ librosa {librosa.__version__}')
import soundfile; print(f'✅ soundfile {soundfile.__version__}')
import kaggle; print(f'✅ Kaggle CLI available')
"

echo ""
echo "==================================="
echo "✅ AfriVoices environment ready!"
echo "==================================="
```

---

## 3. KAGGLE CLI — The Workhorse

### Installation & Authentication

```bash
# Install
pip install kaggle

# Get API key:
# 1. Go to https://www.kaggle.com/settings/account
# 2. Click "Create New API Token"
# 3. Download kaggle.json
# 4. Move to ~/.kaggle/kaggle.json
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### Commands We'll Use Daily

```bash
# ─── COMPETITION ───────────────────────────────────

# List all competitions
kaggle competitions list

# Download competition files (dataset)
kaggle competitions download \
    -c afri-voices-east-africa-asr-hackathon \
    -p ./data/

# Submit predictions
kaggle competitions submit \
    -c afri-voices-east-africa-asr-hackathon \
    -f ./outputs/submission.tsv \
    -m "Whisper-medium LoRA, curriculum learning, SpecAugment"

# Check leaderboard
kaggle competitions leaderboard \
    -c afri-voices-east-africa-asr-hackathon \
    --show

# List submissions
kaggle competitions submissions \
    -c afri-voices-east-africa-asr-hackathon

# ─── DATASETS ───────────────────────────────────────

# Search for African speech datasets
kaggle datasets list --search "swahili speech"

# Download a public dataset
kaggle datasets download \
    <owner/dataset-name> \
    -p ./external_data/

# ─── KERNELS (Notebooks) ───────────────────────────

# Push a notebook to Kaggle
kaggle kernels push \
    -p ./notebooks/

# Pull existing notebook
kaggle kernels pull \
    <owner/kernel-name> \
    -p ./notebooks/

# List your notebooks
kaggle kernels list

# Check notebook status (GPU available?)
kaggle kernels status <owner/kernel-name>
```

### Pro Tips

```bash
# Download ONLY specific files (save time on 50GB+ datasets)
kaggle competitions download \
    -c afri-voices-east-africa-asr-hackathon \
    -f train.tsv \
    -p ./data/

# Submit WITHOUT re-downloading the dataset
kaggle competitions submit \
    -c afri-voices-east-africa-asr-hackathon \
    -f submission.tsv \
    -m "message"

# Check if your last submission scored yet
kaggle competitions submissions \
    -c afri-voices-east-africa-asr-hackathon \
    --show
```

---

## 4. HUGGINGFACE CLI — Model Hub

### Installation & Login

```bash
# Install
pip install huggingface-hub

# Login (get token from https://huggingface.co/settings/tokens)
huggingface-cli login
# Paste your token when prompted
```

### Commands We'll Use

```bash
# ─── DOWNLOAD MODELS ────────────────────────────

# Download whisper-small (base)
huggingface-cli download openai/whisper-small \
    --local-dir ./models/whisper-small

# Download pre-fine-tuned Kenyan Swahili model ⭐
huggingface-cli download \
    cdli/whisper-small_finetuned_kenyan_swahili_nonstandard_speech_v1.0 \
    --local-dir ./models/whisper-kenyan-swahili

# Download Tony's Kalenjin adapter (reference)
huggingface-cli download \
    Tonykip/whisper-kalenjin-lora-v3-turbo \
    --local-dir ./models/whisper-kalenjin-tony

# ─── UPLOAD OUR MODEL ─────────────────────────────

# Create a new model repo
huggingface-cli repo create \
    afrivoices-east-africa-asr \
    --type model \
    --organization <your-org> \
    --license apache-2.0

# Upload model files
huggingface-cli upload \
    <your-org>/afrivoices-east-africa-asr \
    ./models/whisper-afrivoices-best \
    .

# Upload with commit message
huggingface-cli upload \
    <your-org>/afrivoices-east-africa-asr \
    ./models/whisper-afrivoices-best \
    . \
    --commit-message "Final submission model — 6 East African languages"

# ─── SCAN FOR MODELS ─────────────────────────────

# Search HuggingFace for East African ASR models
huggingface-cli search --models "whisper swahili kenya"

# List your uploaded models
huggingface-cli repo list --type model
```

---

## 5. CTRANSLATE2 CLI — Edge Conversion

### Commands

```bash
# Convert HuggingFace model → CTranslate2 INT8
ct2-transformers-converter \
    --model ./models/whisper-afrivoices-best \
    --output_dir ./models/whisper-afrivoices-ct2 \
    --quantization int8 \
    --force

# Check conversion stats
ls -lh ./models/whisper-afrivoices-ct2/
# Expected: ~350MB for small, ~1.2GB for medium

# ─── QUANTIZATION OPTIONS ──────────────────────────
# int8        → Best for CPU (Raspberry Pi, Android)
# int8_float16 → Good for mobile GPU
# float16     → GPU inference only (too big for edge)
# int8_bfloat16 → For A100-class CPU
```

---

## 6. GIT WORKFLOW — How We Collaborate

```bash
# ─── FIRST TIME SETUP ─────────────────────────────
git clone https://github.com/<org>/afrivoices-east-africa-asr.git
cd afrivoices-east-africa-asr

# ─── DAILY WORKFLOW ───────────────────────────────
# Morning: pull latest
git pull origin main

# Create a branch for your ticket
git checkout -b ticket-006-track-a-baseline

# Work, work, work...
# Add and commit
git add scripts/train_track_a.py
git commit -m "#006: Whisper-medium LoRA Swahili baseline — WER 18.3%"

# End of day: push
git push origin ticket-006-track-a-baseline

# Create PR for review
# (on GitHub UI, or use gh CLI)
gh pr create \
    --title "#006: Track A Swahili Baseline" \
    --body "WER: 18.3%. Uses LoRA r=16. 1000 steps." \
    --base main

# ─── USEFUL SHORTCUTS ─────────────────────────────
# See what changed
git diff --stat

# Undo last commit (not pushed)
git reset --soft HEAD~1

# Stash work temporarily
git stash
# ... do something else ...
git stash pop

# See who did what
git log --oneline --graph --all
```

---

## 7. QUICK REFERENCE — Which CLI for What?

```
TASK                              → CLI TOOL
─────────────────────────────────────────────────────────
"Download the competition data"   → kaggle competitions download
"Submit our predictions"          → kaggle competitions submit
"Check the leaderboard"           → kaggle competitions leaderboard
"Download Whisper-small"          → huggingface-cli download
"Upload our trained model"        → huggingface-cli upload
"Convert model for edge"          → ct2-transformers-converter
"Push code to GitHub"             → git push
"Check GPU on Kaggle notebook"    → kaggle kernels status
"Find African ASR models"         → huggingface-cli search
"See what the team committed"     → git log
"Revert a bad change"             → git reset / git revert
"Download Tony's Kalenjin model"  → huggingface-cli download Tonykip/whisper-kalenjin-v3-turbo
"Download Kenyan Swahili model"   → huggingface-cli download cdli/whisper-small_finetuned_kenyan_swahili...
```

---

## 8. CHEAT SHEET — Most Common Command Sequences

### Sequence 1: Fresh Start (Day 1)

```bash
# Install everything
pip install kaggle huggingface-hub transformers peft torch torchaudio \
    faster-whisper ctranslate2 jiwer librosa soundfile

# Auth
kaggle configure  # (or place kaggle.json in ~/.kaggle/)
huggingface-cli login

# Get data
kaggle competitions download -c afri-voices-east-africa-asr-hackathon -p data/

# Get models
huggingface-cli download openai/whisper-small --local-dir models/whisper-small
huggingface-cli download cdli/whisper-small_finetuned_kenyan_swahili_nonstandard_speech_v1.0 --local-dir models/whisper-kenyan-swahili

# Clone repo
git clone https://github.com/<org>/afrivoices-east-africa-asr.git
```

### Sequence 2: Daily Training Loop

```bash
# Pull latest code
git pull origin main

# Create feature branch
git checkout -b experiment-specaugment

# Train on Kaggle (manually, or push notebook)
# ... training completes ...

# Download results from Kaggle
kaggle kernels output <owner/kernel-name> -p ./outputs/

# Evaluate locally
python3 scripts/evaluate.py

# Push code
git add -A
git commit -m "SpecAugment experiment: WER improved 3.2% on Kalenjin"
git push origin experiment-specaugment
```

### Sequence 3: Submission Day

```bash
# Generate submission
python3 scripts/generate_submission.py

# Validate format
head -5 outputs/submission.tsv
wc -l outputs/submission.tsv

# Submit to Kaggle
kaggle competitions submit \
    -c afri-voices-east-africa-asr-hackathon \
    -f outputs/submission.tsv \
    -m "Final: Medium LoRA + curriculum + SpecAugment + LM fusion"

# Check result
kaggle competitions submissions \
    -c afri-voices-east-africa-asr-hackathon --show

# Upload model to HuggingFace
huggingface-cli upload \
    <org>/afrivoices-east-africa-asr \
    models/whisper-afrivoices-best \
    . \
    --commit-message "Submission model"

# Tag GitHub release
git tag v1.0-submission
git push origin v1.0-submission
```

### Sequence 4: Edge Deployment

```bash
# Convert model
ct2-transformers-converter \
    --model models/whisper-afrivoices-best \
    --output_dir models/whisper-afrivoices-ct2 \
    --quantization int8

# Test on CPU
python3 scripts/benchmark_rtf.py

# If RTF passes → ✅
# If RTF fails → try Track B (small model)
```

---

## 9. TROUBLESHOOTING

| Problem | Fix |
|---------|-----|
| `kaggle: command not found` | `pip install kaggle` — ensure `~/.local/bin` is in PATH |
| `401 Unauthorized` on Kaggle | Check `~/.kaggle/kaggle.json` exists and has valid key |
| `huggingface-cli: command not found` | `pip install huggingface-hub` |
| `ct2-transformers-converter: not found` | `pip install ctranslate2` |
| `CUDA not available` in PyTorch | Install CUDA version: `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| `libsndfile not found` | `apt-get install libsndfile1` (Linux) or `brew install libsndfile` (Mac) |
| Kaggle notebook GPU not starting | Go to Settings → Accelerator → GPU T4 x2 → Save. Then restart. |
| `kaggle.json` permissions too open | `chmod 600 ~/.kaggle/kaggle.json` |

---

## 10. KAGGLE NOTEBOOK vs LOCAL — What Runs Where

```
┌────────────────────────────────────────────────────────────┐
│                      WHERE TO RUN WHAT                       │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  YOUR LAPTOP (Local):                                      │
│  ✅ Git operations (clone, push, pull, branch)             │
│  ✅ Code editing (VS Code, Cursor, vim)                    │
│  ✅ Small tests (10 sample audio files)                    │
│  ✅ EDA on small data subset                               │
│  ✅ GitHub PR reviews                                      │
│  ✅ Claude sessions (research, code generation)            │
│  ❌ Full model training (no GPU)                           │
│  ❌ Kaggle submissions                                     │
│                                                            │
│  KAGGLE NOTEBOOK (GPU T4 x2):                              │
│  ✅ Full model training (Track A + B)                      │
│  ✅ Dataset exploration (full 6000 hrs)                    │
│  ✅ Evaluation on full dev set                             │
│  ✅ Submission file generation                             │
│  ❌ Git operations (use CLI on laptop)                     │
│  ❌ Code editing (edit locally, push to Kaggle)            │
│                                                            │
│  CLOUD GPU (Colab / Modal — backup):                       │
│  ✅ If Kaggle T4 unavailable                               │
│  ✅ Large-v3-turbo experiments (needs more VRAM)           │
│  ❌ Costs money — last resort                              │
│                                                            │
│  RASPBERRY PI / ANDROID (Edge testing):                     │
│  ✅ RTF benchmarking                                       │
│  ✅ VAD/beam_size tuning                                   │
│  ✅ Real-world latency testing                             │
│  ❌ Training                                                │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

---

## 11. ENVIRONMENT VARIABLES TO SET

```bash
# Add to ~/.bashrc or ~/.zshrc

# Kaggle
export KAGGLE_USERNAME="your-username"
export KAGGLE_KEY="your-api-key"

# HuggingFace
export HF_TOKEN="hf_your_token_here"
export HF_HOME="$HOME/.cache/huggingface"

# WandB (optional)
export WANDB_API_KEY="your-wandb-key"

# Python path (if pip installs to ~/.local)
export PATH="$HOME/.local/bin:$PATH"

# PyTorch memory
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

---
