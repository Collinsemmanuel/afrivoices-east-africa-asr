# ⚡ TECHNICAL QUICK-START — Getting to First Submission Fast

> Use this after the first meeting to get the baseline running in < 2 days.

---

## STEP 0: Environment Setup

```bash
# Create Python environment
conda create -n afrivoices python=3.10 -y
conda activate afrivoices

# Install dependencies
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets accelerate evaluate jiwer
pip install librosa soundfile faster-whisper ctranslate2
pip install matplotlib seaborn tqdm wandb
```

---

## STEP 1: Download Dataset (Kaggle Notebook)

```python
# In Kaggle notebook, add the AfriVoices dataset
import os
import pandas as pd
from pathlib import Path

# Dataset should be at /kaggle/input/afri-voices-east-africa-asr-hackathon/
DATA_DIR = Path("/kaggle/input/afri-voices-east-africa-asr-hackathon")

# Explore structure
for f in DATA_DIR.rglob("*"):
    if f.is_file():
        print(f)
```

---

## STEP 2: Data Exploration (Day 1)

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load manifests
train = pd.read_csv(DATA_DIR / "train.tsv", sep="\t")
dev = pd.read_csv(DATA_DIR / "dev.tsv", sep="\t")

# Language distribution
print(train["language"].value_counts())
train["language"].value_counts().plot(kind="bar", title="Training Hours per Language")
plt.show()

# Duration distribution
import librosa
durations = []
for path in train["audio_path"].head(500):
    dur = librosa.get_duration(path=DATA_DIR / path)
    durations.append(dur)

plt.hist(durations, bins=50)
plt.title("Audio Duration Distribution")
plt.xlabel("Seconds")
plt.show()
```

---

## STEP 3: Preprocessing Pipeline (Day 1)

```python
from datasets import Dataset, DatasetDict, Audio
from transformers import WhisperFeatureExtractor, WhisperTokenizer

SAMPLE_RATE = 16000
MODEL_NAME = "openai/whisper-small"

feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
tokenizer = WhisperTokenizer.from_pretrained(MODEL_NAME, language="sw", task="transcribe")

def prepare_dataset(example):
    """Convert audio to log-mel spectrograms and tokenize text."""
    # Load & resample
    audio = example["audio"]
    
    # Extract features
    inputs = feature_extractor(
        audio["array"],
        sampling_rate=SAMPLE_RATE,
        return_tensors="np"
    )
    example["input_features"] = inputs.input_features[0]
    
    # Tokenize transcript
    labels = tokenizer(example["transcript"]).input_ids
    example["labels"] = labels
    
    return example

# Load as HuggingFace Dataset
raw_dataset = Dataset.from_pandas(train)
raw_dataset = raw_dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
processed = raw_dataset.map(prepare_dataset, remove_columns=raw_dataset.column_names)
```

---

## STEP 4: Baseline Training — Swahili Only (Day 1-2)

```python
from transformers import (
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import torch

model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
model.config.forced_decoder_ids = None  # Multilingual mode
model.config.suppress_tokens = []
model.config.use_cache = False

# Training args optimized for Kaggle T4 x2
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-swahili-baseline",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-5,
    warmup_steps=500,
    max_steps=4000,
    fp16=True,
    gradient_checkpointing=True,
    evaluation_strategy="steps",
    eval_steps=500,
    save_steps=500,
    logging_steps=25,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    predict_with_generate=True,
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=processed["train"],
    eval_dataset=processed["dev"],
    tokenizer=feature_extractor,
)

trainer.train()
```

---

## STEP 5: Add SpecAugment (Day 2 — Quick Win!)

```python
# SpecAugment via feature extractor config
feature_extractor = WhisperFeatureExtractor.from_pretrained(
    MODEL_NAME,
    # Time masking
    max_source_positions=3000,
    # These params add SpecAugment during training
    chunk_length_s=30,
)

# Or manually add SpecAugment as data augmentation
import numpy as np

def spec_augment(mel_spectrogram, time_mask_param=40, freq_mask_param=20):
    """Apply SpecAugment to a log-mel spectrogram."""
    # Frequency masking
    for _ in range(2):
        f = np.random.randint(0, freq_mask_param)
        f0 = np.random.randint(0, mel_spectrogram.shape[0] - f)
        mel_spectrogram[f0:f0+f, :] = 0
    
    # Time masking
    for _ in range(2):
        t = np.random.randint(0, time_mask_param)
        t0 = np.random.randint(0, mel_spectrogram.shape[1] - t)
        mel_spectrogram[:, t0:t0+t] = 0
    
    return mel_spectrogram
```

---

## STEP 6: Speed Perturbation (Day 2-3)

```python
import torchaudio
import torchaudio.functional as F

def speed_perturb(waveform, sample_rate, factor):
    """Speed perturbation: 0.9 = slower, 1.1 = faster."""
    if factor == 1.0:
        return waveform
    # Resample to achieve speed change
    new_rate = int(sample_rate * factor)
    resampled = F.resample(waveform, sample_rate, new_rate)
    # Resample back to original rate
    return F.resample(resampled, new_rate, sample_rate)

# Apply during data loading
for factor in [0.9, 1.0, 1.1]:
    perturbed = speed_perturb(waveform, 16000, factor)
```

---

## STEP 7: First Submission Generation (Day 2-3)

```python
import csv
from pathlib import Path

def generate_submission(model, processor, test_dir, output_path):
    """Generate submission.tsv for Kaggle leaderboard."""
    test_files = sorted(Path(test_dir).glob("*.wav"))
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["audio_id", "transcript"])
        
        for audio_file in test_files:
            # Load audio
            audio, sr = librosa.load(audio_file, sr=16000)
            
            # Transcribe
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                predicted_ids = model.generate(inputs.input_features)
            transcript = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            writer.writerow([audio_file.stem, transcript])
    
    print(f"✅ Submission saved: {output_path}")

# Usage
generate_submission(model, processor, "./data/test", "./submission.tsv")
```

---

## STEP 8: Edge Testing (Week 4, but test early!)

```python
# Test on your laptop CPU first (simulates edge)
import time
from faster_whisper import WhisperModel

# First convert model
# ct2-transformers-converter --model ./whisper-afrivoices --output_dir ./whisper-ct2 --quantization int8

model = WhisperModel("./whisper-ct2", device="cpu", compute_type="int8", cpu_threads=4)

# Test latency
audio, _ = librosa.load("test.wav", sr=16000)
start = time.time()
segments, info = model.transcribe(audio, beam_size=5, vad_filter=True)
latency = time.time() - start
rtf = latency / (len(audio) / 16000)

print(f"Duration: {len(audio)/16000:.1f}s")
print(f"Latency: {latency:.1f}s")
print(f"RTF: {rtf:.2f} {'✅' if rtf <= 2.0 else '❌'}")
```

---

## 📊 WEEK 2 CHECKLIST

- [ ] Dataset downloaded and explored
- [ ] EDA notebook pushed to GitHub
- [ ] Whisper-small Swahili baseline trained (WER recorded)
- [ ] Multilingual baseline trained (all languages)
- [ ] SpecAugment added and tested
- [ ] First submission uploaded to Kaggle
- [ ] Experiment tracking spreadsheet created
- [ ] Team communication channel active

---

## 🔗 KEY LINKS

| Resource | URL |
|---|---|
| Competition | https://www.kaggle.com/competitions/afri-voices-east-africa-asr-hackathon |
| Joykan Reference Repo | https://github.com/Joykan/afrivoices-asr |
| Whisper Paper | https://arxiv.org/abs/2212.04356 |
| faster-whisper | https://github.com/SYSTRAN/faster-whisper |
| CTranslate2 | https://github.com/OpenNMT/CTranslate2 |
| jiwer (WER) | https://github.com/jitsi/jiwer |
| HuggingFace Whisper | https://huggingface.co/openai/whisper-small |

---
