# Symbolic EPR-DiT: Continuous Symbolic Diffusion for Expressive Performance Rendering

A research project focused on Expressive Performance Rendering (EPR) using a non-autoregressive, pure continuous Diffusion Transformer (DiT) architecture. The model is designed to map programmatically rigid, flat "deadpan" MIDI scores directly to multi-dimensional continuous matrices representing human performance deviations (timing offsets, normalized velocity, and sustain pedaling parameters).

---

## 🏛️ Architecture & Research Thesis

Unlike recent audio-domain models (e.g., *PianoKontext*, June 2026) which generate audio waveforms susceptible to latent compression blurriness and note hallucinations, or autoregressive symbolic models (e.g., *Pianist Transformer*, ICLR 2026) trapped by discrete tokenization constraints and exposure bias, **this framework operates 100% in the symbolic domain using purely continuous target layers.**

### The Core Paradigm
* **Input Condition ($X$):** Discrete structural canvas derived directly from a flat deadpan MIDI score (Pitch vectors, quantized meter positions, note durations).
* **Target Output ($Y$):** Continuous floating-point matrix representing human expression deviations:
  $$Y = [ \Delta \text{Onset (ms)}, \text{Normalized Velocity } [0,1], \text{Continuous Pedal Value } [0,1] ]$$
* **Generative Engine:** An iterative, non-causal Diffusion Transformer (DiT) that denoises the entire performance timeline globally, preventing sequential error accumulation.

---

## 🗺️ Master Action Plan

### 🟩 Step 0: Literature & Verification (Completed)
* Verified academic novelty. While MIDI-to-MIDI (M2M) structures use Transformers, and audio models use diffusion, a pure continuous symbolic diffusion model leveraging a strict 1:1 structural deadpan condition for polyphonic classical piano is unrepresented in current literature.

### 🟨 Step 1: Secure the Human Expression MIDI Corpus (In Progress)
* **ASAP Dataset:** High-fidelity pairs of scores and performances captured directly from physical sensors on Yamaha Disklavier player pianos. Used as the gold-standard anchor.
* **GiantMIDI-Piano Dataset:** 10,855 unique classical pieces (~38 million notes) transcribed at millisecond precision from live human recordings via ByteDance’s CNN tracking pipeline.

### ⬜ Step 2: Establish the Deadpan Alignment Pipeline
* Cleanly map corresponding tokens between unaligned public-domain digital scores (e.g., PDMX / MuseScore) and the human performance targets via programmatic symbolic note-alignment tools (HMM or DTW note-onset anchors) to build a strict 1:1 structural alignment map.

### ⬜ Step 3: Architect the Continuous Symbolic Diffusion Model
* Build a Diffusion Transformer (DiT) block that accepts the continuous matrix of target attributes mixed with Gaussian noise, heavily conditioned by the deadpan structural sequence via cross-attention.

### ⬜ Step 4: Local Prototyping & Overfitting Sanity Check
* Set up training loops in PyTorch leveraging native FP8 / BF16 precision. Overfit the system locally on a tiny 5-to-10 piece "Micro-Dataset" (e.g., Bach's *Fugue in C Major, BWV 846*) using gradient accumulation to verify the system's mathematical convergence.

### ⬜ Step 5: Large-Scale Cloud Training
* Execute full training nodes on 1 to 4 rented NVIDIA H100 GPUs via cloud providers (RunPod, Lambda Labs, or Vast.ai) using truncated sliding-window frames (e.g., 512 to 1024 notes) to respect memory ceilings while managing macro-dynamics.

### ⬜ Step 6: Post-Processing & Evaluation
* Evaluate model predictions against the *Pianist Transformer* baseline using objective measures (Jensen-Shannon Divergence and Intersection Area). Implement an Expressive Tempo Mapping algorithm to translate millisecond timing outputs back into dynamic tempo curves compatible with DAWs.

### ⬜ Step 7: Subjective Listening Study & Manuscript Preparation
* Render symbolic outputs through high-end sampler plugins (e.g., Kontakt) and conduct double-blind human listening studies to prove architectural superiority.

---

## 📂 Project Directory Structure

```text
.
├── README.md                          # This project master spec
├── pyproject.toml                     # Modern python dependencies managed via uv
├── data_root/
│   ├── raw_human_corpus/
│   │   ├── giant_midi/                # ~10k raw pre-transcribed midis from ByteDance
│   │   └── asap_dataset/              # Cloned repository containing aligned score/perf pairs
│   └── micro_prototype/               # Curated 5-10 piece micro-dataset for local overfit tests
├── src/
│   ├── data/
│   │   └── pipeline.py                # Alignment, warping, and data window extraction
│   ├── models/
│   │   └── dit_modules.py             # PyTorch implementation of the Continuous Diffusion Transformer
│   ├── utils/
│   │   └── midi_utils.py              # Parsing abstractions via pretty_midi and mido
│   ├── train_local.py                 # Local sanity check execution script
│   └── train_cloud.py                 # Distributed multi-GPU cloud pipeline
└── scripts/
    └── extract_features.py            # Phase 4 feature tokenization parser