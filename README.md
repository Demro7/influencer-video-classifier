# 🎬 Influencer Video Classifier

An end-to-end machine learning pipeline that analyzes influencer video content and classifies each video into one of **five categories** based on the presence, speech, and lip synchronization of the influencer on screen.

Designed to be modular, pluggable, and zero-config by default. Supporting local PyTorch execution alongside LLM/VLM APIs under a unified classification interface.

---

## 📋 Overview

The classifier determines *how* an influencer communicates with their audience in a video, mapping each video to one of five key classes:

| Category | Label | Criteria |
|:--------:|-------|----------|
| **1** | Talking Head | Face detected **+** Speech detected **+** Lip-sync confirmed |
| **2** | Face + Voice-over | Face detected **+** Speech detected **+** Lips NOT synced |
| **3** | Face + Music | Face detected **+** Music/no speech |
| **4** | Voice-over (No Face) | No face **+** Speech detected |
| **5** | Music Only | No face **+** No speech (silence/background music) |

---

## 🏗️ Architecture

The pipeline offers pluggable layers at both the **Data Source** level and the **Model Classifier** level.

```
                  ┌─────────────────────────────────────────┐
                  │               Video Input               │
                  └────────────────────┬────────────────────┘
                                       │ (Resolves backend)
                                       ▼
                       ┌───────────────────────────────┐
                       │   Pluggable Data Source       │
                       │   - local (In-repo mock data) │
                       │   - scrape (Stealth Scrapling)│
                       │   - pcloud (Cloud sync)       │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │    Pluggable Classifier       │
                       │   - local (YOLO+MP+PANNs)     │
                       │   - qwen (API VLM Backend)    │
                       │   - hybrid (Dual-mode verification)
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │  Aggregation & Report Engine   │
                       │  - Category 1 to 5            │
                       │  - Continuous Evidence Scores  │
                       └───────────────────────────────┘
```

### Pluggable Layers

#### 1. Data Source Backend (`DATA_SOURCE`)
* **`local` (Default)**: Offline zero-config mode. Uses copy-routing of pre-packaged mock media files to evaluate pipeline pipelines out-of-the-box.
* **`scrape`**: Uses a stealthy `scrapling`-based crawler to download public reels/videos from live social media profiles on-demand.
* **`pcloud`**: Traverses private pCloud accounts via API to pull video files for indexing (configured via optional environment variables).

#### 2. Classifier Backend (`CLASSIFIER_BACKEND`)
* **`local` (Default)**: Runs a local deep learning pipeline consisting of YOLO face detection, MediaPipe face landmarks, and PANNs audio tagging.
* **`qwen`**: Queries Alibaba Cloud DashScope Qwen VL (Vision Language) API. Sends key frames extracted and scaled locally to achieve cloud-based evaluation.
* **`hybrid`**: First executes the local pipeline. If the result is clearly Category 1 (talking head) or Category 5 (music/silent), it accepts the prediction immediately. If ambiguous (Category 2, 3, or 4), it calls the Qwen API as a double-check validator.

---

## 📁 Project Structure

```
influencer-video-classifier/
├── data/
│   └── sample/                 # Pre-packaged public test media (CC-BY 4.0)
├── docs/                       # Technical documentations
├── scripts/
│   └── batch_run.py            # CLI entry point for batch processing
├── src/
│   ├── api/                    # FastAPI server & route handlers
│   ├── classifier/             # Pluggable model backends (local, qwen, hybrid)
│   ├── detection/
│   │   ├── audio/              #   FFmpeg, Silero VAD, and PANNs audio pipeline
│   │   ├── vision/             #   YOLO face detection & MediaPipe lip sync
│   │   └── merger/             #   merger classifier decision tree logic
│   ├── evaluation/             # Accuracy and coverage evaluation scripts
│   ├── ingestion/              # Batch ingestion & orchestrator tasks
│   ├── scoring/                # Scoring formulas & campaign evaluation
│   └── shared/                 # Data schemas, runtime paths, and data source
├── tests/                      # Unit test suites (pytest)
├── dashboard.html              # Frontend user dashboard
├── Dockerfile                  # Production container
├── docker-compose.yml          # Container orchestration with GPU support
└── requirements.txt            # Python dependencies
```

---

## 🚀 Getting Started

### Prerequisites
* **Python** 3.10+
* **FFmpeg** installed and available in your system path.
* **CUDA Toolkit** (optional, for local GPU acceleration).

### Setup

1. **Clone & Environment Setup**:
   ```bash
   git clone <repository-url>
   cd influencer-video-classifier
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configuration**:
   Copy `.env.example` to `.env` and configure your settings:
   ```bash
   cp .env.example .env
   ```

3. **Running the FastAPI Dashboard**:
   ```bash
   uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
   ```
   Access the dashboard at **http://localhost:8000**.

---

## 📊 Evaluation & Testing

The repository ships with an evaluation runner that computes classification accuracy metrics over the pre-packaged sample dataset.

1. **Run Unit Tests**:
   ```bash
   python -m pytest
   ```

2. **Run Coverage Evaluation**:
   ```bash
   python src/evaluation/evaluate.py
   ```
   This generates a complete `evaluation_report.json` and a Markdown summary `evaluation_report.md` inside the `output/` directory, detailing classification metrics and verifying pipeline integrity.

---

## 🛡️ Anti-Spoofing & Pipeline Guards

* **Mouth Variance Guard**: Measures Standard Deviation of Mouth Aspect Ratio (MAR) over frames to defeat static photos, cardboard masks, and background overlays.
* **Landmark Validation**: Rejects raw bounding boxes if MediaPipe fails to resolve structural face landmarks (e.g. hands or products misclassified as faces by object detectors).
* **VAD Audio Override**: Restores voice detection when audio signals are whispering or quiet, ensuring Silero voice markers override PANNs tag limits.

---

## 📝 License

Distributed under the **MIT License**. See `LICENSE` for details.
All sample videos located under `data/sample/` are distributed under their respective permissive licenses (detailed in `data/sample/README.md`).
