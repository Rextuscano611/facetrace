# FaceTrace

Search CCTV footage for a specific person using face recognition.

Upload a video, index it once, then upload any number of photos to find every timestamp that person appears — with short video clips at each detection.

## How It Works

1. Upload a CCTV video (1–48 hours, MP4/AVI/MOV/MKV)
2. The system extracts 1 frame per second and converts every detected face into a 512-dimensional vector using ArcFace
3. Upload a photo of the person you're looking for
4. The photo is converted to a vector and compared against all stored face vectors using cosine similarity
5. Matching timestamps are grouped into appearance windows
6. Short video clips are extracted at each appearance

## Tech Stack

- **Face detection & recognition** — InsightFace (ArcFace / buffalo_l model)
- **Video processing** — OpenCV
- **Clip extraction** — FFmpeg
- **Backend** — Python, FastAPI
- **Frontend** — Vanilla HTML/CSS/JS

## Setup

### Requirements
- Python 3.9+
- FFmpeg installed and available in PATH

### Install

```bash
git clone https://github.com/yourusername/facetrace.git
cd facetrace

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

### Run

```bash
cd backend
uvicorn app.main:app --reload
```

Open `frontend/index.html` in your browser.

On first run, InsightFace will automatically download the `buffalo_l` model (~280MB).

## Project Structure
facetrace/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── state.py             # Shared in-memory session state
│   │   ├── routes/
│   │   │   ├── upload.py        # Video upload, indexing, clip serving
│   │   │   └── search.py        # Photo search endpoint
│   │   └── services/
│   │       ├── face_engine.py   # Face detection + ArcFace embeddings
│   │       ├── video_processor.py # Frame extraction + indexing
│   │       ├── matcher.py       # Cosine similarity + appearance grouping
│   │       └── clip_extractor.py # FFmpeg clip cutting
│   └── temp_storage/            # Temporary videos and clips (gitignored)
├── frontend/
│   └── index.html               # Single-page UI
├── requirements.txt
├── .gitignore
└── README.md

## Notes

- Processing speed: ~1 sec/frame on CPU. GPU deployment recommended for long videos.
- Similarity threshold is set to 0.45 by default (tunable in `state.py`)
- All uploaded files are deleted on "Clear session"