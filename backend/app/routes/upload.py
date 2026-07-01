

from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
import os
import shutil
from app.state import app_state

router = APIRouter()

VIDEO_STORAGE_DIR = "temp_storage/videos"
os.makedirs(VIDEO_STORAGE_DIR, exist_ok=True)


def run_indexing(video_path: str):
    """Runs in background so the upload request returns immediately"""
    app_state.indexing_status = "processing"
    try:
        def progress_callback(pct, current_ts, total_ts):
            app_state.indexing_progress = round(pct, 1)

        detections = app_state.video_processor.index_video(
            video_path,
            sample_rate_sec=1,
            progress_callback=progress_callback
        )
        app_state.current_detections = detections
        app_state.indexing_status = "done"
        app_state.indexing_progress = 100
        print(f"Indexing complete. Total detections: {len(detections)}")

    except Exception as e:
        app_state.indexing_status = "error"
        print(f"Indexing failed: {e}")


@router.post("/upload-video")
async def upload_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    # Reject if indexing already in progress
    if app_state.indexing_status == "processing":
        return {
            "error": "A video is already being indexed. Please wait until it's done or restart the server."
        }

    # Validate file extension
    allowed_extensions = (".mp4", ".avi", ".mov", ".mkv")
    if not file.filename.lower().endswith(allowed_extensions):
        return {
            "error": f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
        }

    # Reset any previous session
    app_state.reset_session()

    # Save uploaded video to disk
    video_path = os.path.join(VIDEO_STORAGE_DIR, file.filename)
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    app_state.current_video_path = video_path

    # Start indexing in background — don't block the response
    background_tasks.add_task(run_indexing, video_path)

    return {
        "message": "Video uploaded. Indexing started.",
        "filename": file.filename
    }


@router.get("/indexing-status")
async def get_indexing_status():
    return {
        "status": app_state.indexing_status,
        "progress": app_state.indexing_progress,
        "total_detections": len(app_state.current_detections)
    }



@router.get("/clip/{filename}")
async def get_clip(filename: str):
    clip_path = os.path.join("temp_storage/clips", filename)
    if not os.path.exists(clip_path):
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(clip_path, media_type="video/mp4")


@router.post("/clear-session")
async def clear_session():
    # Delete the video file
    if app_state.current_video_path and os.path.exists(app_state.current_video_path):
        os.remove(app_state.current_video_path)

    # Delete all clip files
    clips_dir = "temp_storage/clips"
    if os.path.exists(clips_dir):
        for f in os.listdir(clips_dir):
            os.remove(os.path.join(clips_dir, f))

    app_state.reset_session()

    return {"message": "Session cleared"}