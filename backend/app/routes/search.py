from fastapi import APIRouter, UploadFile, File, HTTPException
import numpy as np
import cv2
from app.state import app_state

router = APIRouter()


@router.post("/search-photo")
async def search_photo(file: UploadFile = File(...)):
    if app_state.indexing_status != "done":
        raise HTTPException(
            status_code=400,
            detail=f"Video not ready. Current status: {app_state.indexing_status}"
        )

    # Read uploaded photo into OpenCV format
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    query_embedding = app_state.face_engine.get_single_face_embedding(image)

    if query_embedding is None:
        raise HTTPException(status_code=400, detail="No face detected in uploaded photo")

    # Find matches against the indexed video
    matches = app_state.matcher.find_matches(query_embedding, app_state.current_detections)
    appearances = app_state.matcher.group_into_appearances(matches)

    # Extract clips for each appearance
    results = app_state.clip_extractor.extract_clips_for_appearances(
        app_state.current_video_path,
        appearances
    )

    # Format timestamps nicely for frontend display
    from app.services.video_processor import VideoProcessor
    for r in results:
        r["start_timestamp"] = VideoProcessor.format_timestamp(r["start_sec"])
        r["end_timestamp"] = VideoProcessor.format_timestamp(r["end_sec"])

    return {
        "person_found": len(results) > 0,
        "appearance_count": len(results),
        "appearances": results
    }