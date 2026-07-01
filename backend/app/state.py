from app.services.face_engine import FaceEngine
from app.services.video_processor import VideoProcessor
from app.services.matcher import FaceMatcher
from app.services.clip_extractor import ClipExtractor

class AppState:
    def __init__(self):
        print("Loading face engine (one-time startup cost)...")
        self.face_engine = FaceEngine()
        self.video_processor = VideoProcessor(self.face_engine)
        self.matcher = FaceMatcher(similarity_threshold=0.45)
        self.clip_extractor = ClipExtractor()

        # Current session data — reset when a new video is uploaded
        self.current_video_path = None
        self.current_detections = []  # list of {embedding, timestamp_sec, bbox, confidence}
        self.indexing_status = "idle"  # idle | processing | done | error
        self.indexing_progress = 0

    def reset_session(self):
        self.current_video_path = None
        self.current_detections = []
        self.indexing_status = "idle"
        self.indexing_progress = 0

# Single shared instance used across all routes
app_state = AppState()