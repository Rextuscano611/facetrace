import cv2
import time

class VideoProcessor:
    def __init__(self, face_engine):
        self.face_engine = face_engine

    def index_video(self, video_path, sample_rate_sec=1, progress_callback=None):
        """
        Processes video and extracts all face embeddings with timestamps.
        
        sample_rate_sec: how often to grab a frame (1 = every 1 second)
        progress_callback: optional function to report progress (for UI updates later)
        
        Returns: list of dicts like:
            { "embedding": [...], "timestamp_sec": 145.0, "bbox": [...] }
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if fps > 0 else 0

        frame_interval = int(fps * sample_rate_sec)  # e.g. every 30 frames if fps=30
        if frame_interval < 1:
            frame_interval = 1

        print(f"Video info: {duration_sec:.1f} sec, {fps:.1f} fps, {total_frames} total frames")
        print(f"Sampling every {frame_interval} frames (~{sample_rate_sec} sec)")

        all_detections = []
        frame_number = 0
        processed_count = 0
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break  # end of video

            # Only process frames at our sample interval
            if frame_number % frame_interval == 0:
                timestamp_sec = frame_number / fps if fps > 0 else 0
                
                faces = self.face_engine.get_faces(frame)
                
                for face in faces:
                    all_detections.append({
                        "embedding": face["embedding"],
                        "timestamp_sec": timestamp_sec,
                        "bbox": face["bbox"],
                        "confidence": face["confidence"]
                    })
                
                processed_count += 1
                
                if progress_callback:
                    progress_pct = (frame_number / total_frames) * 100 if total_frames > 0 else 0
                    progress_callback(progress_pct, timestamp_sec, duration_sec)
                
                # Print progress every 50 sampled frames so you can see it's alive
                if processed_count % 50 == 0:
                    elapsed = time.time() - start_time
                    print(f"Processed {processed_count} sampled frames | "
                          f"timestamp: {timestamp_sec:.1f}s / {duration_sec:.1f}s | "
                          f"faces found so far: {len(all_detections)} | "
                          f"elapsed: {elapsed:.1f}s")

            frame_number += 1

        cap.release()
        
        total_time = time.time() - start_time
        print(f"\nIndexing complete!")
        print(f"Total sampled frames processed: {processed_count}")
        print(f"Total face detections: {len(all_detections)}")
        print(f"Total time taken: {total_time:.1f} sec")

        return all_detections

    @staticmethod
    def format_timestamp(seconds):
        """Convert seconds to HH:MM:SS format"""
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"