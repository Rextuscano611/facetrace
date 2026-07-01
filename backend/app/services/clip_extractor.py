import subprocess
import os
from app.services.video_processor import VideoProcessor

class ClipExtractor:
    def __init__(self, output_dir="temp_storage/clips"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def extract_clip(self, video_path, start_sec, end_sec, padding_sec=5, output_filename=None):
        """
        Cuts a short clip from the video around a detected appearance.
        
        start_sec, end_sec: the appearance window from matcher.py
        padding_sec: extra seconds added before/after for context
        
        Returns: path to the saved clip file
        """
        clip_start = max(0, start_sec - padding_sec)
        clip_duration = (end_sec - start_sec) + (2 * padding_sec)

        if output_filename is None:
            timestamp_label = VideoProcessor.format_timestamp(start_sec).replace(":", "-")
            output_filename = f"clip_{timestamp_label}.mp4"

        output_path = os.path.join(self.output_dir, output_filename)

        # -ss before -i = fast seek (jumps directly, doesn't decode from start)
        # -c copy = no re-encoding, just cuts the stream (very fast)
        command = [
            "ffmpeg",
            "-y",  # overwrite if file exists
            "-ss", str(clip_start),
            "-i", video_path,
            "-t", str(clip_duration),
            "-c", "copy",
            output_path
        ]

        result = subprocess.run(command, capture_output=True, text=True)

        if result.returncode != 0:
            print(f"FFmpeg error: {result.stderr}")
            return None

        return output_path

    def extract_clips_for_appearances(self, video_path, appearances, padding_sec=5):
        """
        Takes the list of appearances from matcher.group_into_appearances()
        and extracts a clip for each one.
        
        Returns: list of appearances with an added "clip_path" field
        """
        results = []

        for appearance in appearances:
            clip_path = self.extract_clip(
                video_path,
                appearance["start_sec"],
                appearance["end_sec"],
                padding_sec=padding_sec
            )

            appearance_with_clip = appearance.copy()
            appearance_with_clip["clip_path"] = clip_path
            results.append(appearance_with_clip)

        return results