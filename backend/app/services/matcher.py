from app.services.face_engine import FaceEngine

class FaceMatcher:
    def __init__(self, similarity_threshold=0.45):
        """
        similarity_threshold: minimum cosine similarity to count as a match
        Typical range: 0.4 (loose) to 0.6 (strict)
        """
        self.similarity_threshold = similarity_threshold

    def find_matches(self, query_embedding, video_detections):
        """
        query_embedding: 512D vector from uploaded photo
        video_detections: list of dicts from VideoProcessor.index_video()
                           [{ "embedding": [...], "timestamp_sec": ..., "bbox": ..., "confidence": ... }]

        Returns: list of matched detections with similarity scores, sorted by timestamp
        """
        matches = []

        for detection in video_detections:
            score = FaceEngine.cosine_similarity(query_embedding, detection["embedding"])

            if score >= self.similarity_threshold:
                matches.append({
                    "timestamp_sec": detection["timestamp_sec"],
                    "similarity": float(score),
                    "bbox": detection["bbox"]
                })

        # Sort by time so results read chronologically
        matches.sort(key=lambda m: m["timestamp_sec"])
        return matches

    def group_into_appearances(self, matches, gap_threshold_sec=5):
        """
        Groups consecutive timestamp matches into single 'appearance events'.
        
        gap_threshold_sec: if two matches are within this many seconds of each other,
                            they're considered the same continuous appearance.

        Returns: list of appearance windows
            [{ "start_sec": 2400, "end_sec": 2415, "avg_similarity": 0.62 }]
        """
        if not matches:
            return []

        appearances = []
        current_group = [matches[0]]

        for match in matches[1:]:
            last_time = current_group[-1]["timestamp_sec"]
            
            if match["timestamp_sec"] - last_time <= gap_threshold_sec:
                # Still part of the same appearance
                current_group.append(match)
            else:
                # Gap too big — close this group, start a new one
                appearances.append(self._summarize_group(current_group))
                current_group = [match]

        # Don't forget the last group
        appearances.append(self._summarize_group(current_group))

        return appearances

    def _summarize_group(self, group):
        avg_similarity = sum(m["similarity"] for m in group) / len(group)
        return {
            "start_sec": group[0]["timestamp_sec"],
            "end_sec": group[-1]["timestamp_sec"],
            "avg_similarity": round(avg_similarity, 3),
            "detection_count": len(group)
        }