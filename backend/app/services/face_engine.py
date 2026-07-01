import insightface
import numpy as np
import cv2

class FaceEngine:
    def __init__(self, det_size=(320, 320)):
        # Only load detection + recognition models — skip genderage and 3d landmarks
        self.app = insightface.app.FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider'],
            allowed_modules=['detection', 'recognition']  # skips genderage, landmark_3d_68, landmark_2d_106
        )
        self.app.prepare(ctx_id=0, det_size=det_size)

    def get_faces(self, image):
        """
        Takes an image (numpy array, BGR format from OpenCV)
        Returns list of detected faces with embeddings and bounding boxes
        """
        faces = self.app.get(image)
        results = []
        for face in faces:
            results.append({
                "embedding": face.embedding,  # 512D vector
                "bbox": face.bbox.astype(int).tolist(),  # [x1, y1, x2, y2]
                "confidence": float(face.det_score)
            })
        return results

    def get_single_face_embedding(self, image):
        """
        For photo upload - assumes one main face in photo
        Returns the embedding of the largest/most confident face
        """
        faces = self.app.get(image)
        if len(faces) == 0:
            return None
        
        best_face = max(faces, key=lambda f: f.det_score)
        return best_face.embedding

    @staticmethod
    def cosine_similarity(embedding1, embedding2):
        """
        Calculate similarity between two embeddings
        Returns value between -1 and 1 (closer to 1 = more similar)
        """
        a = np.array(embedding1)
        b = np.array(embedding2)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))