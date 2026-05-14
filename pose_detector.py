from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class PoseResult:
    image: np.ndarray
    landmarks: Optional[object]


class PoseDetector:
    SUPPORTED_MODELS = ("pose", "hands", "face")

    def __init__(
        self,
        model: str = "pose",
        static_image_mode: bool = False,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        max_num_hands: int = 2,
        max_num_faces: int = 1,
        refine_face_landmarks: bool = False,
    ) -> None:
        self.model = self._normalize_model(model)
        self._drawing = mp.solutions.drawing_utils
        self._drawing_styles = mp.solutions.drawing_styles

        if self.model == "pose":
            self._model_module = mp.solutions.pose
            self._detector = self._model_module.Pose(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        elif self.model == "hands":
            self._model_module = mp.solutions.hands
            self._detector = self._model_module.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                model_complexity=model_complexity,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self._model_module = mp.solutions.face_mesh
            self._detector = self._model_module.FaceMesh(
                static_image_mode=static_image_mode,
                max_num_faces=max_num_faces,
                refine_landmarks=refine_face_landmarks,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    @classmethod
    def _normalize_model(cls, model: str) -> str:
        model_name = model.lower().replace("-", "_").strip()
        aliases = {
            "hand": "hands",
            "hands": "hands",
            "pose": "pose",
            "posture": "pose",
            "body": "pose",
            "face": "face",
            "face_mesh": "face",
        }
        if model_name not in aliases:
            supported = ", ".join(cls.SUPPORTED_MODELS)
            raise ValueError(f"model must be one of: {supported}")
        return aliases[model_name]

    def process_frame(self, frame: np.ndarray, draw: bool = True) -> PoseResult:
        if frame is None:
            raise ValueError("frame must not be None")
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a numpy.ndarray")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR image with shape (height, width, 3)")

        output = frame.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        result = self._detector.process(rgb_frame)

        landmarks = self._get_landmarks(result)
        if draw and landmarks is not None:
            self._draw_landmarks(output, landmarks)

        return PoseResult(image=output, landmarks=landmarks)

    def _get_landmarks(self, result: object) -> Optional[object]:
        if self.model == "pose":
            return result.pose_landmarks
        if self.model == "hands":
            return result.multi_hand_landmarks
        return result.multi_face_landmarks

    def _draw_landmarks(self, image: np.ndarray, landmarks: object) -> None:
        if self.model == "pose":
            self._drawing.draw_landmarks(
                image,
                landmarks,
                self._model_module.POSE_CONNECTIONS,
                landmark_drawing_spec=self._drawing_styles.get_default_pose_landmarks_style(),
            )
        elif self.model == "hands":
            for hand_landmarks in landmarks:
                self._drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    self._model_module.HAND_CONNECTIONS,
                    self._drawing_styles.get_default_hand_landmarks_style(),
                    self._drawing_styles.get_default_hand_connections_style(),
                )
        else:
            for face_landmarks in landmarks:
                self._drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=self._model_module.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self._drawing_styles.get_default_face_mesh_tesselation_style(),
                )
                self._drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=self._model_module.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self._drawing_styles.get_default_face_mesh_contours_style(),
                )

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
