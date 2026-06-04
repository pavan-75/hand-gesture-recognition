"""
Hand Landmark Detection Module
Wraps Google's MediaPipe Hands framework to provide clean, modular, and reusable APIs 
for detecting hands and retrieving coordinates of 21 standard hand landmarks.
"""

import cv2
import mediapipe as mp
from typing import List, Tuple, Dict, Any

class HandDetector:
    def __init__(
        self,
        mode: bool = False,
        max_hands: int = 2,
        model_complexity: int = 1,
        detection_confidence: float = 0.5,
        tracking_confidence: float = 0.5
    ):
        """
        Initializes the MediaPipe Hands model.
        
        Args:
            mode: If True, treats input images as batch instead of video frames.
            max_hands: Maximum number of hands to detect.
            model_complexity: Complexity of the hand landmark model (0 or 1).
            detection_confidence: Minimum confidence score for detection to be considered successful.
            tracking_confidence: Minimum confidence score for hand tracking.
        """
        self.mode = mode
        self.max_hands = max_hands
        self.model_complexity = model_complexity
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        # MediaPipe Hands pipeline components
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None

    def find_hands(self, img: cv2.Mat, draw: bool = True) -> cv2.Mat:
        """
        Processes a frame and optional draws hand connections.
        
        Args:
            img: BGR image frame from OpenCV.
            draw: Flag to determine if landmarks should be drawn on the frame.
            
        Returns:
            The processed frame (drawn or original).
        """
        # MediaPipe requires RGB format, but OpenCV captures in BGR
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks and draw:
            for hand_lms in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img, 
                    hand_lms, 
                    self.mp_hands.HAND_CONNECTIONS
                )
        return img

    def find_position(self, img: cv2.Mat, hand_number: int = 0, draw: bool = True) -> List[List[int]]:
        """
        Finds landmarks of a specific hand and returns their pixel coordinates.
        
        Args:
            img: Image frame to calculate boundary coordinates.
            hand_number: Index of the detected hand (default 0 for first hand).
            draw: Flag to highlight detected landmarks with custom drawings.
            
        Returns:
            A list of 21 landmarks, where each item is [id, x, y].
        """
        landmark_list = []
        
        if self.results and self.results.multi_hand_landmarks:
            # Check if requested hand index exists
            if len(self.results.multi_hand_landmarks) > hand_number:
                selected_hand = self.results.multi_hand_landmarks[hand_number]
                h, w, c = img.shape
                
                for lm_id, lm in enumerate(selected_hand.landmark):
                    # Convert normalized 0.0-1.0 coordinates into pixel coordinates
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmark_list.append([lm_id, cx, cy])
                    
                    if draw:
                        # Draw a small filled circle on specific landmarks for visibility
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
                        
        return landmark_list

    def get_hand_label(self, hand_number: int = 0) -> str:
        """
        Determines if the detected hand is Left or Right.
        
        Args:
            hand_number: Index of the hand.
            
        Returns:
            'Left', 'Right', or 'Unknown'.
        """
        if self.results and self.results.multi_handedness:
            if len(self.results.multi_handedness) > hand_number:
                # MediaPipe swaps classification (camera mirror effect), 
                # so the label depends on user orientation. We return raw classification here.
                return self.results.multi_handedness[hand_number].classification[0].label
        return "Unknown"
