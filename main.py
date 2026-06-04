"""
Hand Gesture Recognition - Smart Control Hub
Main loop controlling:
1. Left Hand  -> Pinch to control System Volume (0-100%)
2. Right Hand -> Pinch to control Screen Brightness (0-100%)
3. Fist (0 fingers open) -> Hold for 3s to Sleep PC
4. Victory Sign (Index + Middle open) -> Hold for 4s to Shutdown PC
"""

import cv2
import time
import numpy as np
from detector import HandDetector
from controller import SystemController

def get_fingers_up(lm_list, hand_label) -> list:
    """
    Determines which fingers are open (1) or closed (0).
    Returns list: [Thumb, Index, Middle, Ring, Pinky]
    """
    fingers = []
    
    # 1. Thumb detection (depends on hand orientation Left/Right)
    # MediaPipe swaps x coordinates based on Left vs Right classification
    if hand_label == "Right":
        if lm_list[4][1] < lm_list[3][1]:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if lm_list[4][1] > lm_list[3][1]:
            fingers.append(1)
        else:
            fingers.append(0)

    # 2. Other 4 fingers detection (using Y coordinates comparison)
    # In OpenCV, y-axis goes downwards, so smaller Y value means higher tip position
    finger_tips = [8, 12, 16, 20]
    for tip in finger_tips:
        if lm_list[tip][2] < lm_list[tip - 2][2]:
            fingers.append(1)
        else:
            fingers.append(0)
            
    return fingers

def main():
    # Initialize hardware capture
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("[Error] Could not open webcam stream.")
        return

    # Initialize AI models and controllers
    detector = HandDetector(detection_confidence=0.7, tracking_confidence=0.7)
    controller = SystemController()

    # Time tracking variables
    prev_time = 0
    sleep_start_time = None
    shutdown_start_time = None

    # Visual indicators state
    bar_height = 400
    display_percent = 0

    print("\n" + "="*50)
    print("      SMART SYSTEM GESTURE HUB INSTALLED")
    print("="*50)
    print("MAPPED ACTIONS:")
    print(" - LEFT Hand  : Pinch Thumb + Index -> SYSTEM VOLUME")
    print(" - RIGHT Hand : Pinch Thumb + Index -> SCREEN BRIGHTNESS")
    print(" - FIST (5 fingers closed) : Hold 3s -> SLEEP PC")
    print(" - VICTORY (Index + Middle) : Hold 4s -> SHUTDOWN PC")
    print("==================================================\n")

    while True:
        success, img = cap.read()
        if not success:
            continue

        # Flip horizontally for natural mirror feel
        img = cv2.flip(img, 1)

        # Detect hands and get positions
        img = detector.find_hands(img, draw=True)
        lm_list = detector.find_position(img, draw=False)
        hand_label = detector.get_hand_label(0) # Get label of primary hand

        # Default HUD Overlay Box background
        cv2.rectangle(img, (10, 60), (320, 130), (15, 10, 5), cv2.FILLED)
        cv2.rectangle(img, (10, 60), (320, 130), (59, 130, 246), 1)

        if len(lm_list) != 0:
            # 1. Classify finger states
            fingers = get_fingers_up(lm_list, hand_label)
            fingers_count = fingers.count(1)

            # ----------------------------------------------------
            # SYSTEM ACTION A: FIST GESTURE -> SLEEP DETECT
            # ----------------------------------------------------
            if fingers == [0, 0, 0, 0, 0]:
                if sleep_start_time is None:
                    sleep_start_time = time.time()
                
                elapsed = time.time() - sleep_start_time
                countdown = 3 - int(elapsed)
                
                # Show flashing sleep alert
                cv2.rectangle(img, (80, 180), (560, 300), (0, 0, 150), cv2.FILLED)
                cv2.rectangle(img, (80, 180), (560, 300), (0, 0, 255), 4)
                cv2.putText(img, "WARNING: PC SLEEP TRIGGERED", (100, 220), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(img, f"SLEEPING IN: {countdown}s", (210, 270), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 3)

                if elapsed >= 3.0:
                    sleep_start_time = None
                    controller.trigger_sleep()
                    
            # ----------------------------------------------------
            # SYSTEM ACTION B: VICTORY GESTURE -> SHUTDOWN DETECT
            # ----------------------------------------------------
            elif fingers == [0, 1, 1, 0, 0]:
                if shutdown_start_time is None:
                    shutdown_start_time = time.time()
                
                elapsed = time.time() - shutdown_start_time
                countdown = 4 - int(elapsed)
                
                # Show flashing shutdown alert
                cv2.rectangle(img, (80, 180), (560, 300), (0, 0, 200), cv2.FILLED)
                cv2.rectangle(img, (80, 180), (560, 300), (0, 0, 255), 5)
                cv2.putText(img, "WARNING: SYSTEM SHUTDOWN", (120, 220), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(img, f"SHUTDOWN IN: {countdown}s", (180, 270), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 3)

                if elapsed >= 4.0:
                    shutdown_start_time = None
                    controller.trigger_shutdown()
                    
            # ----------------------------------------------------
            # SYSTEM ACTION C: NORMAL CONTROLS (VOLUME / BRIGHTNESS)
            # ----------------------------------------------------
            else:
                # Cancel any pending power countdowns if hand changes gesture
                sleep_start_time = None
                shutdown_start_time = None

                # Extract thumb tip (4) and index tip (8) coordinates
                x1, y1 = lm_list[4][1], lm_list[4][2]
                x2, y2 = lm_list[8][1], lm_list[8][2]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                # Draw connectors
                cv2.circle(img, (x1, y1), 8, (255, 0, 0), cv2.FILLED)
                cv2.circle(img, (x2, y2), 8, (255, 0, 0), cv2.FILLED)
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.circle(img, (cx, cy), 6, (0, 0, 255), cv2.FILLED)

                dist = controller.calculate_distance((x1, y1), (x2, y2))
                bar_height = np.interp(dist, [25.0, 170.0], [400, 150])

                if hand_label == "Left":
                    # LEFT HAND: VOLUME CONTROL MODE
                    display_percent = controller.map_distance_to_volume(dist)
                    
                    # On-screen HUD info
                    cv2.putText(img, "HAND: LEFT (Volume)", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (16, 185, 129), 2)
                    cv2.putText(img, f"Volume: {display_percent}%", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    
                    # Visual Volume Bar (Cyan Color)
                    cv2.rectangle(img, (30, 150), (60, 400), (100, 100, 100), 2)
                    cv2.rectangle(img, (30, int(bar_height)), (60, 400), (255, 255, 0), cv2.FILLED)
                    cv2.putText(img, f"VOL: {display_percent}%", (20, 430), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

                elif hand_label == "Right":
                    # RIGHT HAND: BRIGHTNESS CONTROL MODE
                    display_percent = controller.map_distance_to_brightness(dist)
                    
                    # On-screen HUD info
                    cv2.putText(img, "HAND: RIGHT (Brightness)", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (139, 92, 246), 2)
                    cv2.putText(img, f"Brightness: {display_percent}%", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                    # Visual Brightness Bar (Purple Color)
                    cv2.rectangle(img, (30, 150), (60, 400), (100, 100, 100), 2)
                    cv2.rectangle(img, (30, int(bar_height)), (60, 400), (139, 92, 246), cv2.FILLED)
                    cv2.putText(img, f"BRIGHT: {display_percent}%", (20, 430), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        else:
            # If no hand is detected, cancel any active countdown timers
            sleep_start_time = None
            shutdown_start_time = None
            cv2.putText(img, "No hand detected", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Draw Title Bar Overlay
        cv2.rectangle(img, (0, 0), (640, 50), (20, 20, 20), cv2.FILLED)
        cv2.putText(img, "APEX CONTROL HUB", (210, 32), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)

        # Calculate and show FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(img, f"FPS: {int(fps)}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Show frame in OpenCV window
        cv2.imshow("Apex Gesture Hub", img)

        # Press 'q' or 'ESC' to exit
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        if cv2.getWindowProperty("Apex Gesture Hub", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[Apex Hub] Stream closed. Session ended successfully.")

if __name__ == "__main__":
    main()
