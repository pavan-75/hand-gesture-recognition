"""
System Controller Module
Interacts with Windows OS APIs to control system master volume, screen brightness,
and execute power operations (Sleep & Shutdown) based on gesture mappings.
"""

import os
import math
import sys
import numpy as np
from typing import Tuple

# Windows audio control (pycaw) imports
try:
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    PLATFORM_WINDOWS = True
except Exception:
    PLATFORM_WINDOWS = False

# Windows screen brightness control import
try:
    import screen_brightness_control as sbc
    BRIGHTNESS_SUPPORTED = True
except Exception:
    BRIGHTNESS_SUPPORTED = False


class SystemController:
    def __init__(self):
        """
        Initializes OS endpoints for Master Volume and Screen Brightness.
        """
        self.initialized = False
        self.volume_interface = None
        self.min_vol = -65.25
        self.max_vol = 0.0
        self.brightness_supported = BRIGHTNESS_SUPPORTED
        
        if PLATFORM_WINDOWS:
            try:
                # Initialize COM library for the calling thread (crucial for GUI loops)
                import comtypes
                try:
                    comtypes.CoInitialize()
                except Exception:
                    pass

                # Retrieve active audio speakers endpoint
                devices = AudioUtilities.GetSpeakers()
                
                # Handle different PyCaw wrapper versions
                if hasattr(devices, 'EndpointVolume'):
                    self.volume_interface = devices.EndpointVolume
                else:
                    interface = devices.Activate(
                        IAudioEndpointVolume._iid_, CLSCTX_ALL, None
                    )
                    self.volume_interface = cast(interface, POINTER(IAudioEndpointVolume))
                
                # Retrieve volume range thresholds
                volume_range = self.volume_interface.GetVolumeRange()
                self.min_vol = volume_range[0]
                self.max_vol = volume_range[1]
                self.initialized = True
                print(f"[SystemController] Audio Initialized successfully.")
            except Exception as e:
                print(f"[SystemController] Failed to bind to Audio APIs: {e}")
        else:
            print("[SystemController] Non-Windows OS. Audio operating in Simulation Mode.")

        if self.brightness_supported:
            try:
                # Test call to verify if system display hardware supports WMI commands (laptops do, desktop screens might not)
                curr_bright = sbc.get_brightness()
                print(f"[SystemController] Brightness Control active. Current level: {curr_bright}%")
            except Exception as e:
                self.brightness_supported = False
                print(f"[SystemController] Brightness Control inactive (monitor hardware incompatible or driver missing).")

    def calculate_distance(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        """
        Calculates the Euclidean distance between two coordinates.
        """
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def map_distance_to_volume(self, distance: float, min_dist: float = 25.0, max_dist: float = 170.0) -> int:
        """
        Maps finger pinch distance to system volume percentage and updates hardware.
        """
        volume_percentage = int(np.interp(distance, [min_dist, max_dist], [0, 100]))
        
        if self.initialized and self.volume_interface:
            try:
                scalar_val = volume_percentage / 100.0
                self.volume_interface.SetMasterVolumeLevelScalar(scalar_val, None)
            except Exception:
                try:
                    volume_db = np.interp(distance, [min_dist, max_dist], [self.min_vol, self.max_vol])
                    self.volume_interface.SetMasterVolumeLevel(volume_db, None)
                except Exception:
                    pass
                    
        return volume_percentage

    def map_distance_to_brightness(self, distance: float, min_dist: float = 25.0, max_dist: float = 170.0) -> int:
        """
        Maps finger pinch distance to monitor screen brightness percentage and updates hardware.
        """
        brightness_percentage = int(np.interp(distance, [min_dist, max_dist], [0, 100]))
        
        if self.brightness_supported:
            try:
                sbc.set_brightness(brightness_percentage)
            except Exception:
                pass
                
        return brightness_percentage

    def trigger_sleep(self):
        """
        Puts the Windows operating system into Sleep / Suspend Mode.
        """
        print("[SystemController] Executing system Sleep state...")
        if PLATFORM_WINDOWS:
            # Standby Command: powrprof.dll,SetSuspendState (Sleep mode)
            os.system("rundll32.exe powrprof.dll,SetSuspendState 0,1,0")
        else:
            print("[Simulation] PC goes to Sleep.")

    def trigger_shutdown(self):
        """
        Initiates a standard Windows operating system Shutdown procedure.
        """
        print("[SystemController] Executing system Shutdown state...")
        if PLATFORM_WINDOWS:
            # Shutdown command: /s (shutdown), /t 1 (delay 1 second)
            os.system("shutdown /s /t 1")
        else:
            print("[Simulation] PC Shuts Down.")
