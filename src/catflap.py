import time
import cv2

try:
    from gpiozero import Servo
except ImportError:
    print("Warning: gpiozero library not found. Servo control will not be available.")
    Servo = None

try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None

SENSOR_SIZE = (1296, 972)  # full field of view of the OV5647 (2x2 binned)
LORES_SIZE = (160, 120)  # small greyscale stream for the motion check (same size as MotionDetector works on)
IDLE_FRAME_US = 200000  # frame duration while idle (5 fps): the loop only checks for motion at ~5 Hz then


def load_tuning(name):
    """libcamera tuning file for Picamera2, e.g. "ov5647_noir.json" for a camera without IR filter
    (the standard ov5647.json assumes an IR filter, so daylight IR turns the image orange).
    None or "" = libcamera's default for the detected sensor."""
    if not name:
        return None
    try:
        tuning = Picamera2.load_tuning_file(name)
        print(f"[Catflap Sensor] Tuning file {name}")
        return tuning
    except Exception as e:
        print(f"[Catflap Sensor] Tuning file {name} not loaded ({e}), using the default")
        return None


class Catflap:
    """
    Base interface representing the physical Cat Flap hardware.
    Handles the camera initialization and defines the locking interface.
    """
    
    def __init__(self, video_source=None, flip=False, tuning=None):
        self.flip = flip
        self.is_locked_in = False
        self.is_locked_out = False
        
        # --- Camera Sensor Initialization ---
        self.video_source = video_source
        self.picam2 = None
        self.cap = None
        self.last_lores = None  # Y plane (grey) of the lores stream for the current frame, None without one
        self.has_lores = False
        self.active_frame_limits = None
        self.idle = False
        
        if self.video_source is None:
            if Picamera2 is None:
                raise RuntimeError("Error: Picamera2 is not installed and no alternative video_source was provided.")
            print("[Catflap Sensor] Initializing physical Picamera2...")
            self.picam2 = Picamera2(tuning=load_tuning(tuning))
            # Read out the full sensor area (2x2 binned 1296x972 mode on the OV5647) and let the ISP scale it
            # down to 640x480. Without the sensor setting, libcamera may pick a smaller mode that covers
            # less of the sensor (= looks zoomed in).
            # A second, small YUV stream (lores) from the ISP feeds the motion check: its Y plane is already a
            # small greyscale image, so the 640x480 frame needs no resize/colour conversion while idle.
            lores = {"size": LORES_SIZE, "format": "YUV420"}
            config = None
            for kwargs in ({"lores": lores, "sensor": {"output_size": SENSOR_SIZE}}, {"sensor": {"output_size": SENSOR_SIZE}},
                           {"lores": lores}, {}):
                try:
                    config = self.picam2.create_preview_configuration(main={"size": (640, 480)}, **kwargs)
                    self.picam2.configure(config)
                    break
                except Exception as e:
                    print(f"[Catflap Sensor] Camera configuration {list(kwargs)} not available ({e})")
            self.has_lores = config.get("lores") is not None
            self.active_frame_limits = tuple(config.get("controls", {}).get("FrameDurationLimits", (100, 83333)))
            print(f"[Catflap Sensor] lores stream: {self.has_lores}, frame duration limits {self.active_frame_limits} us")
            self.picam2.start()
            try:
                # Use the widest possible crop of the selected mode (no digital zoom)
                max_crop = self.picam2.camera_controls["ScalerCrop"][1]
                self.picam2.set_controls({"ScalerCrop": max_crop})
                metadata = self.picam2.capture_metadata()
                print(f"[Catflap Sensor] Sensor {self.picam2.camera_properties.get('PixelArraySize')}, "
                      f"mode {config.get('sensor')}, ScalerCrop {metadata.get('ScalerCrop')} (max {max_crop})")
            except Exception as e:
                print(f"[Catflap Sensor] Could not set/read ScalerCrop: {e}")
        else:
            print(f"[Catflap Sensor] Opening video source: {self.video_source}")
            self.cap = cv2.VideoCapture(self.video_source)
            if not self.cap.isOpened():
                raise RuntimeError(f"Error: Could not open video source {self.video_source}")

    def capture_continuous(self):
        if self.picam2 is not None:
            while True:
                try:
                    if self.has_lores:
                        request = self.picam2.capture_request()
                        try:
                            image = request.make_array("main")
                            # Y plane of the YUV420 buffer (rows beyond the height are U/V, columns beyond the width padding)
                            self.last_lores = request.make_array("lores")[:LORES_SIZE[1], :LORES_SIZE[0]]
                        finally:
                            request.release()
                    else:
                        image = self.picam2.capture_array("main")
                    if self.flip:
                        image = cv2.flip(image, -1)  # the lores image is not flipped: motion does not care
                    yield image
                except Exception as e:
                    if self.has_lores:
                        # Never lose the camera over the motion stream: fall back to the main frame only
                        print(f"[Catflap Sensor] lores stream failed ({e}), motion check uses the main frame")
                        self.has_lores, self.last_lores = False, None
                        continue
                    print(f"[Catflap Sensor] Camera stopped: {e}")
                    break
        elif self.cap is not None:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("[Catflap Sensor] End of video stream reached.")
                    break
                if self.flip:
                    frame = cv2.flip(frame, -1)
                yield frame

    def get_video_properties(self):
        if self.cap is not None:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            return width, height, fps
        return 640, 480, 30.0

    def set_idle(self, idle):
        """Slow the camera down while nothing happens (less ISP/libcamera work); full rate again when active."""
        if self.picam2 is None or idle == self.idle:
            return
        self.idle = idle
        limits = (IDLE_FRAME_US, IDLE_FRAME_US) if idle else self.active_frame_limits
        try:
            self.picam2.set_controls({"FrameDurationLimits": limits})
        except Exception as e:
            print(f"[Catflap Sensor] Could not set frame duration {limits}: {e}")

    def close(self):
        if self.picam2 is not None:
            self.picam2.stop()
        if self.cap is not None:
            self.cap.release()

    # --- Hardware Interface Methods ---
    def lock_in(self):
        raise NotImplementedError
        
    def unlock_in(self):
        raise NotImplementedError
        
    def lock_out(self):
        raise NotImplementedError
        
    def unlock_out(self):
        raise NotImplementedError


class SimulationCatflap(Catflap):
    """A simulated cat flap that just prints state changes."""
    def __init__(self, video_source=None, flip=False, tuning=None):
        super().__init__(video_source, flip, tuning)
        self.lock_in()
        self.lock_out()

    def lock_in(self):
        print("[Simulated Flap] 🔒 Entry LOCKED (Prey detected)")
        self.is_locked_in = True
        
    def unlock_in(self):
        print("[Simulated Flap] 🔓 Entry UNLOCKED (Clean cat)")
        self.is_locked_in = False
        
    def lock_out(self):
        print("[Simulated Flap] 🔒 Exit LOCKED")
        self.is_locked_out = True
        
    def unlock_out(self):
        print("[Simulated Flap] 🔓 Exit UNLOCKED")
        self.is_locked_out = False


class ServoCatflap(Catflap):
    """A simple DIY cat flap with a single servo blocking the door."""
    def __init__(self, gpio_pin=17, lock_value=1.0, unlock_value=-1.0, video_source=None, flip=False, tuning=None):
        super().__init__(video_source, flip, tuning)
        self.lock_value = lock_value
        self.unlock_value = unlock_value
        
        if Servo is None:
            print("WARNING: gpiozero not installed, servo won't move.")
            self.servo = None
        else:
            self.servo = Servo(gpio_pin)
            
        # Default state should be securely LOCKED!
        self.lock_in()

    def _move_servo(self, value):
        if self.servo is not None:
            self.servo.value = value
            time.sleep(0.5)
            self.servo.value = None

    def lock_in(self):
        if not self.is_locked_in:
            self._move_servo(self.lock_value)
            self.is_locked_in = True
            
    def unlock_in(self):
        if self.is_locked_in or self.is_locked_in is False:
            self._move_servo(self.unlock_value)
            self.is_locked_in = False
            
    def lock_out(self):
        # A simple single-servo flap blocks both ways usually, or is mechanically entry-only.
        print("Warning: lock_out not mechanically supported on basic ServoCatflap.")
        self.is_locked_out = True
        
    def unlock_out(self):
        self.is_locked_out = False


class SureCatflap(Catflap):
    """Advanced integration with a Sure Petcare API flap (Dual Lock)."""
    def __init__(self, video_source=None, flip=False, tuning=None):
        super().__init__(video_source, flip, tuning)
        # TODO: Initialize SureFlap API authentication here
        self.unlock_in()
        self.unlock_out()

    def lock_in(self):
        print("[SureFlap API] Sending lock_in command...")
        self.is_locked_in = True
        
    def unlock_in(self):
        print("[SureFlap API] Sending unlock_in command...")
        self.is_locked_in = False
        
    def lock_out(self):
        print("[SureFlap API] Sending lock_out command...")
        self.is_locked_out = True
        
    def unlock_out(self):
        print("[SureFlap API] Sending unlock_out command...")
        self.is_locked_out = False
