import cv2
import os
import json
import argparse
import threading
import time
from collections import deque
from flask import Flask, Response, render_template, jsonify, request, send_from_directory, abort
from flasgger import Swagger

from processor import CatFlapProcessor
from motion import MotionDetector, MotionGate, IdleProbe
from catflap import SimulationCatflap, ServoCatflap
from recorder import ClipRecorder, DropboxUploader, human_size
from system_stats import SystemMonitor
from thermal import ThermalGuard
from training import FaceTrainer
from state_machine import State, AccessState

app = Flask(__name__)
swagger = Swagger(app)

# Global variables for the background pipeline
pipeline_thread = None
current_frame_mjpeg = None
current_frame_seq = 0  # increases with every new JPEG, so the stream only sends new frames
stream_clients = 0  # open /video_feed connections; without one, no JPEG is encoded (saves CPU)
current_mode = "idle"
frame_lock = threading.Lock()

# Global hardware
flap = None
auto_lock_timer = None
processor = None  # set by camera_loop, read by the status API
flap_action_lock = threading.Lock()  # camera thread, timer and web requests all move the servo

# --- Operation mode override ---
# auto:   detection decides (default)
# open:   flap stays unlocked, detection only logs (e.g. so the cats get used to the new flap)
# locked: flap stays locked, detection only logs
# train:  flap opens for 30 s once a cat face was seen a few times, even with prey (teaches the cats to look at the camera)
OVERRIDE_MODES = ("auto", "open", "locked", "train")
MODE_TEXT = {"auto": "Mode: automatic (detection decides)",
             "open": "Mode: always open (detection only logs)",
             "locked": "Mode: always locked (detection only logs)",
             "train": "Mode: training (opens after a cat face was seen, prey is not blocked)"}
trainer = FaceTrainer()  # replaced with the CLI values at startup
OVERRIDE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pi_override.json")
override_mode = "auto"
events = deque(maxlen=15)  # recent events for the web page

recorder = None  # ClipRecorder, see recorder.py
system_monitor = None  # SystemMonitor, see system_stats.py
thermal = ThermalGuard()  # replaced with the CLI values at startup, see thermal.py
THERMAL_MODE = "thermal"  # current_mode while the detection is paused because the Pi is too hot

# Last access decision for the web page: GRANTED / DENIED (state machine) or TRAINING_OPEN (training mode).
# Kept with its time, so it is still visible after the cat has left.
last_decision = {"value": None, "time": None}

def set_decision(value):
    last_decision.update(value=value, time=time.strftime("%H:%M:%S"))

def log_event(text):
    print(f"[Event] {text}")
    events.appendleft({"time": time.strftime("%H:%M:%S"), "text": text})
    if recorder is not None:
        recorder.note(text)

def load_override():
    try:
        with open(OVERRIDE_FILE) as f:
            mode = json.load(f).get("mode", "auto")
        return mode if mode in OVERRIDE_MODES else "auto"
    except (OSError, ValueError):
        return "auto"

def save_override(mode):
    try:
        with open(OVERRIDE_FILE, "w") as f:
            json.dump({"mode": mode}, f)
    except OSError as e:
        print(f"[Override] Could not save mode: {e}")

def cancel_auto_lock():
    global auto_lock_timer
    if auto_lock_timer is not None:
        auto_lock_timer.cancel()
        auto_lock_timer = None

def auto_lock():
    """Timer target: lock again after an unlock, unless the flap is meant to stay open."""
    if override_mode == "open" or thermal.paused:
        return  # thermal pause: the flap stays open until the Pi has cooled down
    with flap_action_lock:
        flap.lock_in()
    trainer.reset()
    log_event("Auto-lock after 30 s")

def on_training_frame(max_conf, now):
    """Training mode: unlock (or keep unlocked) once enough cat faces were seen."""
    if trainer.update(max_conf, now):
        if flap.is_locked_in:
            log_event(f"Training: cat face seen {trainer.count}x, unlocking for 30 s")
            set_decision("TRAINING_OPEN")
            with flap_action_lock:
                flap.unlock_in()
        schedule_auto_lock()  # every further sighting keeps it open for another 30 s

def schedule_auto_lock():
    """Schedules the flap to automatically lock after 30 seconds."""
    global auto_lock_timer
    cancel_auto_lock()
    auto_lock_timer = threading.Timer(30.0, auto_lock)
    auto_lock_timer.daemon = True
    auto_lock_timer.start()

def apply_override(mode, persist=True):
    """Switches the operation mode and moves the flap accordingly."""
    global override_mode
    override_mode = mode
    if persist:
        save_override(mode)
    cancel_auto_lock()
    trainer.reset()
    if mode == "auto" and processor is not None:
        processor.state_machine.last_state = None  # a cat already in front of the flap triggers a fresh decision
    if thermal.paused:
        # Too hot: the flap stays open, the new mode takes effect once the Pi has cooled down
        log_event(MODE_TEXT[mode] + " (applies after the thermal pause)")
        return
    with flap_action_lock:
        if mode == "open":
            flap.unlock_in()
        else:
            # auto/train start from the safe locked state; the next clean cat / shown face unlocks again
            flap.lock_in()
    log_event(MODE_TEXT[mode])

def on_access_state_changed(access_state):
    """Event listener triggered by the StateMachine when the global access decision changes."""
    decision = "clean cat" if access_state == AccessState.GRANTED else "cat WITH PREY"
    set_decision(access_state.value)
    if thermal.paused:
        log_event(f"Detected {decision} (flap not moved, thermal pause)")
        return
    if override_mode != "auto":
        log_event(f"Detected {decision} (flap not moved, mode {override_mode})")
        return

    if access_state == AccessState.GRANTED:
        log_event("Clean cat detected, unlocking for 30 s")
        with flap_action_lock:
            flap.unlock_in()
        schedule_auto_lock()

    elif access_state == AccessState.DENIED:
        log_event("Cat WITH PREY detected, locking")
        # Cancel any pending auto-lock since we are locking immediately
        cancel_auto_lock()
        with flap_action_lock:
            flap.lock_in()

IDLE_INTERVAL = 0.2  # seconds between motion checks while idle (~5 Hz)
THERMAL_INTERVAL = 1.0  # seconds between stream frames while the detection is paused because of heat

def publish_frame(frame):
    global current_frame_mjpeg, current_frame_seq
    if stream_clients <= 0:
        return
    ret, buffer = cv2.imencode('.jpg', frame)
    if ret:
        with frame_lock:
            current_frame_mjpeg = buffer.tobytes()
            current_frame_seq += 1

def check_thermal(now):
    """Reads the latest SystemMonitor sample; on a change, opens the flap and pauses or resumes the detection.
    Returns the guard's change ('pause' / 'resume' / None)."""
    if system_monitor is None:
        return None
    s = system_monitor.latest
    change = thermal.update(s.get("temperature_c"), s.get("throttled_now"), now)
    if change == "pause":
        cancel_auto_lock()
        trainer.reset()
        with flap_action_lock:
            flap.unlock_in()
        log_event(f"Too hot ({thermal.reason}): flap opened, detection paused")
    elif change == "resume":
        log_event(f"Pi {thermal.reason}: detection resumed")
        apply_override(override_mode, persist=False)  # flap back to what the mode says (auto/train: locked)
    return change

def camera_loop(save_uncertain_dir, use_tracking=True, history_length=10, prey_threshold=0.3,
                motion_gate=True, motion_threshold=0.03, idle_after=5.0, probe=None, light_change=0.6,
                motion_persist=2, motion_pixel_threshold=35, prey_model=None, prey_color="grayscale",
                prey_clahe=False, prey_pad=None, face_model=None):
    """Background thread that continuously processes frames from the Catflap.

    With motion_gate, the detection pipeline only runs while something moves (or a cat is still tracked);
    otherwise only the cheap MotionDetector looks at ~5 frames per second. The IdleProbe (motion.py) still sends
    one idle frame through the full pipeline every few seconds, so a cat that sits still is found anyway.
    The ThermalGuard (thermal.py) pauses everything and opens the flap while the Pi is too hot.
    """
    global current_mode, processor

    prey_kwargs = {"color_mode_classifier": prey_color, "apply_clahe_classifier": prey_clahe, "crop_pad": prey_pad}
    if prey_model:
        prey_kwargs["classifier_path"] = prey_model
    if face_model:
        prey_kwargs["detector_path"] = face_model
    processor = CatFlapProcessor(save_uncertain_dir=save_uncertain_dir, use_tracking=use_tracking,
                                 history_length=history_length, threshold=prey_threshold, **prey_kwargs)
    # Subscribe to state changes to trigger the flap hardware
    processor.state_machine.subscribe(on_access_state_changed)

    probe = probe or IdleProbe()
    detector = MotionDetector(min_area=motion_threshold, light_change=light_change, persist=motion_persist,
                              pixel_threshold=motion_pixel_threshold)
    gate = MotionGate(idle_after=idle_after)
    current_mode = MotionGate.ACTIVE if not motion_gate else gate.mode
    print(f"[Config] prey_model={processor.pipeline.classifier_path} color={prey_color} clahe={prey_clahe} "
          f"pad={getattr(processor.pipeline, 'crop_pad', 'CROP_PAD')}")
    print(f"[Config] history={history_length} prey_threshold={prey_threshold} "
          f"motion_gate={'on' if motion_gate else 'off'} motion_threshold={motion_threshold} "
          f"persist={motion_persist} pixel_threshold={motion_pixel_threshold} light_change={light_change} "
          f"idle_after={idle_after}s probe={probe.interval}s conf>={probe.min_conf} x{probe.hits} "
          f"(back-off after {probe.backoff_after} empty episodes, max {probe.max_interval}s) "
          f"thermal pause>={thermal.pause_at}°C resume<={thermal.resume_at}°C after {thermal.min_pause}s "
          f"train={trainer.required} faces/{trainer.window}s conf>={trainer.min_conf}")

    frame_idx = 0  # counts processed frames only, so max_missed_frames keeps its meaning
    if motion_gate:
        flap.set_idle(True)  # the gate starts idle: camera at the slow idle rate
    last_thermal_check = float("-inf")
    episode_cat = False  # a cat face or a decision in the current active episode (for the probe back-off)
    decision_at_start = None
    try:
        # Loop continuously over frames from the smart flap hardware
        for frame in flap.capture_continuous():
            loop_start = time.time()

            # --- Thermal guard: too hot -> flap open, no detection, only a slow stream ---
            if loop_start - last_thermal_check >= 1.0:
                last_thermal_check = loop_start
                if check_thermal(loop_start) == "pause":
                    if recorder is not None:
                        clip = recorder.stop()
                        if clip:
                            print(f"[Recorder] Saved {os.path.basename(clip)}")
                    gate.mode = MotionGate.IDLE
                    flap.set_idle(True)
                    detector.background = None  # the scene may look different after the pause
            if thermal.paused:
                current_mode = THERMAL_MODE
                temp = system_monitor.latest.get("temperature_c") if system_monitor is not None else None
                cv2.putText(frame, f"THERMAL PAUSE {temp if temp is not None else '?'} C - flap open",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                publish_frame(frame)
                time.sleep(max(0.0, THERMAL_INTERVAL - (time.time() - loop_start)))
                continue
            if current_mode == THERMAL_MODE:
                current_mode = MotionGate.ACTIVE if not motion_gate else gate.mode

            processed = False
            # clips keep the frames without overlays; copied only when the frame may be recorded
            raw = frame.copy() if recorder is not None and not motion_gate else None
            if motion_gate:
                lores = getattr(flap, "last_lores", None)  # small grey camera stream, if the camera has one
                motion = detector.has_motion_gray(lores) if lores is not None else detector.has_motion(frame)
                if recorder is not None and (recorder.recording or motion or probe.due(loop_start)):
                    raw = frame.copy()
                reason = f"largest area {detector.last_blob:.1%}, changed {detector.last_ratio:.1%}"
                if not motion and gate.mode == MotionGate.IDLE and probe.due(loop_start):
                    # Idle probe: one full detection; wakes the gate only after clear faces on several probes
                    frame_idx += 1
                    processor.process_frame(frame, frame_idx)
                    processed = True
                    if probe.check(processor.last_max_conf, loop_start):
                        motion = True
                        reason = f"cat seen by idle probe ({processor.last_max_conf:.2f})"
                mode, changed = gate.step(motion, bool(processor.state_machine.tracks), loop_start)
                if changed:
                    print(f"[Motion] {mode.upper()} ({reason})")
                    flap.set_idle(mode == MotionGate.IDLE)  # camera frame rate: slow while idle
                    if mode == MotionGate.ACTIVE:
                        episode_cat = False
                        decision_at_start = dict(last_decision)
                    else:
                        cat_seen = episode_cat or last_decision != decision_at_start
                        probe.episode_end(cat_seen)
                        if probe.current_interval > probe.interval:
                            print(f"[Motion] {probe.empty_episodes} episodes without a cat in a row, "
                                  f"idle probe every {probe.current_interval:.0f} s")
                    if recorder is not None:
                        if mode == MotionGate.ACTIVE:
                            recorder.start(reason)
                        else:
                            clip = recorder.stop()
                            if clip:
                                print(f"[Recorder] Saved {os.path.basename(clip)}")
                current_mode = mode
            elif recorder is not None and not recorder.recording:
                recorder.start("motion gate off")  # without the gate: one clip until --record-max-minutes

            if current_mode == MotionGate.ACTIVE and not processed:
                frame_idx += 1
                processor.process_frame(frame, frame_idx)
                processed = True
            elif current_mode == MotionGate.IDLE:
                cv2.putText(frame, "IDLE (motion watch)",(10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
            if current_mode == MotionGate.ACTIVE and raw is not None:
                recorder.add(raw)
            if processed:
                if current_mode == MotionGate.ACTIVE and processor.last_max_conf >= probe.min_conf:
                    episode_cat = True
                # Face sightings: training unlock and clip statistics (also for idle probe frames)
                if override_mode == "train":
                    on_training_frame(processor.last_max_conf, loop_start)
                if recorder is not None:
                    recorder.face(processor.last_max_conf, trainer.min_conf)
            if override_mode != "auto":
                label = {"open": "OVERRIDE: ALWAYS OPEN", "locked": "OVERRIDE: ALWAYS LOCKED",
                         "train": f"TRAINING: faces {trainer.count}/{trainer.required}"}[override_mode]
                cv2.putText(frame, label, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

            publish_frame(frame)

            if current_mode == MotionGate.IDLE:
                # Keep the CPU (and the Pi) cool while nothing happens
                time.sleep(max(0.0, IDLE_INTERVAL - (time.time() - loop_start)))

    finally:
        if recorder is not None:
            recorder.stop()
        flap.close()

# --- API Endpoints ---

@app.route('/api/status', methods=['GET'])
def get_status():
    """
    Get the current lock status of the cat flap
    ---
    responses:
      200:
        description: Returns the lock status
        schema:
          type: object
          properties:
            is_locked_in:
              type: boolean
            is_locked_out:
              type: boolean
            mode:
              type: string
              description: "idle (only motion watch), active (detection running) or thermal (paused, Pi too hot, flap open)"
            override:
              type: string
              description: "auto, open or locked"
            decision:
              type: string
              description: "last access decision (GRANTED, DENIED, TRAINING_OPEN or null)"
            decision_time:
              type: string
              description: "time of that decision (HH:MM:SS)"
            thermal:
              type: object
              description: "thermal guard: paused, since, reason, peak_c, pause_at, resume_at"
            cats:
              type: array
              items:
                type: object
            events:
              type: array
              items:
                type: object
    """
    cats = []
    decision = None
    params = {}
    if processor is not None:
        sm = processor.state_machine
        cats = [{"id": tid, "state": t.current_state.value, "history": len(t.confidence_history)}
                for tid, t in list(sm.tracks.items())]
        decision = sm.last_state.value if sm.last_state else None
        params = {"history_length": sm.history_length, "prey_threshold": sm.threshold,
                  "prey_model": os.path.basename(processor.pipeline.classifier_path)}
    decision_time = None
    if last_decision["value"] is not None:
        # The last decision stays visible after the cat has left; includes training-mode openings
        decision, decision_time = last_decision["value"], last_decision["time"]
    return jsonify({"is_locked_in": flap.is_locked_in, "is_locked_out": flap.is_locked_out, "mode": current_mode,
                    "override": override_mode, "decision": decision, "decision_time": decision_time,
                    "thermal": thermal.status(), "cats": cats, "params": params,
                    "events": list(events),
                    "training": {"count": trainer.count, "required": trainer.required, "window": trainer.window}})

@app.route('/api/override', methods=['GET', 'POST'])
def override():
    """
    Get or set the operation mode
    ---
    parameters:
      - in: body
        name: body
        required: false
        schema:
          type: object
          properties:
            mode:
              type: string
              enum: [auto, open, locked, train]
              description: "auto = detection decides, open = always unlocked (cats get used to the flap), locked = always locked, train = opens for 30 s after a cat face was seen a few times, even with prey"
    responses:
      200:
        description: Current operation mode
      400:
        description: Unknown mode
    """
    if request.method == 'POST':
        mode = (request.get_json(silent=True) or {}).get("mode")
        if mode not in OVERRIDE_MODES:
            return jsonify({"error": f"mode must be one of {list(OVERRIDE_MODES)}"}), 400
        apply_override(mode)
    return jsonify({"override": override_mode, "is_locked_in": flap.is_locked_in})

@app.route('/api/system', methods=['GET'])
def system_status():
    """
    Health of the Raspberry Pi (temperature, throttling, CPU, fan, memory, disk) with a 30 min history
    ---
    responses:
      200:
        description: "health is ok, warm (>= 70 °C) or hot (>= 80 °C or the Pi is throttling)"
    """
    data = system_monitor.snapshot() if system_monitor is not None else {}
    data["detection_fps"] = round(processor.fps, 1) if processor is not None and current_mode == MotionGate.ACTIVE else 0.0
    data["thermal"] = thermal.status()
    return jsonify(data)

def _clip_faces(name):
    """Frames with a cat face in a clip (from its .json), None for clips recorded before this was logged."""
    try:
        with open(os.path.join(recorder.directory, name[:-4] + ".json")) as f:
            return json.load(f).get("face_frames")
    except (OSError, ValueError):
        return None

@app.route('/api/recordings', methods=['GET'])
def list_recordings():
    """
    List the recorded detection clips (newest first)
    ---
    responses:
      200:
        description: Clips with size and decision (prey, clean, nocat)
    """
    if recorder is None:
        return jsonify({"enabled": False, "clips": [], "count": 0})
    clips = recorder.clips()
    return jsonify({
        "enabled": True,
        "count": len(clips),
        "total": human_size(recorder.total_bytes()),
        "limit": human_size(recorder.max_bytes),
        "in_ram": recorder.directory.startswith("/dev/shm"),
        "dropbox": recorder.uploader.status if recorder.uploader is not None else None,
        "pending": recorder.uploader.pending if recorder.uploader is not None else None,
        "cleanup": recorder.uploader.cleaner.status if recorder.uploader is not None and recorder.uploader.enabled else None,
        "dropbox_free": human_size(recorder.uploader.cleaner.free_bytes)
                        if recorder.uploader is not None and recorder.uploader.cleaner.free_bytes is not None else None,
        "clips": [{"name": name, "size": human_size(size), "decision": decision,
                   "faces": _clip_faces(name),
                   "label": time.strftime("%d.%m. %H:%M:%S", time.localtime(mtime))}
                  for name, size, decision, mtime in clips[:30]],
    })

@app.route('/recordings/<path:name>')
def download_recording(name):
    """
    Download a recorded clip (.mp4) or its metadata (.json)
    ---
    parameters:
      - in: path
        name: name
        type: string
        required: true
    responses:
      200:
        description: The file
    """
    if recorder is None or not (name.endswith(".mp4") or name.endswith(".json")):
        abort(404)
    return send_from_directory(recorder.directory, name, as_attachment=True)

@app.route('/api/lock', methods=['POST'])
def lock_flap():
    """
    Manually lock the cat flap
    ---
    responses:
      200:
        description: Flap locked successfully
    """
    cancel_auto_lock()
    with flap_action_lock:
        flap.lock_in()
    log_event("Locked manually")
    return jsonify({"status": "success", "is_locked_in": flap.is_locked_in})

@app.route('/api/unlock', methods=['POST'])
def unlock_flap():
    """
    Manually unlock the cat flap (will auto-close after 30s unless the mode is 'open')
    ---
    responses:
      200:
        description: Flap unlocked successfully
    """
    with flap_action_lock:
        flap.unlock_in()
    schedule_auto_lock()
    log_event("Unlocked manually for 30 s")
    return jsonify({"status": "success", "is_locked_in": flap.is_locked_in})

# --- Web UI ---

def generate_mjpeg_stream():
    """Yields frames to the HTTP client from the global buffer (JPEGs are only encoded while a client is open)."""
    global stream_clients
    with frame_lock:
        stream_clients += 1
    try:
        yield from _mjpeg_frames()
    finally:
        with frame_lock:
            stream_clients -= 1

def _mjpeg_frames():
    last_seq = -1
    while True:
        with frame_lock:
            frame_data = current_frame_mjpeg
            seq = current_frame_seq

        if frame_data is not None and seq != last_seq:
            last_seq = seq
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')
        
        # Sleep slightly to prevent maxing out CPU in the stream generator
        time.sleep(0.05)

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/video_feed')
def video_feed():
    return Response(generate_mjpeg_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Raspberry Pi Flask Stream Server")
    parser.add_argument("--save_uncertain", type=str, default="", help="Directory to save uncertain frames")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP to bind to")
    parser.add_argument("--port", type=int, default=5000, help="Port to bind to")
    parser.add_argument("--gpio", type=int, default=17, help="GPIO pin for the servo")
    parser.add_argument("--video", type=str, default=None, help="Optional: Path to an input video file to use instead of the camera")
    parser.add_argument("--simulate-servo", action="store_true", help="Run without initializing the physical servo motor")
    parser.add_argument("--flip", action="store_true", help="Flip the camera feed 180 degrees")
    parser.add_argument("--tuning", default="ov5647_noir.json",
                        help="libcamera tuning file (ov5647_noir.json for a camera without IR filter; '' = libcamera default)")
    parser.add_argument("--no-tracking", dest="no_tracking", action="store_true", help="Disable ByteTrack; all cats share one global history")
    parser.add_argument("--history", type=int, default=5, help="Frames per cat before a decision (state machine history length)")
    # Prey model on the face crop. The Pi uses the yolo-cls clean/prey classifier; the thesis evaluation keeps
    # the segmentation model (prey_gray.tflite). Colour, CLAHE and padding must match how its training crops were made.
    parser.add_argument("--prey-model", type=str, default="models/prey_cls.tflite", help="Prey model (classification or segmentation) run on the face crop")
    parser.add_argument("--prey-color", choices=["grayscale", "rgb"], default="grayscale", help="Colour mode of the prey model's training crops")
    parser.add_argument("--prey-clahe", action="store_true", help="Apply CLAHE to the crop (only if the training crops had it)")
    # Face detector and prey padding belong together: the padding was fitted to this detector's boxes
    # (src/prey_detection/padding_sweep.py, 3 seeds; the prey classifier was trained on these crops).
    parser.add_argument("--face-model", type=str, default="models/cat_face_gray320.tflite", help="Cat face detector (greyscale TFLite)")
    parser.add_argument("--prey-pad", type=float, nargs=3, metavar=("SIDES", "TOP", "BOTTOM"), default=[0.0, -0.2, 0.6],
                        help="Crop padding relative to the face box (sides, top, bottom); fitted to --face-model")
    parser.add_argument("--prey-threshold", type=float, default=0.85, help="Mean prey confidence over the history from which a cat counts as carrying prey (test videos: no prey <= 0.72, prey >= 0.915; recalibrate on Pi clips with tools/calibrate_prey_threshold.py)")
    parser.add_argument("--no-motion-gate", dest="motion_gate", action="store_false", help="Run detection on every frame instead of only after motion")
    parser.add_argument("--motion-threshold", type=float, default=0.03, help="Share of the image (0..1) the largest moving area must cover for --motion-persist checks in a row")
    parser.add_argument("--motion-persist", type=int, default=2, help="Checks in a row (5 per second while idle) that must show such an area")
    parser.add_argument("--motion-pixel-threshold", type=int, default=35, help="Grey value difference (0..255) from which a pixel counts as changed")
    parser.add_argument("--light-change", type=float, default=0.6, help="Share of the image changing at once that counts as a light change, not motion (0 = off)")
    parser.add_argument("--train-detections", type=int, default=3, help="Training mode: cat faces needed before the flap opens")
    parser.add_argument("--train-window", type=float, default=10.0, help="Training mode: seconds in which those faces must be seen")
    parser.add_argument("--train-conf", type=float, default=0.25, help="Training mode: minimum face confidence that counts as a sighting")
    parser.add_argument("--idle-after", type=float, default=5.0, help="Seconds without motion (and without tracked cats) before detection pauses")
    parser.add_argument("--idle-probe", type=float, default=2.0, help="While idle, run one full detection every N seconds to find cats that sit still (0 = off)")
    parser.add_argument("--probe-conf", type=float, default=0.3, help="Idle probe: minimum face confidence that counts as a cat (the detector reports weak 'faces' on empty scenes)")
    parser.add_argument("--probe-hits", type=int, default=1, help="Idle probe: probes in a row with such a face before the pipeline wakes")
    parser.add_argument("--probe-backoff", type=int, default=3, help="Idle probe: after this many episodes without a cat in a row, the probe interval doubles per further one (0 = off)")
    parser.add_argument("--probe-max-interval", type=float, default=10.0, help="Idle probe: longest interval (s) reached by the back-off")
    parser.add_argument("--thermal-pause", type=float, default=80.0, help="CPU temperature (°C) at which the flap opens and the detection pauses (also when the Pi throttles)")
    parser.add_argument("--thermal-resume", type=float, default=70.0, help="Temperature (°C) at or below which the detection resumes")
    parser.add_argument("--thermal-min-pause", type=float, default=300.0, help="Minimum length (s) of a thermal pause")
    code_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    parser.add_argument("--no-record", dest="record", action="store_false", help="Do not save a video clip per detection episode")
    # Clips are kept in RAM (tmpfs) only until they are uploaded to Dropbox, so the USB stick sees no video writes
    parser.add_argument("--record-dir", type=str, default="/dev/shm/catflap_clips", help="Folder for the clips until their upload (RAM by default)")
    parser.add_argument("--record-max-mb", type=float, default=300.0, help="Oldest clips are dropped above this folder size (backlog while Dropbox is unreachable)")
    parser.add_argument("--record-max-minutes", type=float, default=5.0, help="Maximum length of one clip")
    parser.add_argument("--dropbox-env", type=str, default=os.path.join(code_dir, "dropbox.env"),
                        help="File with DROPBOX_APP_KEY / DROPBOX_APP_SECRET / DROPBOX_REFRESH_TOKEN; upload is off without it")
    parser.add_argument("--dropbox-keep-days", type=float, default=30.0, help="Clips older than this are deleted from Dropbox (0 = keep)")
    parser.add_argument("--dropbox-min-free-mb", type=float, default=300.0,
                        help="Below this free space, the oldest Dropbox clips are deleted (nocat first, clips with a cat last)")
    args = parser.parse_args()

    system_monitor = SystemMonitor(disk_path=code_dir)
    thermal = ThermalGuard(pause_at=args.thermal_pause, resume_at=args.thermal_resume, min_pause=args.thermal_min_pause)
    if args.record:
        uploader = DropboxUploader(args.dropbox_env, keep_days=args.dropbox_keep_days,
                                   min_free_bytes=int(args.dropbox_min_free_mb * 1024 ** 2))
        recorder = ClipRecorder(os.path.abspath(args.record_dir), max_bytes=int(args.record_max_mb * 1024 ** 2),
                                max_seconds=args.record_max_minutes * 60, uploader=uploader)
        print(f"[Recorder] Clips in {recorder.directory} (max {args.record_max_mb:.0f} MB), Dropbox: {uploader.status}")
        if not uploader.enabled:
            print("[Recorder] WARNING: Dropbox not configured, clips stay in the folder until the size limit drops them")
    
    # Initialize the central Catflap hardware
    try:
        if args.simulate_servo:
            flap = SimulationCatflap(video_source=args.video, flip=args.flip, tuning=args.tuning)
        else:
            flap = ServoCatflap(gpio_pin=args.gpio, video_source=args.video, flip=args.flip, tuning=args.tuning)
    except RuntimeError as e:
        print(e)
        exit(1)

    # Restore the operation mode from the last run (e.g. 'open' while the cats get used to the flap)
    trainer = FaceTrainer(required=args.train_detections, window=args.train_window, min_conf=args.train_conf)
    saved_mode = load_override()
    if saved_mode != "auto":
        apply_override(saved_mode, persist=False)
    else:
        log_event("Mode: automatic (detection decides)")

    # Start the camera processing loop in a background thread
    probe = IdleProbe(interval=args.idle_probe, min_conf=args.probe_conf, hits=args.probe_hits,
                      backoff_after=args.probe_backoff, max_interval=args.probe_max_interval)
    pipeline_thread = threading.Thread(
        target=camera_loop,
        args=(args.save_uncertain if args.save_uncertain else None, not args.no_tracking,
              args.history, args.prey_threshold, args.motion_gate, args.motion_threshold, args.idle_after, probe,
              args.light_change, args.motion_persist, args.motion_pixel_threshold,
              args.prey_model, args.prey_color, args.prey_clahe, args.prey_pad, args.face_model),
        daemon=True # Daemon thread dies when the main Flask app dies
    )
    pipeline_thread.start()
    
    print(f"Starting server at http://{args.host}:{args.port}")
    print(f"Swagger documentation available at http://{args.host}:{args.port}/apidocs")
    
    app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)
