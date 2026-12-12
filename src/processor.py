import cv2
import os
from models import CatFlapPipeline
from state_machine import StateMachine, State
from crop import crop_region, CROP_PAD

def draw_info(frame, box, track_id, state, prey_conf, cat_conf):
    """Draws bounding box, ID, State, and Confidence on the frame."""
    x1, y1, x2, y2 = map(int, box)
    
    # Choose color based on state
    if state == State.CAT_WITH_PREY:
        color = (0, 0, 255) # Red for prey
    elif state == State.CAT_NO_PREY:
        color = (0, 255, 0) # Green for no prey
    elif state == State.GATHERING_HISTORY:
        color = (0, 165, 255) # Orange for gathering history
    else:
        color = (255, 255, 255)
        
    # Draw Bounding Box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Draw Label
    label = f"ID: {track_id} | {state.value} | Cat: {cat_conf:.2f} | Prey: {prey_conf:.2f}"
    
    # Background for text
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), color, -1)
    
    # Text
    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

class CatFlapProcessor:
    def __init__(self, save_uncertain_dir=None, use_tracking=True, history_length=30, threshold=0.3,
                 classifier_path="models/prey_gray.tflite", color_mode_classifier="grayscale",
                 apply_clahe_classifier=False, crop_pad=None, detector_path="models/cat_face_gray.tflite"):
        """Initializes the Cat Flap models, state machine, and configuration.

        use_tracking: True  -> ByteTrack assigns an ID per cat, each cat gets its own confidence history.
                      False -> all cats share one global history (Global Track ID 1), e.g. for very low FPS.
        history_length / threshold: state machine decision parameters (defaults = evaluated system 30 / 0.3).
        classifier_path / color_mode_classifier / apply_clahe_classifier / crop_pad: prey model on the face crop.
            Defaults = the evaluated segmentation model (prey_gray.tflite) with crop.CROP_PAD; the Pi server
            passes its classification model (yolo-cls) and the padding that model was trained with.
        """
        self.use_tracking = use_tracking
        self.pipeline = CatFlapPipeline(
            detector_path=detector_path,  # default: export of cat_face.pt (greyscale, 1 channel); the Pi passes its own
            classifier_path=classifier_path,              # default: export of prey_gray.pt (greyscale, 1 channel)
            apply_clahe_detector=False,
            apply_clahe_classifier=apply_clahe_classifier,
            color_mode_detector="grayscale",
            color_mode_classifier=color_mode_classifier
        )
        if crop_pad is not None:
            self.pipeline.crop_pad = tuple(crop_pad)  # read by run_prey_detector and the crop_inside check below
        # Relaxed ByteTrack: fewer ID switches at 8 FPS (see config/bytetrack_relaxed.yaml)
        self.pipeline.tracker = "config/bytetrack_relaxed.yaml"
        self.state_machine = StateMachine(history_length=history_length, threshold=threshold, max_missed_frames=30)
        
        self.save_uncertain_dir = save_uncertain_dir
        self.last_saved_frame = {}
        self.latest_crop = None
        self.last_num_detections = 0
        self.last_max_conf = 0.0

        # FPS Tracking
        import time
        self.fps = 0.0
        self.last_time = time.time()
        self.frame_count = 0
        
        if save_uncertain_dir:
            os.makedirs(save_uncertain_dir, exist_ok=True)
            print(f"Hard Negative Mining enabled. Saving uncertain frames to {save_uncertain_dir}")

    def process_frame(self, frame, frame_idx):
        """
        Runs the full detection, classification, tracking, and drawing pipeline on a single frame.
        Modifies the frame in-place.
        """
        import time
        pristine_frame = frame.copy()
        
        # 1 & 2. Run Object Detection and Tracking
        results = self.pipeline.run_detector(frame, track=self.use_tracking)
        # Number of cat faces in this frame (also unconfirmed tracks), used by the motion gate's idle probe
        self.last_num_detections = len(results.boxes) if results and results.boxes else 0
        self.last_max_conf = float(results.boxes.conf.max()) if self.last_num_detections else 0.0

        if results and results.boxes:
            boxes = results.boxes.xyxy.cpu().numpy()
            confidences = results.boxes.conf.cpu().numpy()
            if self.use_tracking:
                # ByteTrack only reports IDs for confirmed tracks; unconfirmed boxes are skipped this frame
                track_ids = results.boxes.id.int().cpu().tolist() if results.boxes.id is not None else [None] * len(boxes)
            else:
                track_ids = [1] * len(boxes)  # Global Track ID 1: all cats share one history
            
            prey_results = []
            
            for box, cat_conf, track_id in zip(boxes, confidences, track_ids):
                if track_id is None:
                    continue
                # 3. Run prey segmentation on the (bottom-extended) face crop
                prey_confidence, crop_img = self.pipeline.run_prey_detector(frame, box)
                if crop_img is not None:
                    self.latest_crop = crop_img
                # Crops reaching beyond the image border miss part of the prey area -> not added to the history
                _, crop_inside = crop_region(box, frame.shape[1], frame.shape[0], getattr(self.pipeline, 'crop_pad', CROP_PAD))
                prey_results.append((box, cat_conf, prey_confidence, track_id, crop_inside))
                
            # 4. Update State Machine
            if self.use_tracking:
                # One update per tracked cat -> separate confidence history per cat
                for box, cat_conf, prey_confidence, track_id, crop_inside in prey_results:
                    self.state_machine.update(track_id, prey_confidence, frame_idx, crop_inside)
            elif prey_results:
                # One update for the whole frame (highest prey confidence of all cats with a complete crop)
                complete = [p[2] for p in prey_results if p[4]]
                frame_max_prey_conf = max(complete) if complete else 0.0
                self.state_machine.update(1, frame_max_prey_conf, frame_idx, bool(complete))
            
            for box, cat_conf, prey_confidence, track_id, crop_inside in prey_results:
                current_state = self.state_machine.get_state(track_id)
                history_len = len(self.state_machine.tracks[track_id].confidence_history) if track_id in self.state_machine.tracks else 0
                print(f"[Frame {frame_idx}] Cat {track_id} | Prey Conf: {prey_confidence:.2f} | State: {current_state.value} | History: {history_len}/{self.state_machine.history_length}")
                
                # Hard Negative Mining (per track, at most every 30 frames)
                if self.save_uncertain_dir and 0.3 <= prey_confidence <= 0.6:
                    if track_id not in self.last_saved_frame or (frame_idx - self.last_saved_frame[track_id]) > 30:
                        filename = os.path.join(self.save_uncertain_dir, f"uncertain_f{frame_idx}_id{track_id}_conf{prey_confidence:.2f}.jpg")
                        cv2.imwrite(filename, pristine_frame)
                        self.last_saved_frame[track_id] = frame_idx
                
                # Draw results on frame
                draw_info(frame, box, track_id, current_state, prey_confidence, cat_conf)
        else:
            # If we want to debug silent frames (Optional, can be spammy)
            if frame_idx % 50 == 0:
                print(f"[Frame {frame_idx}] No cat detected in this frame.")
                
        # Clean up stale tracks and evaluate global flap state
        self.state_machine.process_global_state(frame_idx)
        
        # Calculate and Draw FPS
        current_time = time.time()
        self.frame_count += 1
        elapsed = current_time - self.last_time
        
        # Update FPS string every 1 second
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_time = current_time
            
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return frame
