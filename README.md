# catflap

Prey detection for a cat flap: YOLO26 cat face detection, ByteTrack tracking, prey segmentation on the
(bottom-extended) face crop and a state machine that aggregates the prey confidence over time.

## Structure

| Path | Content |
|---|---|
| `src/` | Pipeline: `models.py` (detector + segmentation), `processor.py`, `state_machine.py`, hardware (`catflap.py`) |
| `src/main.py`, `src/pi_main.py`, `src/pi_server.py` | Local test, Raspberry Pi test, Raspberry Pi server (`--no-tracking` disables ByteTrack) |
| `src/recorder.py`, `dropbox_setup.sh` | Pi server: one clip per detection episode in `recordings/`, labelled `prey`, `clean`, `face` (training mode opened the flap) or `nocat`; optional Dropbox upload (setup: `docs/DROPBOX_SETUP.md`) |
| `src/templates/index.html` | Web page of the Pi server: live view, operation mode (automatic / always open / always locked), status, events, recordings |
| `src/training.py` | Training mode of the Pi server: the flap opens for 30 s after a cat face was seen `--train-detections` times (default 3 in 10 s), even with prey, so the cats learn to look at the camera |
| `src/motion.py` | Motion gate for `pi_server.py`: detection only runs after motion (`--no-motion-gate`, `--motion-threshold`, `--motion-persist`, `--motion-pixel-threshold`, `--idle-after`); decision parameters via `--history` (default 10) and `--prey-threshold` (default 0.3). Idle probe for cats that sit still: wakes only after `--probe-hits` probes in a row with a face of at least `--probe-conf`, and backs off after `--probe-backoff` episodes without a cat (`--probe-max-interval`) |
| `src/thermal.py` | Thermal guard of the Pi server: at `--thermal-pause` (default 80 °C) or when the Pi throttles, the flap opens and the detection pauses; it resumes at `--thermal-resume` (default 70 °C) after at least `--thermal-min-pause` (default 300 s) |
| `src/tools/wake_analysis.py` | Replays the recorded clips (detector + motion detector) to tune the wake-up rules on the Pi: false wake-ups on no-cat clips vs found cats |
| `src/evaluation/` | Evaluation: `run_inference.py` (raw per-frame logs at 8 FPS) and `evaluate.py` (offline state machine replay + metrics) |
| `src/face_detection/`, `src/prey_detection/` | Dataset building and training |
| `src/tools/` | Utilities (Gemini image generation, grayscale conversion, model checks) |
| `src/tests/` | Unit tests |
| `models/` | Final models (`cat_face.tflite`, `cat_prey.tflite`, `.pt` originals, `1stage_ablation.pt`) |
| `videos/veo/` | Test videos (not versioned), `annotations/` ground truth, `PROMPTS.md` |
| `notebooks/` | Kaggle training notebooks |
| `archive/` | Earlier ablation studies (CLAHE, crop, state changes per 100 frames) and one-off thesis scripts |

## Evaluation

```
python src/evaluation/run_inference.py --config two_stage
python src/evaluation/run_inference.py --config one_stage
python src/evaluation/evaluate.py --run results/raw/two_stage_track_grayscale --sweep
```
