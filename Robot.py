#!/usr/bin/python3
# coding=utf8

import cv2
import sys
import time
import signal
import os
import numpy as np

import common.mecanum as mecanum
from common.ros_robot_controller_sdk import Board
from common.action_group_control import ActionGroupController
import mediapipe as mp

# -------------------- Voice verify imports --------------------
VOICE_OK = True
try:
    import json
    import wave
    import pyaudio
    import torchaudio

    try:
        from speechbrain.inference.speaker import EncoderClassifier
        voice_encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="tmpdir_vocoder"
        )
    except Exception:
        from speechbrain.pretrained import EncoderClassifier
        voice_encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="tmpdir_vocoder"
        )
except Exception as e:
    print("[VOICE] Voice verification dependencies missing:", repr(e))
    print("[VOICE] Lock feature will be DISABLED.")
    VOICE_OK = False

# -------------------- CLIP imports --------------------
CLIP_OK = True
try:
    import torch
    from PIL import Image
    from transformers import CLIPProcessor, CLIPModel
except Exception as e:
    print("[CLIP] CLIP dependencies missing:", repr(e))
    print("[CLIP] Search feature will be DISABLED.")
    CLIP_OK = False

if sys.version_info.major != 3:
    print('Please run this program with python3!')
    sys.exit(0)

# -------------------- Robot setup --------------------
chassis = mecanum.MecanumChassis()
board = Board()
AGC = ActionGroupController(board)

STREAM_URL = "http://127.0.0.1:8080?action=stream"

# -------------------- RGB helper --------------------
def set_rgb_off():
    board.set_rgb([[1, 0, 0, 0], [2, 0, 0, 0]])

def set_rgb_red():
    board.set_rgb([[1, 255, 0, 0], [2, 255, 0, 0]])

def set_rgb_green():
    board.set_rgb([[1, 0, 255, 0], [2, 0, 255, 0]])

def set_rgb_blue():
    board.set_rgb([[1, 0, 0, 255], [2, 0, 0, 255]])

# -------------------- Camera helpers --------------------
def open_camera(url):
    c = cv2.VideoCapture(url)
    try:
        c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return c

def flush_frames(cap_obj, grabs=20):
    for _ in range(grabs):
        try:
            cap_obj.grab()
        except Exception:
            break

def restart_camera(cap_obj):
    try:
        cap_obj.release()
    except Exception:
        pass
    time.sleep(0.25)

    url = STREAM_URL + f"&t={int(time.time()*1000)}"
    cap_new = open_camera(url)
    time.sleep(0.25)
    if cap_new.isOpened():
        flush_frames(cap_new, 25)
    return cap_new

def read_latest_frame(cap_obj, out_w=400, out_h=300, flush=25):
    flush_frames(cap_obj, flush)
    ret, img = cap_obj.read()
    if not ret:
        return None
    return cv2.resize(img, (out_w, out_h))

# -------------------- Movement functions (RIGHT hand unchanged) --------------------
def move_left():
    chassis.set_velocity(50, 180, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def move_right():
    chassis.set_velocity(50, 0, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def move_forward():
    chassis.set_velocity(50, 90, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def move_backward():
    chassis.set_velocity(50, 270, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def move_forward_left():
    chassis.set_velocity(50, 135, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def move_forward_right():
    chassis.set_velocity(50, 45, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def move_backward_left():
    chassis.set_velocity(50, 225, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def move_backward_right():
    chassis.set_velocity(50, 315, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def drift_clockwise():
    chassis.set_velocity(50, 180, 0.3)
    time.sleep(5)
    chassis.set_velocity(0, 0, 0)

def drift_anticlockwise():
    chassis.set_velocity(50, 0, -0.3)
    time.sleep(5)
    chassis.set_velocity(0, 0, 0)

def fast_move_forward():
    chassis.set_velocity(100, 90, 0)
    time.sleep(2)
    chassis.set_velocity(0, 0, 0)

def rotate_360_clockwise():
    chassis.set_velocity(0, 90, 0.3)
    time.sleep(3.3)
    chassis.set_velocity(0, 0, 0)

def rotate_360_anticlockwise():
    chassis.set_velocity(0, 90, -0.3)
    time.sleep(3.3)
    chassis.set_velocity(0, 0, 0)

def rotate_step_clockwise(deg=45):
    t = 3.3 * (float(deg) / 360.0)
    chassis.set_velocity(0, 90, 0.3)
    time.sleep(t)
    chassis.set_velocity(0, 0, 0)

def force_stop():
    chassis.set_velocity(0, 0, 0)

# -------------------- Continuous slow move (LEFT 10000 start, LEFT 11100 stop) --------------------
SLOW_MOVING = False

def slow_move_forward_start():
    global SLOW_MOVING
    chassis.set_velocity(25, 90, 0)
    SLOW_MOVING = True

def slow_move_forward_stop():
    global SLOW_MOVING
    chassis.set_velocity(0, 0, 0)
    SLOW_MOVING = False

# -------------------- Servo helpers --------------------
def set_servo_pulse(servo_id, pulse, dur=0.6):
    try:
        board.pwm_servo_set_position(float(dur), [[int(servo_id), int(pulse)]])
    except Exception as e:
        print(f"[SERVO] set_servo_pulse({servo_id},{pulse}) failed:", repr(e))

# ✅ CHANGE: robust moves for intermediate angles (helps “stuck on 2nd/3rd angle”)
_last_servo_pos = {5: 1500, 6: 1500, 1: 1500, 3: 1500, 4: 1500}

def move_servo_reliable(servo_id, target_pulse, min_dur=0.45, max_dur=1.2, retries=2):
    """
    More reliable servo move:
      - duration scales with distance
      - command sent twice (or more) to reduce missed steps
    """
    servo_id = int(servo_id)
    target_pulse = int(target_pulse)
    prev = int(_last_servo_pos.get(servo_id, 1500))
    dist = abs(target_pulse - prev)

    # distance-based duration (tuned for 500..2500 range)
    dur = min_dur + (dist / 2000.0) * 0.65   # up to ~1.1s for full sweep
    dur = float(max(min_dur, min(max_dur, dur)))

    for _ in range(max(1, int(retries))):
        set_servo_pulse(servo_id, target_pulse, dur=dur)
        time.sleep(0.05)  # tiny gap helps command stick on some boards

    _last_servo_pos[servo_id] = target_pulse
    return dur

def reset_the_servo():
    move_servo_reliable(1, 1500, retries=2); time.sleep(1.2)
    move_servo_reliable(3, 1500, retries=2); time.sleep(1.2)
    move_servo_reliable(4, 1500, retries=2); time.sleep(1.2)
    move_servo_reliable(5, 1500, retries=2); time.sleep(1.2)
    move_servo_reliable(6, 1500, retries=2); time.sleep(1.2)

def servo_waving_hi():
    reset_the_servo()
    for _ in range(6):
        set_servo_pulse(1, 1750, dur=0.3)
        time.sleep(0.3)
        set_servo_pulse(1, 1500, dur=0.3)
        time.sleep(0.3)

def servo_pickup_object():
    reset_the_servo()
    AGC.runAction('pickup_object')

# -------------------- Signal handling --------------------
start = True
def Stop(signum, frame):
    global start
    start = False
    print('Breaking')
    force_stop()
    set_rgb_off()

signal.signal(signal.SIGINT, Stop)

# -------------------- MediaPipe Hands --------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def fingers_status(hand_landmarks, hand_label):
    fingers = []

    thumb_tip_x = hand_landmarks.landmark[4].x
    thumb_ip_x  = hand_landmarks.landmark[3].x

    if hand_label == 'Right':
        fingers.append(1 if thumb_tip_x > thumb_ip_x else 0)
    else:
        fingers.append(1 if thumb_tip_x < thumb_ip_x else 0)

    for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        fingers.append(1 if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y else 0)

    return fingers

# -------------------- Voice verification core --------------------
MIC_DEVICE_ID = 0
RECORD_SECONDS = 3
CHUNK = 1024
TARGET_SAMPLE_RATE = 16000
ALLOW_THRESHOLD = 0.50
EMBEDDINGS_FILE = "allowed_voice_embeddings.json"

def record_wav(path="/tmp/voice_verify.wav"):
    audio = None
    stream = None
    try:
        audio = pyaudio.PyAudio()
        device_info = audio.get_device_info_by_index(MIC_DEVICE_ID)
        rec_rate = int(device_info["defaultSampleRate"])

        print(f"[VOICE] Recording {RECORD_SECONDS}s from MIC_DEVICE_ID={MIC_DEVICE_ID} @ {rec_rate}Hz...")
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=rec_rate,
            input=True,
            input_device_index=MIC_DEVICE_ID,
            frames_per_buffer=CHUNK
        )

        frames = []
        total_chunks = int(rec_rate / CHUNK * RECORD_SECONDS)
        for _ in range(total_chunks):
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)

        stream.stop_stream()
        stream.close()
        stream = None

        wf = wave.open(path, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(audio.get_sample_size(pyaudio.paInt16))
        wf.setframerate(rec_rate)
        wf.writeframes(b"".join(frames))
        wf.close()

        audio.terminate()
        audio = None
        return path

    except Exception as e:
        print(f"[VOICE] Recording error: {e}")
        try:
            if stream:
                stream.stop_stream()
                stream.close()
        except Exception:
            pass
        try:
            if audio:
                audio.terminate()
        except Exception:
            pass
        return None

def compute_embedding(audio_path):
    sig, fs = torchaudio.load(audio_path)

    if sig.shape[0] > 1:
        sig = sig.mean(dim=0, keepdim=True)

    if fs != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(fs, TARGET_SAMPLE_RATE)
        sig = resampler(sig)

    emb = voice_encoder.encode_batch(sig)
    emb_np = emb.squeeze().detach().cpu().numpy()
    return emb_np

def cosine_distance(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return 1.0 - (np.dot(a, b) / denom)

def load_allowed_embeddings():
    if not os.path.exists(EMBEDDINGS_FILE):
        return []
    try:
        with open(EMBEDDINGS_FILE, "r") as f:
            data = json.load(f)
        embs = [np.array(e, dtype=np.float32) for e in data.get("embeddings", [])]
        return embs
    except Exception as e:
        print(f"[VOICE] Failed to load embeddings file: {e}")
        return []

def is_allowed(embedding_np, allowed_embs):
    if not allowed_embs:
        return False, None, None
    dists = [cosine_distance(embedding_np, ref) for ref in allowed_embs]
    min_dist = float(min(dists))
    confidence = max(0.0, 1.0 - min_dist)
    allowed = (min_dist < ALLOW_THRESHOLD)
    return allowed, min_dist, confidence

def voice_verify_once():
    if not VOICE_OK:
        print("[VOICE] Voice verify disabled (missing libs). Allowing unlock.")
        return True

    allowed_embs = load_allowed_embeddings()
    if not allowed_embs:
        print("[VOICE] No saved embeddings found. Run: python3 test.py --enroll 5")
        return False

    set_rgb_blue()
    print("[VOICE] Say your verification phrase naturally...")

    wav_path = record_wav()
    if not wav_path:
        set_rgb_red()
        time.sleep(1.0)
        set_rgb_off()
        return False

    try:
        emb = compute_embedding(wav_path)
    except Exception as e:
        print("[VOICE] Embedding error:", e)
        set_rgb_red()
        time.sleep(1.0)
        set_rgb_off()
        return False

    allowed, dist, conf = is_allowed(emb, allowed_embs)
    if allowed:
        print(f"[VOICE] ✅ ALLOWED dist={dist:.4f} conf={conf:.2%}")
        set_rgb_green()
        time.sleep(1.2)
        set_rgb_off()
        return True
    else:
        print(f"[VOICE] 🚫 NOT ALLOWED dist={dist:.4f} conf={conf:.2%}")
        set_rgb_red()
        time.sleep(1.2)
        set_rgb_off()
        return False

# -------------------- CLIP config --------------------
clip_model = None
clip_processor = None
CLIP_DEVICE = "cpu"

REF_WAIT_SECONDS = 5
REF_SHOTS = 5
REF_SHOT_SETTLE_SECONDS = 3

ROI_W, ROI_H = 180, 180
FOUND_THRESH = 0.85

ROBOT_SCAN_TURNS = 8
LIVE_CHECK_SECONDS = 5.0
LIVE_CONFIRM_FRAMES = 3
FLUSH_GRABS = 25

SERVO5_BACK = 500
SERVO5_FRONT = 2500
SERVO6_LEFT = 500
SERVO6_RIGHT = 2500
SERVO6_STEPS = 4

# ✅ CHANGE: slightly longer settle (helps mid angles stick)
SERVO_SETTLE = 0.55

def _clip_init_if_needed():
    global clip_model, clip_processor, CLIP_DEVICE
    if not CLIP_OK:
        return False
    if clip_model is not None and clip_processor is not None:
        return True
    try:
        print("[AI] Loading CLIP model (first run may take time)...")
        CLIP_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(CLIP_DEVICE)
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        print("[AI] CLIP ready ✅  Device:", CLIP_DEVICE)
        return True
    except Exception as e:
        print("[CLIP] Failed to load CLIP:", repr(e))
        return False

def get_center_roi(frame, w=ROI_W, h=ROI_H):
    H, W = frame.shape[:2]
    cx, cy = W // 2, H // 2
    x1 = max(0, cx - w // 2)
    y1 = max(0, cy - h // 2)
    x2 = min(W, cx + w // 2)
    y2 = min(H, cy + h // 2)
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

def clip_embedding_from_frame(frame_bgr):
    roi, _ = get_center_roi(frame_bgr)
    img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    inputs = clip_processor(images=img, return_tensors="pt").to(CLIP_DEVICE)
    with torch.no_grad():
        emb = clip_model.get_image_features(**inputs)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.detach().cpu().numpy()[0]

def _clip_capture_reference(cap):
    global start

    set_rgb_blue()
    print(f"[SEARCH] Hold item in ROI. Capturing starts in {REF_WAIT_SECONDS}s...")

    t0 = time.time()
    while time.time() - t0 < REF_WAIT_SECONDS and start:
        frame = read_latest_frame(cap, 400, 300, FLUSH_GRABS)
        if frame is None:
            continue
        display = frame.copy()
        _, (x1, y1, x2, y2) = get_center_roi(display)
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
        remain = REF_WAIT_SECONDS - (time.time() - t0)
        cv2.putText(display, f"CAPTURE IN {remain:.1f}s", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow('frame', display)
        cv2.waitKey(1)

    ref_list = []
    for i in range(REF_SHOTS):
        if not start:
            break

        settle_t = time.time()
        while time.time() - settle_t < REF_SHOT_SETTLE_SECONDS and start:
            frame = read_latest_frame(cap, 400, 300, FLUSH_GRABS)
            if frame is None:
                continue
            display = frame.copy()
            _, (x1, y1, x2, y2) = get_center_roi(display)
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(display,
                        f"REF SHOT {i+1}/{REF_SHOTS} in {REF_SHOT_SETTLE_SECONDS - (time.time()-settle_t):.1f}s",
                        (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
            cv2.imshow('frame', display)
            cv2.waitKey(1)

        frame = read_latest_frame(cap, 400, 300, FLUSH_GRABS)
        if frame is None:
            continue

        display = frame.copy()
        _, (x1, y1, x2, y2) = get_center_roi(display)
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(display, f"CAPTURING REF {i+1}/{REF_SHOTS}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 0), 2)
        cv2.imshow('frame', display)
        cv2.waitKey(1)

        try:
            emb = clip_embedding_from_frame(frame)
            ref_list.append(emb)
            print(f"[SEARCH] Ref shot {i+1}/{REF_SHOTS} ✅")
        except Exception as e:
            print("[SEARCH] Ref shot failed:", repr(e))

    if not ref_list:
        print("[SEARCH] Reference failed ❌")
        set_rgb_off()
        return None

    ref = np.mean(np.stack(ref_list, axis=0), axis=0)
    n = np.linalg.norm(ref)
    if n > 0:
        ref = ref / n
    return ref

def _clip_live_search(cap, ref, label_text):
    global start
    confirm = 0
    t_live = time.time()

    while time.time() - t_live < LIVE_CHECK_SECONDS and start:
        frame = read_latest_frame(cap, 400, 300, FLUSH_GRABS)
        if frame is None:
            continue

        display = frame.copy()
        _, (x1, y1, x2, y2) = get_center_roi(display)
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)

        try:
            cur = clip_embedding_from_frame(frame)
            sim = float(np.dot(ref, cur))
        except Exception as e:
            sim = -1.0
            cv2.putText(display, f"Embed err: {repr(e)}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        if sim >= 0:
            cv2.putText(display, f"Similarity: {sim:.2f}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(display, label_text, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            if sim >= FOUND_THRESH:
                confirm += 1
            else:
                confirm = 0

            if confirm >= LIVE_CONFIRM_FRAMES:
                return True

        cv2.imshow('frame', display)
        cv2.waitKey(1)

    return False

def searching_for_an_item_robot_rotates_in_place(cap):
    global start
    if not _clip_init_if_needed():
        print("[SEARCH] CLIP not available.")
        return False

    move_servo_reliable(6, 1500, retries=2); time.sleep(0.2)
    move_servo_reliable(5, SERVO5_FRONT, retries=2); time.sleep(0.35)

    ref = _clip_capture_reference(cap)
    if ref is None:
        return False

    print("[SEARCH] Reference captured ✅  Starting ROBOT scan...")
    set_rgb_red()

    step_deg = 360.0 / float(ROBOT_SCAN_TURNS)
    for step in range(ROBOT_SCAN_TURNS):
        if not start:
            break

        rotate_step_clockwise(step_deg)
        label = f"Robot Scan {step+1}/{ROBOT_SCAN_TURNS}"
        if _clip_live_search(cap, ref, label):
            print("[SEARCH] Item FOUND ✅")
            set_rgb_green()
            time.sleep(1.5)
            set_rgb_off()
            force_stop()
            return True

    print("[SEARCH] Item NOT FOUND ❌")
    set_rgb_off()
    force_stop()
    return False

def _linspace_int(a, b, n):
    if n <= 1:
        return [int(a)]
    return [int(a + i * (b - a) / (n - 1)) for i in range(n)]

def searching_for_an_item_servo_surround_scan(cap):
    """
    LEFT 00011 [0,0,0,1,1]
    Phase A (behind):  servo5=500   then servo6 sweeps 500..2500 (4 angles)
    Phase B (front):   servo5=2500  then servo6 sweeps 500..2500 (4 angles)
    """
    global start
    if not _clip_init_if_needed():
        print("[SEARCH] CLIP not available.")
        return False

    force_stop()

    # capture ref while FRONT (stable)
    move_servo_reliable(6, 1500, retries=2); time.sleep(0.2)
    move_servo_reliable(5, SERVO5_FRONT, retries=2); time.sleep(0.45)

    ref = _clip_capture_reference(cap)
    if ref is None:
        return False

    print("[SEARCH] Reference captured ✅  Starting SERVO surround scan...")
    set_rgb_red()

    servo6_positions = _linspace_int(SERVO6_LEFT, SERVO6_RIGHT, SERVO6_STEPS)

    # ---- Phase A: BEHIND ----
    move_servo_reliable(5, SERVO5_BACK, retries=2)
    time.sleep(0.55)

    for i, p6 in enumerate(servo6_positions):
        if not start:
            break
        move_servo_reliable(6, p6, retries=2)
        time.sleep(SERVO_SETTLE)
        label = f"Behind {i+1}/{len(servo6_positions)}"
        if _clip_live_search(cap, ref, label):
            print("[SEARCH] Item FOUND ✅ (behind)")
            set_rgb_green()
            time.sleep(1.5)
            set_rgb_off()
            force_stop()
            return True

    # ---- Phase B: FRONT ----
    # ✅ CHANGE: add a longer settle right after switching to FRONT
    move_servo_reliable(5, SERVO5_FRONT, retries=2)
    time.sleep(0.85)

    for i, p6 in enumerate(servo6_positions):
        if not start:
            break
        move_servo_reliable(6, p6, retries=2)
        time.sleep(SERVO_SETTLE)
        label = f"Front {i+1}/{len(servo6_positions)}"
        if _clip_live_search(cap, ref, label):
            print("[SEARCH] Item FOUND ✅ (front)")
            set_rgb_green()
            time.sleep(1.5)
            set_rgb_off()
            force_stop()
            return True

    print("[SEARCH] Item NOT FOUND ❌")
    set_rgb_off()
    force_stop()
    return False

# -------------------- Gesture hold + cooldown --------------------
last_action_time = 0
COOLDOWN = 5
HOLD_TIME = 3
gesture_start_time = None
last_gesture = None
last_hand_for_gesture = None

# -------------------- Lock state --------------------
LOCKED = True
UNLOCK_GESTURE_DISABLED = False

# -------------------- Gesture action mapping --------------------
def gesture_action(hand_label, fingers, cap):
    global last_action_time, gesture_start_time, last_gesture, last_hand_for_gesture
    global LOCKED, UNLOCK_GESTURE_DISABLED

    now = time.time()
    current_gesture = tuple(fingers)
    current_hand = hand_label

    if current_gesture != last_gesture or current_hand != last_hand_for_gesture:
        gesture_start_time = now
        last_gesture = current_gesture
        last_hand_for_gesture = current_hand

    if not gesture_start_time or (now - gesture_start_time) < HOLD_TIME:
        return None

    if (now - last_action_time) < COOLDOWN:
        return None

    # ---------------- LOCKED MODE ----------------
    if LOCKED:
        if (not UNLOCK_GESTURE_DISABLED) and hand_label == 'Left' and fingers == [1, 1, 0, 0, 0]:
            print("[LOCK] Verification gesture detected. Starting voice verification...")
            ok = voice_verify_once()
            if ok:
                LOCKED = False
                UNLOCK_GESTURE_DISABLED = True
                print("[LOCK] ✅ Unlocked! Gestures enabled. (11000 disabled now)")

                reset_the_servo()

                last_action_time = time.time()
                gesture_start_time = None
                last_gesture = None
                last_hand_for_gesture = None

                return restart_camera(cap)
            else:
                print("[LOCK] 🚫 Still locked.")
                last_action_time = time.time()
        return None

    # ---------------- UNLOCKED MODE ----------------
    set_rgb_off()

    # after unlock: 11000 does nothing
    if hand_label == 'Left' and fingers == [1, 1, 0, 0, 0]:
        return None

    did_action = False
    do_camera_reset = True

    # ---------- Right hand (unchanged) ----------
    if hand_label == 'Right':
        if fingers == [1, 0, 0, 0, 0]:
            move_left(); did_action = True
        elif fingers == [1, 1, 0, 0, 0]:
            move_right(); did_action = True
        elif fingers == [1, 1, 1, 0, 0]:
            move_forward(); did_action = True
        elif fingers == [1, 1, 1, 1, 0]:
            move_backward(); did_action = True
        elif fingers == [1, 1, 1, 1, 1]:
            move_forward_left(); did_action = True
        elif fingers == [0, 1, 1, 1, 1]:
            move_forward_right(); did_action = True
        elif fingers == [0, 0, 1, 1, 1]:
            move_backward_left(); did_action = True
        elif fingers == [0, 0, 0, 1, 1]:
            move_backward_right(); did_action = True
        elif fingers == [0, 0, 0, 0, 1]:
            drift_clockwise(); did_action = True
        elif fingers == [0, 0, 0, 0, 0]:
            drift_anticlockwise(); did_action = True
        else:
            return None

    # ---------- Left hand ----------
    elif hand_label == 'Left':
        if fingers == [1, 0, 0, 0, 0]:
            slow_move_forward_start()
            did_action = True
            do_camera_reset = False

        elif fingers == [1, 1, 1, 0, 0]:
            force_stop()
            slow_move_forward_stop()
            did_action = True
            do_camera_reset = True

        elif fingers == [1, 1, 1, 1, 0]:
            fast_move_forward(); did_action = True
        elif fingers == [1, 1, 1, 1, 1]:
            rotate_360_clockwise(); did_action = True
        elif fingers == [0, 1, 1, 1, 1]:
            rotate_360_anticlockwise(); did_action = True

        elif fingers == [0, 0, 1, 1, 1]:
            searching_for_an_item_robot_rotates_in_place(cap)
            did_action = True

        elif fingers == [0, 0, 0, 1, 1]:
            searching_for_an_item_servo_surround_scan(cap)
            did_action = True

        elif fingers == [0, 0, 0, 0, 1]:
            servo_pickup_object(); did_action = True
        elif fingers == [0, 0, 0, 0, 0]:
            servo_waving_hi(); did_action = True
        else:
            return None

    last_action_time = time.time()
    gesture_start_time = None
    last_gesture = None
    last_hand_for_gesture = None

    if did_action:
        reset_the_servo()
        if do_camera_reset:
            return restart_camera(cap)

    return None

# -------------------- Main loop --------------------
if __name__ == '__main__':
    from kinematics.arm_move_ik import *
    AK = ArmIK()
    AK.board = board

    set_rgb_off()

    # reset at start
    reset_the_servo()

    cap = open_camera(STREAM_URL)
    if not cap.isOpened():
        print("Camera not opened")
        sys.exit(0)

    flush_frames(cap, 25)

    print("\n[START] Program started in LOCKED mode.")
    print("[LOCK] LEFT 11000 unlocks once (then disabled).")
    print("[MOVE] LEFT 10000 starts slow continuous move. LEFT 11100 stops it (then camera resets).")
    print("[CLIP] LEFT 00111: robot rotates 8 angles, 5s search each.")
    print("[CLIP] LEFT 00011: servo surround scan (behind+front), servo6 4 angles each, 5s search each.\n")

    while start:
        ret, img = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame_resize = cv2.resize(img, (400, 300))
        rgb_frame = cv2.cvtColor(frame_resize, cv2.COLOR_BGR2RGB)

        results = hands_detector.process(rgb_frame)

        if results.multi_hand_landmarks and results.multi_handedness:
            for idx, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                hand_label = handedness.classification[0].label
                hand_label = 'Right' if hand_label == 'Left' else 'Left'

                fingers = fingers_status(hand_landmarks, hand_label)

                cv2.putText(
                    frame_resize,
                    f'{hand_label} {fingers}',
                    (10, 30 + idx * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                mp_draw.draw_landmarks(frame_resize, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                if LOCKED:
                    cv2.putText(
                        frame_resize,
                        'LOCKED: use LEFT 11000 + voice verify',
                        (10, 290),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                new_cap = gesture_action(hand_label, fingers, cap)
                if new_cap is not None:
                    cap = new_cap

        else:
            cv2.putText(
                frame_resize,
                'No hand recognized',
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )
            if LOCKED:
                cv2.putText(
                    frame_resize,
                    'LOCKED: use LEFT 11000 + voice verify',
                    (10, 290),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

        cv2.imshow('frame', frame_resize)

        if cv2.waitKey(1) == 27:
            break

    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()
    force_stop()
    set_rgb_off()
