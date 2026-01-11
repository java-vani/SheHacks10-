#imports
import cv2
import mediapipe as mp
import math
import json
import time
import random
import threading

#Gemini API setup
from google import genai

GEMINI_API_KEY = "<API GOES HERE>"  # Replace with your Gemini API key
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

#MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,  #To track one hand
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

#Math helpers
#clamp function,keep value within bounds
def clamp(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))

#dis2d, distance between 2D points 
def dist2d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

#angle_deg, angle ABC at B in degrees
def angle_deg(a, b, c):
    #angle ABC at B (x,y only)
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    dot = bax * bcx + bay * bcy
    mag1 = math.hypot(bax, bay)
    mag2 = math.hypot(bcx, bcy)
    #if either vector has zero length, angle is 0
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return math.degrees(math.acos(clamp(dot / (mag1 * mag2))))

#smoothes coordinate points of hand landmarks over time to reduce jitter
prev = None 
def smooth_points(curr, alpha=0.7):
    global prev
    if prev is None:
        prev = curr
        return curr
    out = [] #store smoothed points
    #loops through points and brings them closer to previous points based on alpha
    for p, c in zip(prev, curr):
        out.append((
            alpha * p[0] + (1 - alpha) * c[0],
            alpha * p[1] + (1 - alpha) * c[1],
            alpha * p[2] + (1 - alpha) * c[2],
        ))
    prev = out
    return out


#Landmark indices, uses mediapipe hand landmark model to define important points on hand using digits 
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

#fingers, mapping finger names to landmark indices
FINGERS = {
    "thumb":  (THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index":  (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring":   (RING_MCP, RING_PIP, RING_TIP),
    "pinky":  (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}

#UP / DOWN / CURVED thresholds
UP_ANGLE = 165
DOWN_ANGLE = 150

CURVED_FOLD_DIST = 0.55  #tip-to-MCP distance: smaller = more curled

#normalize function, normalizes hand landmarks
def normalize(lm_xyz):
    #move wrist to origin, scale by wrist to middle_mcp
    wrist = lm_xyz[WRIST]
    centered = [(x - wrist[0], y - wrist[1], z - wrist[2]) for (x, y, z) in lm_xyz]
    ref = centered[MIDDLE_MCP]
    scale = math.sqrt(ref[0]**2 + ref[1]**2 + ref[2]**2) or 1.0
    return [(x/scale, y/scale, z/scale) for (x, y, z) in centered]

#state_from_angle_and_fold, determines finger state based on angle and fold distance
def state_from_angle_and_fold(angle, fold_dist):
    if angle >= UP_ANGLE:
        return "UP"
    if angle >= DOWN_ANGLE:
        return "DOWN"
    if fold_dist <= CURVED_FOLD_DIST:
        return "CURVED"
    return "DOWN"

#build_features, builds features from hand landmarks
def build_features(lm_xyz):
    n = normalize(lm_xyz)

    states = {} #finger states
    angles = {} #finger angles
    fold_dists = {} #finger fold distances
    key_points = {} #important key points

    #x y coordinates of finger landmarks to compute angles and distances
    for name, (mcp, joint, tip) in FINGERS.items():
        a = (n[mcp][0], n[mcp][1])
        b = (n[joint][0], n[joint][1])
        c = (n[tip][0], n[tip][1])

        #compute angle at joint and fold distance
        ang = angle_deg(a, b, c)
        fold_dist = dist2d((n[mcp][0], n[mcp][1]), (n[tip][0], n[tip][1]))

        #store results
        angles[name] = round(ang, 1)
        fold_dists[name] = round(fold_dist, 3)
        states[name] = state_from_angle_and_fold(ang, fold_dist)

    #extra distances for between fingertips
    idx_tip = (n[INDEX_TIP][0], n[INDEX_TIP][1])
    mid_tip = (n[MIDDLE_TIP][0], n[MIDDLE_TIP][1])

    #store key points
    key_points = {
        "wrist": [round(n[WRIST][0], 3), round(n[WRIST][1], 3), round(n[WRIST][2], 3)],
        "thumb_tip": [round(n[THUMB_TIP][0], 3), round(n[THUMB_TIP][1], 3), round(n[THUMB_TIP][2], 3)],
        "index_tip": [round(n[INDEX_TIP][0], 3), round(n[INDEX_TIP][1], 3), round(n[INDEX_TIP][2], 3)],
        "middle_tip": [round(n[MIDDLE_TIP][0], 3), round(n[MIDDLE_TIP][1], 3), round(n[MIDDLE_TIP][2], 3)],
    }

    #distance between index and middle fingertips
    distances = {
        "index_middle": round(dist2d(idx_tip, mid_tip), 3),
    }

    #return all features
    return {"states": states, "angles": angles, "fold_dist": fold_dists, "distances": distances, "key_points": key_points}

#Letter detectors (simple rules)
def detect_A(feat):
    #A: thumb UP, fingers CURVED/DOWN (not UP)
    s = feat["states"]
    thumb_ok = s["thumb"] == "UP"
    fingers_curled = all(s[f] in ["CURVED", "DOWN"] for f in ["index", "middle", "ring", "pinky"])
    if thumb_ok and fingers_curled:
        return "A"
    return None

def detect_B(feat):
    #B: thumb CURVED, all fingers UP (extended straight)
    s = feat["states"]
    thumb_ok = s["thumb"] in ["CURVED"]
    fingers_up = all(s[f] == "UP" for f in ["index", "middle", "ring", "pinky"])
    if thumb_ok and fingers_up:
        return "B"
    return None

def detect_C(feat):
    #C: all fingers CURVED (including thumb)
    s = feat["states"]
    all_curved = all(s[f] == "CURVED" for f in ["thumb", "index", "middle", "ring", "pinky"])
    if all_curved:
        return "C"
    return None

def detect_letter(feat):
    
    #Try each detector in order
    a = detect_A(feat)
    if a:
        return a
    b = detect_B(feat)
    if b:
        return b
    c = detect_C(feat)
    if c:
        return c
    return None

#Gemini feedback (only when wrong)
def gemini_feedback(target, predicted, feat):
    if not client:
        return "Gemini disabled (no API key)."

    prompt = f"""
You are an ASL coach. The user attempted letter {target}, but the system predicted {predicted}.
Using the measurements below on how to correct the hand shape to make it {target}.
Be concrete: which finger to straighten/curl/spread. Be concise 250 characters max.

Measurements:
{json.dumps(feat, indent=2)}
""".strip()

    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return resp.text

#Global variable to store feedback from background thread
gemini_feedback_result = None
feedback_lock = threading.Lock()

#fetch_gemini_feedback_async, fetches Gemini feedback in a background thread
def fetch_gemini_feedback_async(target, predicted, feat):
    """Fetch Gemini feedback in a background thread"""
    global gemini_feedback_result
    try:
        result = gemini_feedback(target, predicted, feat)
        with feedback_lock:
            gemini_feedback_result = result
    except Exception as e:
        with feedback_lock:
            gemini_feedback_result = f"Error getting feedback: {str(e)}"

#TEST MODE state
letters = ["A", "B", "C"]
target = random.choice(letters)

attempts = 0
last_feedback = ""  #shown on screen
last_prediction = None
correct_time = None  #time when last correct answer happened
round_start = time.time()  #timer for 10-second limit
incorrect_time = None  #time when incorrect was triggered
gemini_feedback_result = None
gemini_thread = None

#prediction debounce
hand_present = False
hand_seen_time = None
PREDICT_DELAY = 1.0  #seconds to wait before making a prediction
ROUND_SECONDS = 5.0

print("ASL TEST MODE: A / B / C")
print("Make the sign. When correct, it will automatically move to the next letter.")
print("You have 5 seconds per letter. Press ESC to quit.\n")

#while true then process webcam frames
while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read from webcam")
        break

    #process frame with mediapipe
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    feat = None
    predicted = None

    #if hand landmarks detected, draw and process
    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        curr = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
        curr = smooth_points(curr, alpha=0.7)

        feat = build_features(curr)

        #Debounce prediction: wait until hand has been present for PREDICT_DELAY
        if not hand_present:
            hand_present = True
            hand_seen_time = time.time()

        #if enough time elapsed, make prediction
        if hand_seen_time is not None and (time.time() - hand_seen_time) >= PREDICT_DELAY:
            predicted = detect_letter(feat)
        else:
            predicted = None

        #show finger states
        s = feat["states"]
        status = f"T:{s['thumb']} I:{s['index']} M:{s['middle']} R:{s['ring']} P:{s['pinky']}"

        #show predicted
        cv2.putText(frame, f"Do you mean: {predicted if predicted else '...'}?", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (155, 25, 25), 2)
    else:
        #No hand detected: reset presence timer so prediction waits again
        hand_present = False
        hand_seen_time = None
        predicted = None
    #check for correct answer
    now = time.time()
    elapsed = now - round_start
    
    #if user is correct, then inform and move to next letter
    if predicted == target and predicted is not None:
        if last_prediction != predicted:
            # Just became correct
            correct_time = now
            last_feedback = ""
            last_prediction = predicted
            print(f"✅ Correct! {target} recognized. Moving to next letter...")
    #else, if incorrect, shows tip
    else:
        #Check if 5 seconds elapsed without correct answer - show tip
        if elapsed >= 5.0 and correct_time is None and incorrect_time is None and feat is not None:
            incorrect_time = now
            #Start background thread to fetch Gemini tip
            if gemini_thread is None or not gemini_thread.is_alive():
                gemini_feedback_result = None
                guess = predicted if predicted else "UNKNOWN"
                gemini_thread = threading.Thread(target=fetch_gemini_feedback_async, args=(target, guess, feat), daemon=True)
                gemini_thread.start()
                print(f"💡 Showing tip for {target}...")
        
        #resets prediction if hand shape changes
        if predicted is None:
            last_prediction = None

    #Check if Gemini feedback (tip) is ready
    if incorrect_time is not None and gemini_feedback_result is not None:
        with feedback_lock:
            last_feedback = "TIP:\n" + gemini_feedback_result
            gemini_feedback_result = None  #Clear it so we don't repeat

    #Auto-advance after showing "CORRECT" for 2 seconds
    if correct_time is not None and now - correct_time >= 2.0:
        target = random.choice(letters)
        
        correct_time = None
        last_feedback = ""
        round_start = time.time()
        incorrect_time = None

    #Display target
    cv2.putText(frame, f"Target: {target}", (10, 110),
                cv2.FONT_HERSHEY_COMPLEX, 1.0, (102, 0, 102), 3)

    #Show big CORRECT message if just got it right
    if correct_time is not None:
        # Draw large green "CORRECT" in center
        text = "CORRECT!"
        font = cv2.FONT_HERSHEY_COMPLEX
        font_scale = 3.0
        thickness = 5
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        text_y = (frame.shape[0] + text_size[1]) // 2
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (0, 255, 0), thickness)

    #prints tip if available to screen
    if last_feedback:
        y = 180
        for line in last_feedback.split("\n")[:4]:
            cv2.putText(frame, line[:250], (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 100), 2)
            y += 28

    #webcam window title
    cv2.imshow("ASL Test (A/B/C)", frame) 
    key = cv2.waitKey(1) & 0xFF

    if key == 27: #ESC
        break

#cleanup
cap.release()
cv2.destroyAllWindows()
