import cv2
import time
import threading
import numpy as np
import sqlite3
import datetime
from deepface import DeepFace
from collections import deque

# --- Configuration ---
RAW_EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
# Mapping DeepFace emotions to Student Engagement States
# Attentive (Neutral), Confused (Fear/Surprise/Angry), Bored (Sad/Disgust), Happy (Happy)
STUDENT_STATES = {
    "Attentive": (0, 255, 0),       # Green
    "Confused": (0, 165, 255),      # Orange
    "Bored": (255, 0, 0),           # Blue
    "Happy": (0, 255, 255)          # Yellow
}

# Graph Colors (BGR) for raw emotions (still kept for background analysis)
COLORS = {
    "angry": (0, 0, 255),       "disgust": (0, 100, 0),
    "fear": (128, 0, 128),      "happy": (0, 255, 255),
    "sad": (255, 0, 0),         "surprise": (0, 165, 255),
    "neutral": (200, 200, 200)
}

SMOOTHING_ALPHA = 0.2
GRAPH_HISTORY = 100
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
SNAPSHOT_INTERVAL = 2.0  # seconds
CONFUSION_THRESHOLD_SECONDS = 30.0

class EngagementDatabase:
    def __init__(self, db_name="study_session.db"):
        self.conn = sqlite3.connect(db_name, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self._init_db()

    def _init_db(self):
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_type TEXT,
                start_time TIMESTAMP,
                end_time TIMESTAMP
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS emotion_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                timestamp TIMESTAMP,
                primary_emotion TEXT,
                intensity REAL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            )
        """)
        self.conn.commit()

    def create_session(self, session_type):
        self.cursor.execute("INSERT INTO sessions (session_type, start_time) VALUES (?, ?)", 
                            (session_type, datetime.datetime.now()))
        self.conn.commit()
        return self.cursor.lastrowid

    def log_snapshot(self, session_id, emotion, intensity):
        self.cursor.execute("INSERT INTO emotion_snapshots (session_id, timestamp, primary_emotion, intensity) VALUES (?, ?, ?, ?)",
                            (session_id, datetime.datetime.now(), emotion, intensity))
        self.conn.commit()

    def end_session(self, session_id):
        self.cursor.execute("UPDATE sessions SET end_time = ? WHERE session_id = ?", 
                            (datetime.datetime.now(), session_id))
        self.conn.commit()

    def get_report(self, session_id):
        # Total Duration
        self.cursor.execute("SELECT start_time, end_time FROM sessions WHERE session_id = ?", (session_id,))
        row = self.cursor.fetchone()
        if not row: return {"duration": "N/A", "breakdown": {}, "peak_boredom": "N/A"}
        
        start, end = row
        if not end: end = datetime.datetime.now() # Fallback
        
        # Parse timestamps if they are strings (SQLite default)
        if isinstance(start, str): start = datetime.datetime.fromisoformat(start)
        if isinstance(end, str): end = datetime.datetime.fromisoformat(end)
        duration = end - start

        # Emotion breakdown
        self.cursor.execute("SELECT primary_emotion, COUNT(*) FROM emotion_snapshots WHERE session_id = ? GROUP BY primary_emotion", (session_id,))
        counts = self.cursor.fetchall()
        total_snapshots = sum(c[1] for c in counts)
        breakdown = {emo: (count/total_snapshots*100) for emo, count in counts} if total_snapshots > 0 else {}

        # Peak Boredom
        # Simple heuristic: Find the minute with the most 'Bored' snapshots
        self.cursor.execute("""
            SELECT strftime('%H:%M', timestamp) as minute, COUNT(*) 
            FROM emotion_snapshots 
            WHERE session_id = ? AND primary_emotion = 'Bored' 
            GROUP BY minute 
            ORDER BY COUNT(*) DESC 
            LIMIT 1
        """, (session_id,))
        peak_boredom = self.cursor.fetchone()
        
        return {
            "duration": str(duration).split('.')[0], # Remove microseconds
            "breakdown": breakdown,
            "peak_boredom": peak_boredom[0] if peak_boredom else "None"
        }

class EmotionAnalyzer:
    """
    Runs DeepFace analysis in a separate thread.
    """
    def __init__(self):
        self.frame_lock = threading.Lock()
        self.current_frame = None
        self.latest_result = {e: 0.0 for e in RAW_EMOTIONS}
        self.latest_result["neutral"] = 100.0
        self.face_region = None 
        self.running = True
        self.new_frame_available = False
        self.face_detected = False
        
        self.thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self.thread.start()

    def update_frame(self, frame):
        with self.frame_lock:
            self.current_frame = frame.copy()
            self.new_frame_available = True

    def get_emotions(self):
        return self.latest_result, self.face_detected, self.face_region

    def stop(self):
        self.running = False
        self.thread.join()

    def _analysis_loop(self):
        while self.running:
            frame_to_process = None
            with self.frame_lock:
                if self.new_frame_available:
                    frame_to_process = self.current_frame
                    self.new_frame_available = False
            
            if frame_to_process is not None:
                try:
                    objs = DeepFace.analyze(
                        frame_to_process, 
                        actions=['emotion'], 
                        enforce_detection=True, 
                        detector_backend='opencv', 
                        silent=True
                    )
                    
                    if objs:
                        result = objs[0]
                        self.latest_result = result['emotion']
                        region = result['region']
                        self.face_region = (region['x'], region['y'], region['w'], region['h'])
                        self.face_detected = True
                    else:
                        self.face_detected = False
                except:
                    # DeepFace raises exception if enforce_detection=True and no face found
                    self.face_detected = False
                    self.face_region = None
            
            time.sleep(0.01)

class TemporalSmoother:
    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.smoothed_emotions = {e: 0.0 for e in RAW_EMOTIONS}
        self.smoothed_emotions["neutral"] = 100.0

    def update(self, raw_emotions):
        for e in RAW_EMOTIONS:
            raw = raw_emotions.get(e, 0.0)
            self.smoothed_emotions[e] = (self.alpha * raw) + ((1 - self.alpha) * self.smoothed_emotions[e])
        return self.smoothed_emotions

def map_student_emotion(raw_emotions):
    """
    Maps raw DeepFace emotions to Student Engagement states.
    """
    # 1. Get top raw emotion
    top_raw = max(raw_emotions, key=raw_emotions.get)
    score = raw_emotions[top_raw]

    # 2. Map to Student State
    if top_raw in ["happy"]:
        return "Happy", score
    elif top_raw in ["neutral"]:
        return "Attentive", score
    elif top_raw in ["sad", "disgust"]:
        return "Bored", score
    elif top_raw in ["fear", "surprise", "angry"]:
        return "Confused", score
    
    return "Attentive", score # Default

def draw_hud(frame, emotions, history_deque, face_detected, face_region, student_state, alert_active):
    h, w, _ = frame.shape
    
    # 1. Overlay Styling
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (320, h), (10, 10, 10), -1) 
    cv2.rectangle(overlay, (0, h-150), (w, h), (10, 10, 10), -1)
    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # 2. Student State Display (The "Brain" Output)
    current_state, confidence = student_state
    state_color = STUDENT_STATES.get(current_state, (255, 255, 255))
    
    cv2.putText(frame, "STUDENT STATE", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f"{current_state.upper()}", (20, 100), cv2.FONT_HERSHEY_DUPLEX, 1.3, state_color, 2)
    cv2.putText(frame, f"Intensity: {confidence:.1f}%", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # 3. Alert Overlay
    if alert_active:
        cv2.rectangle(frame, (w//2 - 250, h//2 - 60), (w//2 + 250, h//2 + 60), (0, 0, 255), -1)
        cv2.putText(frame, "TAKE A BREAK!", (w//2 - 180, h//2 + 10), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3)
        cv2.putText(frame, "Confusion detected > 30s", (w//2 - 140, h//2 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # 4. Detailed Breakdown (Raw Emotions Mapped)
    y_start = 200
    cv2.putText(frame, "RAW METRICS", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    sorted_emos = sorted(RAW_EMOTIONS, key=lambda k: emotions[k], reverse=True)[:5]
    
    for i, emo in enumerate(sorted_emos):
        score = emotions[emo]
        y = y_start + (i * 40)
        
        cv2.putText(frame, f"{emo.capitalize()}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        
        # Bar
        cv2.rectangle(frame, (100, y - 10), (280, y + 5), (50, 50, 50), -1)
        bar_width = int((score / 100) * 180)
        cv2.rectangle(frame, (100, y - 10), (100 + bar_width, y + 5), COLORS.get(emo, (200,200,200)), -1)
        cv2.putText(frame, f"{score:.0f}%", (290, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # 5. Live Graph
    graph_h = 130
    graph_y_base = h - 20
    graph_w = w - 340
    graph_x_start = 330
    
    if len(history_deque) > 1:
        points_map = {emo: [] for emo in RAW_EMOTIONS}
        for idx, hist_emotions in enumerate(history_deque):
            x = graph_x_start + int((idx / GRAPH_HISTORY) * graph_w)
            for emo in RAW_EMOTIONS:
                val = hist_emotions[emo]
                y = graph_y_base - int((val / 100) * graph_h)
                points_map[emo].append((x, y))
        
        # Only draw top 3 emotions to reduce clutter
        top_3 = sorted(RAW_EMOTIONS, key=lambda k: emotions[k], reverse=True)[:3]
        for emo in top_3:
            pts = np.array(points_map[emo], np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], False, COLORS[emo], 2)

    # 6. Session Info
    cv2.putText(frame, "REC", (w-60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.circle(frame, (w-80, 32), 6, (0, 0, 255), -1)

def main():
    print("=== Student Engagement Analytics ===")
    session_type = input("Enter Session Type (e.g., Math, Coding, Reading): ").strip() or "General Study"
    
    print("\nInitializing System...")
    db = EngagementDatabase()
    session_id = db.create_session(session_type)
    print(f"Session '{session_type}' started (ID: {session_id})")

    analyzer = EmotionAnalyzer()
    smoother = TemporalSmoother(alpha=SMOOTHING_ALPHA)
    history = deque(maxlen=GRAPH_HISTORY)
    
    cap = cv2.VideoCapture(0)
    # Fallback to default if these resolutions are not supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Tracking variables
    last_snapshot_time = time.time()
    confusion_start_time = None
    alert_active = False

    print("Running. Press 'Q' to quit and generate report.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            analyzer.update_frame(frame)
            
            # Get data
            raw_emotions, detected, region = analyzer.get_emotions()
            smoothed_emotions = smoother.update(raw_emotions)
            history.append(smoothed_emotions.copy())
            
            # Map to Student State
            student_state, confidence = map_student_emotion(smoothed_emotions)

            # --- Data Mining Logic ---
            now = time.time()
            
            # 1. Snapshot every 2 seconds
            if now - last_snapshot_time >= SNAPSHOT_INTERVAL:
                db.log_snapshot(session_id, student_state, confidence)
                last_snapshot_time = now
            
            # 2. Confusion Alert Pattern
            if student_state == "Confused":
                if confusion_start_time is None:
                    confusion_start_time = now
                elif now - confusion_start_time > CONFUSION_THRESHOLD_SECONDS:
                    alert_active = True
            else:
                confusion_start_time = None
                alert_active = False

            # Draw HUD
            draw_hud(frame, smoothed_emotions, history, detected, region, (student_state, confidence), alert_active)
            
            cv2.imshow("Student Engagement Analytics", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopping Session...")
        analyzer.stop()
        cap.release()
        cv2.destroyAllWindows()
        
        # End Session & Report
        print("Generating Report...")
        db.end_session(session_id)
        report = db.get_report(session_id)
        
        print("\n" + "="*40)
        print("      STUDY SESSION REPORT")
        print("="*40)
        print(f"Topic: {session_type}")
        print(f"Duration: {report['duration']}")
        print("-" * 40)
        print("Engagement Breakdown:")
        for state, pct in report['breakdown'].items():
            print(f"  {state:<15}: {pct:.1f}%")
        print("-" * 40)
        print(f"Peak Boredom Time: {report['peak_boredom']}")
        print("="*40)

if __name__ == "__main__":
    main()
