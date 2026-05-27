"""
FITNESS BUDDY - Home Workout Coach
Team: Rohan, Arhaan & Dhruv

Requirements:
  pip install mediapipe opencv-python numpy

Also needs pose_landmarker.task in the same folder.
Download it once with:
  curl -L "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" -o pose_landmarker.task

Controls:
  D = next exercise
  A = previous exercise
  R = reset counter
  Q = quit
"""

import os, sys, time, subprocess, platform
os.environ["OMP_NUM_THREADS"] = "1"

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmark

# ── MODEL CHECK ──────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("\n ERROR: Missing model file: pose_landmarker.task")
    print("\nRun this command in your FitnessBuddy folder:")
    print('  curl -L "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" -o pose_landmarker.task')
    print("\nThen run:  python fitness_buddy.py\n")
    sys.exit(1)

# ── VOICE ────────────────────────────────────
class VoiceCoach:
    def __init__(self):
        self._mac  = platform.system() == "Darwin"
        self._last = {}
        self._proc = None

    def speak(self, text, key=None, cooldown=3.0):
        k   = key or text
        now = time.time()
        if now - self._last.get(k, 0) < cooldown:
            return
        self._last[k] = now
        try:
            if self._mac:
                if self._proc and self._proc.poll() is None:
                    self._proc.terminate()
                self._proc = subprocess.Popen(
                    ["say", "-r", "175", text],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

# ── MATH ─────────────────────────────────────
def angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc  = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))

def px(lms, idx, w, h):
    lm = lms[idx]
    return int(lm.x * w), int(lm.y * h)

# ── DRAWING ───────────────────────────────────
G=(0,220,100); R=(50,50,220); Y=(0,210,255); W=(240,240,240); AC=(0,140,255)

def put(f, s, pos, sz=0.65, col=W, th=2):
    cv2.putText(f, s, pos, cv2.FONT_HERSHEY_SIMPLEX, sz, (0,0,0), th+2)
    cv2.putText(f, s, pos, cv2.FONT_HERSHEY_SIMPLEX, sz, col, th)

def panel(f, x, y, w, h, col=(25,25,40), a=0.75):
    ov = f.copy()
    cv2.rectangle(ov,(x,y),(x+w,y+h),col,-1)

    
    cv2.addWeighted(ov,a,f,1-a,0,f)
    cv2.rectangle(f,(x,y),(x+w,y+h),AC,1)

def bar(f, x, y, w, h, pct, col=G):
    cv2.rectangle(f,(x,y),(x+w,y+h),(40,40,60),-1)
    cv2.rectangle(f,(x,y),(x+int(w*pct),y+h),col,-1)
    cv2.rectangle(f,(x,y),(x+w,y+h),W,1)

SKEL = [
    (PoseLandmark.LEFT_SHOULDER, PoseLandmark.RIGHT_SHOULDER),
    (PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_ELBOW),
    (PoseLandmark.LEFT_ELBOW,    PoseLandmark.LEFT_WRIST),
    (PoseLandmark.RIGHT_SHOULDER,PoseLandmark.RIGHT_ELBOW),
    (PoseLandmark.RIGHT_ELBOW,   PoseLandmark.RIGHT_WRIST),
    (PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_HIP),
    (PoseLandmark.RIGHT_SHOULDER,PoseLandmark.RIGHT_HIP),
    (PoseLandmark.LEFT_HIP,      PoseLandmark.RIGHT_HIP),
    (PoseLandmark.LEFT_HIP,      PoseLandmark.LEFT_KNEE),
    (PoseLandmark.LEFT_KNEE,     PoseLandmark.LEFT_ANKLE),
    (PoseLandmark.RIGHT_HIP,     PoseLandmark.RIGHT_KNEE),
    (PoseLandmark.RIGHT_KNEE,    PoseLandmark.RIGHT_ANKLE),
]

def draw_skeleton(f, lms, w, h):
    for ai, bi in SKEL:
        cv2.line(f, px(lms,ai,w,h), px(lms,bi,w,h), W, 2)
    for lm in lms:
        cv2.circle(f,(int(lm.x*w),int(lm.y*h)),4,AC,-1)

# ── ANALYZERS ─────────────────────────────────
class CurlAnalyzer:
    def __init__(self): self.count=0; self.stage="down"; self.issues=[]
    def run(self, lms, w, h, voice):
        sh=px(lms,PoseLandmark.RIGHT_SHOULDER,w,h)
        el=px(lms,PoseLandmark.RIGHT_ELBOW,w,h)
        wr=px(lms,PoseLandmark.RIGHT_WRIST,w,h)
        a=angle(sh,el,wr); self.issues=[]
        if a>155: self.stage="down"
        if a<45 and self.stage=="down":
            self.stage="up"; self.count+=1
            voice.speak(str(self.count),key=f"c{self.count}",cooldown=0)
        if self.stage=="down" and a<140:
            self.issues.append("Fully extend arm!")
            voice.speak("Extend your arm",key="ce",cooldown=4)
        if abs(el[0]-sh[0])>w*0.12:
            self.issues.append("Keep elbow tucked!")
            voice.speak("Elbow tucked in",key="ct",cooldown=4)
        return a, el, max(0,min(1,(160-a)/120))

class SquatAnalyzer:
    def __init__(self): self.count=0; self.stage="up"; self.issues=[]
    def run(self, lms, w, h, voice):
        hi=px(lms,PoseLandmark.RIGHT_HIP,w,h)
        kn=px(lms,PoseLandmark.RIGHT_KNEE,w,h)
        an=px(lms,PoseLandmark.RIGHT_ANKLE,w,h)
        sh=px(lms,PoseLandmark.RIGHT_SHOULDER,w,h)
        a=angle(hi,kn,an); ba=angle(hi,sh,(sh[0],sh[1]-100)); self.issues=[]
        if a>160: self.stage="up"
        if a<90 and self.stage=="up":
            self.stage="down"; self.count+=1
            voice.speak(str(self.count),key=f"s{self.count}",cooldown=0)
        if (kn[0]-an[0])>w*0.07:
            self.issues.append("Knee past toes!")
            voice.speak("Push hips back",key="sk",cooldown=4)
        if ba<55:
            self.issues.append("Chest up!")
            voice.speak("Chest up",key="sb",cooldown=4)
        if self.stage=="up" and 90<a<130:
            self.issues.append("Go deeper!")
            voice.speak("Go lower",key="sd",cooldown=5)
        return a, kn, max(0,min(1,(160-a)/80))

class PushupAnalyzer:
    def __init__(self): self.count=0; self.stage="up"; self.issues=[]
    def run(self, lms, w, h, voice):
        sh=px(lms,PoseLandmark.RIGHT_SHOULDER,w,h)
        el=px(lms,PoseLandmark.RIGHT_ELBOW,w,h)
        wr=px(lms,PoseLandmark.RIGHT_WRIST,w,h)
        hi=px(lms,PoseLandmark.RIGHT_HIP,w,h)
        ak=px(lms,PoseLandmark.RIGHT_ANKLE,w,h)
        a=angle(sh,el,wr); ba=angle(sh,hi,ak); self.issues=[]
        if a>155: self.stage="up"
        if a<90 and self.stage=="up":
            self.stage="down"; self.count+=1
            voice.speak(str(self.count),key=f"p{self.count}",cooldown=0)
        if ba<155:
            self.issues.append("Don't sag hips!")
            voice.speak("Straight body",key="pb",cooldown=4)
        if self.stage=="up" and a<145:
            self.issues.append("Fully extend arms!")
            voice.speak("Lock arms",key="pe",cooldown=4)
        return a, el, max(0,min(1,(160-a)/80))

# ── MAIN ──────────────────────────────────────
class FitnessBuddy:
    EX=["curl","squat","pushup"]; NAMES=["BICEP CURL","SQUAT","PUSH-UP"]
    TIPS={
        "curl":  ["Stand straight","Curl to chin level","Slow on way down","Keep elbow still"],
        "squat": ["Feet shoulder width","Toes slightly out","Look forward","Weight on heels"],
        "pushup":["Hands shoulder wide","Body like a plank","Lower chest to ground","Elbows 45 deg"],
    }

    def __init__(self):
        self.voice=VoiceCoach(); self.ei=0
        self.az={"curl":CurlAnalyzer(),"squat":SquatAnalyzer(),"pushup":PushupAnalyzer()}
        self.tip_t=time.time(); self.tip_i=0; self.t0=time.time()
        self._result=None
        opts=PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.LIVE_STREAM,
            result_callback=lambda r,i,t: setattr(self,'_result',r),
            min_pose_detection_confidence=0.6,
            min_pose_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.lmk=PoseLandmarker.create_from_options(opts)

    def run(self):
        cap=cv2.VideoCapture(0)
        if not cap.isOpened(): print("Cannot open camera"); sys.exit(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,540)
        self.voice.speak("Welcome to Fitness Buddy!",cooldown=0)
        print("Controls: A/D = switch  R = reset  Q = quit\n")

        ts=0
        while True:
            ret,frame=cap.read()
            if not ret: break
            frame=cv2.flip(frame,1)
            fh,fw=frame.shape[:2]

            mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            ts+=33
            self.lmk.detect_async(mp_img,ts)

            ex=self.EX[self.ei]; name=self.NAMES[self.ei]; az=self.az[ex]
            lms=None; ang=0; pct=0.0

            if self._result and self._result.pose_landmarks:
                lms=self._result.pose_landmarks[0]
                draw_skeleton(frame,lms,fw,fh)
                ang,joint,pct=az.run(lms,fw,fh,self.voice)
                cv2.circle(frame,joint,18,G if not az.issues else R,-1)
                put(frame,str(int(ang)),(joint[0]-14,joint[1]+6),0.45,(0,0,0),1)
            else:
                panel(frame,fw//2-180,fh//2-28,360,52,(40,0,0),0.85)
                put(frame,"Stand in front of camera",(fw//2-170,fh//2+8),0.65,R)

            # HUD
            panel(frame,10,10,220,125)
            put(frame,name,(20,38),0.6,AC,2)
            put(frame,str(az.count),(20,108),3.0,G if not(lms and az.issues) else R,4)

            panel(frame,fw-175,10,165,80)
            put(frame,f"ANGLE: {int(ang)}",(fw-168,38),0.55,Y)
            put(frame,f"STAGE: {az.stage.upper()}",(fw-168,72),0.55,W)

            if lms:
                if az.issues:
                    panel(frame,10,145,340,30+28*len(az.issues[:3]),(30,0,30),0.85)
                    put(frame,"FORM ALERT",(20,167),0.55,R,2)
                    for i,iss in enumerate(az.issues[:3]):
                        put(frame,f"  {iss}",(20,195+i*28),0.5,Y)
                else:
                    panel(frame,10,145,200,34,(0,30,0),0.85)
                    put(frame,"GREAT FORM!",(20,170),0.55,G,2)

            tips=self.TIPS[ex]
            if time.time()-self.tip_t>5:
                self.tip_i=(self.tip_i+1)%len(tips); self.tip_t=time.time()
            panel(frame,10,fh-95,430,32,(25,25,40),0.7)
            put(frame,f"TIP: {tips[self.tip_i]}",(18,fh-72),0.5,W)

            bar(frame,10,fh-55,fw-20,18,pct,G)

            mm,ss=divmod(int(time.time()-self.t0),60)
            panel(frame,fw-145,fh-48,138,36,(25,25,40),0.7)
            put(frame,f"{mm:02d}:{ss:02d}",(fw-130,fh-22),0.65,AC)

            put(frame,"A/D:switch  R:reset  Q:quit",(fw//2-145,fh-12),0.42,(150,150,150),1)

            cv2.imshow("FITNESS BUDDY",frame)
            key=cv2.waitKey(1)&0xFF
            if key in(ord('q'),27): break
            elif key==ord('d'): self.ei=(self.ei+1)%3; self.voice.speak(self.NAMES[self.ei],cooldown=0)
            elif key==ord('a'): self.ei=(self.ei-1)%3; self.voice.speak(self.NAMES[self.ei],cooldown=0)
            elif key==ord('r'):
                self.az[ex]=CurlAnalyzer() if ex=="curl" else SquatAnalyzer() if ex=="squat" else PushupAnalyzer()
                self.voice.speak("Reset",cooldown=0)

        bc=self.az["curl"].count; sq=self.az["squat"].count; pu=self.az["pushup"].count
        mm,ss=divmod(int(time.time()-self.t0),60)
        print(f"\n{'='*40}\n  Time: {mm:02d}:{ss:02d}\n  Curls: {bc}  Squats: {sq}  Pushups: {pu}\n{'='*40}\n")
        self.voice.speak(f"Great session! {bc} curls, {sq} squats, {pu} pushups!",cooldown=0)
        time.sleep(2); cap.release(); cv2.destroyAllWindows(); self.lmk.close()

if __name__=="__main__":
    FitnessBuddy().run()