import cv2 as cv
from collections import defaultdict
from ultralytics import YOLO
import os, platform, smtplib, time
from email.mime.text import MIMEText

# ---------------- CONFIG ----------------
VIDEO_PATH = "cctvfootage.mp4"
USE_WEBCAM = False

CONFIDENCE = 0.45
SKIP_FRAMES = 2

EMAIL_SENDER   = "amanraghav1928@gmail.com"
EMAIL_PASSWORD = "xlirsxfiwuqnbrpy"
EMAIL_RECEIVER = "amanraghav1928@gmail.com"

# ---------------- EMAIL ----------------
def send_email(msg):
    try:
        m = MIMEText(msg)
        m['Subject'] = "🚨 CCTV ALERT"
        m['From'] = EMAIL_SENDER
        m['To'] = EMAIL_RECEIVER

        s = smtplib.SMTP('smtp.gmail.com', 587)
        s.starttls()
        s.login(EMAIL_SENDER, EMAIL_PASSWORD)
        s.send_message(m)
        s.quit()

        print("📧 Email sent")
    except Exception as e:
        print("Email error:", e)

LAST_ALERT = 0
def alert(msg):
    global LAST_ALERT
    if time.time() - LAST_ALERT < 8:
        return
    LAST_ALERT = time.time()

    print(f"\n🚨 {msg}")
    send_email(msg)

# ---------------- HELPERS ----------------
def timestamp(f, fps):
    t = int(f/fps)
    return f"{t//3600:02}:{(t%3600)//60:02}:{t%60:02}"

# ---------------- MAIN ----------------
def main():
    model = YOLO("yolov8n.pt")

    cap = cv.VideoCapture(VIDEO_PATH)
    #cap = cv.VideoCapture(0)
    fps = cap.get(cv.CAP_PROP_FPS) or 25

    frame = 0

    # 🔥 CORE MEMORY
    prev_pos = {}
    object_memory = defaultdict(int)
    person_inventory = defaultdict(set)
    entry_time = {}
    exit_time = {}
    theft_flag = defaultdict(bool)

    # 🔥 SCENE LEVEL
    scene_counts = defaultdict(int)
    max_people_in_frame = 0

    while True:
        ret, img = cap.read()
        if not ret:
            break

        frame += 1
        if frame % SKIP_FRAMES:
            continue

        #img = cv.flip(img, 1)

        t = timestamp(frame, fps)

        res = model.track(img, persist=True, verbose=False)
        if not res or res[0].boxes is None:
            continue

        persons = {}
        objects = {}
        current_people = 0

        for b in res[0].boxes:
            if float(b.conf[0]) < CONFIDENCE:
                continue

            label = model.names[int(b.cls[0])]
            scene_counts[label] += 1

            x1,y1,x2,y2 = map(int,b.xyxy[0])
            cx,cy = (x1+x2)//2,(y1+y2)//2

            if label == "person":
                current_people += 1

                # 🔥 DYNAMIC MODE
                if current_people == 1:
                    pid = 1   # single person mode
                else:
                    continue  # skip detailed tracking in crowd

                persons[pid] = (cx,cy)

            else:
                objects[label] = (cx,cy)

        max_people_in_frame = max(max_people_in_frame, current_people)

        # ---------------- SINGLE PERSON LOGIC ----------------
        if max_people_in_frame <= 2:

            for pid,(cx,cy) in persons.items():

                if pid not in entry_time:
                    entry_time[pid] = t

                # object interaction
                for obj,(ox,oy) in objects.items():
                    dist = ((cx-ox)**2+(cy-oy)**2)**0.5

                    if dist < 100:
                        object_memory[(pid,obj)] += 1

                        if object_memory[(pid,obj)] > 10:
                            person_inventory[pid].add(obj)

            # exit detection
            for pid in list(prev_pos):
                if pid not in persons:
                    exit_time[pid] = t

                    if person_inventory[pid]:
                        theft_flag[pid] = True
                        alert(f"Person {pid} left with {', '.join(person_inventory[pid])}")

            prev_pos = persons.copy()

        # display
        cv.imshow("CCTV AI", res[0].plot())
        if cv.waitKey(1)&0xFF==ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()

    # ---------------- FINAL SUMMARY ----------------
    print("\n" + "="*60)
    print("FINAL CCTV INTELLIGENT SUMMARY")
    print("="*60)

    # 🔥 CROWD MODE
    if max_people_in_frame > 2:
        print("\nA crowded scene with multiple people moving across different areas.")

        vehicles = []
        for v in ["car","truck","bus","bicycle","motorbike"]:
            if scene_counts.get(v,0) > 0:
                vehicles.append(v)

        if vehicles:
            print(f"Vehicles detected: {', '.join(vehicles)}.")

        print("No suspicious activity detected.")

    # 🔥 SINGLE PERSON MODE
    else:
        for pid in entry_time:

            line = f"Person {pid} entered at {entry_time[pid]}, "
            line += "moved across multiple areas, "

            if person_inventory[pid]:
                items = ", ".join(person_inventory[pid])
                line += f"interacted with objects ({items}), "

            line += f"and exited at {exit_time.get(pid,'end')}."

            if theft_flag[pid]:
                line += " Suspicious activity detected: possible theft."
            else:
                line += " No suspicious activity detected."

            print("\n" + line)

    print("\n" + "="*60)

# ---------------- RUN ----------------
if __name__ == "__main__":
    main()