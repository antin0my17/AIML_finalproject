"""Pilot: run MediaPipe Pose on every frame, keep world + image landmarks."""
import sys, cv2, numpy as np, mediapipe as mp
video, out = sys.argv[1], sys.argv[2]
pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                              smooth_landmarks=True, min_detection_confidence=0.5,
                              min_tracking_confidence=0.5)
cap = cv2.VideoCapture(video); fps = cap.get(5)
world, img, vis, det = [], [], [], []
while True:
    ok, f = cap.read()
    if not ok: break
    r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    if r.pose_world_landmarks:
        world.append([[l.x, -l.y, l.z] for l in r.pose_world_landmarks.landmark])
        img.append([[l.x, l.y] for l in r.pose_landmarks.landmark])
        vis.append([l.visibility for l in r.pose_landmarks.landmark]); det.append(True)
    else:
        world.append(np.full((33,3), np.nan)); img.append(np.full((33,2), np.nan))
        vis.append(np.zeros(33)); det.append(False)
np.savez(out, world=np.array(world), img=np.array(img), vis=np.array(vis), det=np.array(det), fps=fps)
d = np.array(det); print(f"frames={len(d)} detected={d.sum()} ({d.mean():.0%}) fps={fps:.2f}")
