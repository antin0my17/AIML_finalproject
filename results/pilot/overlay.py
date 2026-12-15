import sys, cv2, numpy as np
video, npz, out = sys.argv[1], sys.argv[2], sys.argv[3]; frames = [int(x) for x in sys.argv[4].split(",")]
d = np.load(npz); I = d["img"]
C = [(11,12),(12,14),(14,16),(11,13),(13,15),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28)]
cap = cv2.VideoCapture(video); tiles = []
for k in frames:
    cap.set(1, k); ok, f = cap.read(); h, w = f.shape[:2]; p = I[k]
    if np.isfinite(p).all():
        P = (p * [w, h]).astype(int)
        for a, b in C: cv2.line(f, tuple(P[a]), tuple(P[b]), (0,255,255), 4)
        for j, col in [(12,(0,0,255)),(14,(0,0,255)),(16,(0,0,255))]: cv2.circle(f, tuple(P[j]), 9, col, -1)
        cx, cy = P[[11,12,23,24]].mean(0).astype(int)
    else: cx, cy = w//2, h//2
    x0, y0 = np.clip(cx-400, 0, w-800), np.clip(cy-450, 0, h-900)
    t = cv2.resize(f[y0:y0+900, x0:x0+800], (267, 300)); cv2.putText(t, str(k), (5,25), 0, .8, (0,255,0), 2); tiles.append(t)
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i+6]) for i in range(0, len(tiles), 6)]))
