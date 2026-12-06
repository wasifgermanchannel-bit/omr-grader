"""OMR engine: finds the 80 bubbles (20 questions x A-D), straightens the grid,
measures how dark each bubble is, and decides the answer per question."""
import base64, math
import cv2, numpy as np

W = 1200          # working width in pixels
LET = "ABCD"


def find_bubbles(blur):
    """Return the 80 answer bubbles as (cx, cy, radius), or None."""
    w = blur.shape[1]
    blk = int(w * 0.09) | 1
    for C in (12, 8, 16, 5):
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, blk, C)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cand = []
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            if not (w * 0.012 < bw < w * 0.1) or not 0.75 < bw / bh < 1.33:
                continue
            per = cv2.arcLength(c, True)
            if per == 0 or 4 * math.pi * cv2.contourArea(c) / per ** 2 < 0.7:
                continue
            cand.append((x + bw / 2, y + bh / 2, (bw + bh) / 4))
        if len(cand) < 80:
            continue
        rs = np.array([c[2] for c in cand])
        m = max(rs, key=lambda r: np.sum(np.abs(rs - r) <= r * 0.15))
        keep = [c for c in cand if abs(c[2] - m) <= m * 0.2]
        if len(keep) < 80:
            continue
        keep.sort(key=lambda c: -c[1])      # answer area = lowest circles on the sheet
        return keep[:80]
    return None


def build_grid(pts):
    """Sort 80 bubbles into boxes[question][option]. None if the layout is wrong."""
    p = np.array(pts, np.float32)
    # tilt = median direction between each bubble and its nearest vertical neighbour
    ang = []
    for i in range(80):
        dx, dy = p[:, 0] - p[i, 0], p[:, 1] - p[i, 1]
        ok = (np.abs(dx) < np.abs(dy) * 0.6)
        if ok.any():
            j = np.where(ok)[0][np.argmin(np.hypot(dx[ok], dy[ok]))]
            ang.append(math.atan2(dx[j] * np.sign(dy[j]), abs(dy[j])))
    a = float(np.median(ang)) if ang else 0.0
    ca, sa = math.cos(a), math.sin(a)
    xr = p[:, 0] * ca - p[:, 1] * sa          # de-tilted coordinates
    yr = p[:, 0] * sa + p[:, 1] * ca
    idx = np.argsort(xr)
    boxes, spread = [None] * 20, []
    for ci in range(2):
        grp = idx[ci * 40:(ci + 1) * 40]
        grp = grp[np.argsort(yr[grp])]
        for r in range(10):
            row = grp[r * 4:(r + 1) * 4]
            spread.append(np.ptp(yr[row]) / np.mean(p[row, 2]))
            row = row[np.argsort(xr[row])]
            boxes[ci * 10 + r] = [dict(cx=float(p[i, 0]), cy=float(p[i, 1]), r=float(p[i, 2])) for i in row]
    return boxes if np.mean(spread) < 0.8 else None


def darkness(g, b):
    """0 = as bright as the paper around it, 1 = black. Measured inside the bubble."""
    cx, cy, r = b["cx"], b["cy"], b["r"]
    R = int(r * 2.1)
    x0, y0 = max(0, int(cx) - R), max(0, int(cy) - R)
    crop = g[y0:int(cy) + R + 1, x0:int(cx) + R + 1].astype(np.float32)
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    d = np.sqrt((xx - (cx - x0)) ** 2 + (yy - (cy - y0)) ** 2)
    ring = crop[(d > r * 1.4) & (d < r * 2.0)]
    paper = max(float(np.median(ring)) if ring.size else 200.0, 1.0)
    return max(0.0, 1.0 - float(crop[d <= r * 0.62].mean()) / paper)


def decide(g, boxes):
    ds = [[darkness(g, b) for b in row] for row in boxes]
    flat = (np.clip(np.array(ds).reshape(-1, 1), 0, 1) * 255).astype(np.uint8)
    t, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(t / 255, 0.28, 0.5))
    answers, review = [], []
    for q, d in enumerate(ds):
        order = sorted(range(4), key=lambda i: -d[i])
        top, second = d[order[0]], d[order[1]]
        marked = [i for i in range(4) if d[i] > thr]
        if len(marked) == 1:
            answers.append(LET[marked[0]])
            if top < thr + 0.08:
                review.append(q)
        elif len(marked) > 1:
            if top >= 1.5 * second:          # one clear mark + light smudge
                answers.append(LET[order[0]])
            else:
                answers.append("*")
            review.append(q)
        elif top > 0.22 and top > 1.6 * second:   # faint pencil mark
            answers.append(LET[order[0]])
            review.append(q)
        else:
            answers.append("-")
    return answers, review, ds


def scan_image(img):
    h, w = img.shape[:2]
    img = cv2.resize(img, (W, round(h * W / w)), interpolation=cv2.INTER_AREA)
    for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        im = img if rot is None else cv2.rotate(img, rot)
        g = im[:, :, 2]            # red channel: black and blue ink are dark, red pen marks vanish
        pts = find_bubbles(cv2.GaussianBlur(g, (5, 5), 0))
        boxes = build_grid(pts) if pts else None
        if boxes:
            break
    else:
        raise ValueError("Could not find all 80 bubbles. Retake the photo: whole answer area in frame, "
                         "sheet upright and flat, good light, no shadows.")
    answers, review, ds = decide(cv2.GaussianBlur(g, (3, 3), 0), boxes)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(answers=answers, review=review, boxes=boxes,
                fill=[[round(v, 2) for v in row] for row in ds],
                image="data:image/jpeg;base64," + base64.b64encode(buf).decode())
