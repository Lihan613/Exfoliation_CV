import pygame
import os
import json
import math
import numpy as np
import time
from datetime import datetime, timezone

VIRTUAL_WIDTH = 1920
VIRTUAL_HEIGHT = 1080

# How far inside the object to place the pickup dot (in millimeters)
INSET_MM = {
    "Bare Silicon Chip": 5.0,        # small number = closer to edge
    "Raw Crystal Carrier": 20.0,     # big number = deeper toward center
    "Exfoliated Silicon Chip": 0.5,
}

# ======== CONTINUOUS "BEFORE→AFTER" TRACKER (NO RADIUS) ========
EXFOLIATION_INTERVAL_SEC = 60.0   # <-- change this for time between snapshots
SIZE_TOL = 0.25                   # <-- area tolerance (±25%) for class+size matching

os.makedirs("movement_records", exist_ok=True)

def load_state():
    path = "movement_state.json"
    if os.path.exists(path):
        try:
            return json.load(open(path, "r"))
        except Exception:
            pass
    return {"next_chip_id": 1, "next_carrier_id": 1}

def save_state(st):
    json.dump(st, open("movement_state.json", "w"), indent=2)

STATE = load_state()
cycle_start_ts = time.time()
before_snapshot = None  # list of detections at start of cycle

def det_area_mm(w_mm, h_mm):
    return max(0.0, float(w_mm)) * max(0.0, float(h_mm))

def snapshot_from_dets(dets):
    """
    dets items must be dicts with:
      class, center_x_mm, center_y_mm, width_mm, height_mm, angle_deg, ts
    """
    out = []
    for d in dets:
        area = det_area_mm(d["width_mm"], d["height_mm"])
        out.append({
            "class": d["class"],
            "center_x_mm": d["center_x_mm"],
            "center_y_mm": d["center_y_mm"],
            "width_mm": d["width_mm"],
            "height_mm": d["height_mm"],
            "area_mm2": area,
            "angle_deg": d["angle_deg"],
            "ts": d["ts"],
        })
    return out

def match_snapshots(before, after):
    """
    Size+class matching with a crossing gate:
    - CHIP: BEFORE must be Bare *on the left* (center_x_mm < 0)
            AFTER must be Exfoliated *on the right* (center_x_mm > 0)
            and area within SIZE_TOL.
    - CARRIER: Raw Crystal Carrier BEFORE -> Raw Crystal Carrier AFTER by closest area.
    Greedy one-to-one; AFTER items are used at most once.
    """
    used_after = set()
    matches = []

    def best_after_idx(b, candidate_indices):
        b_area = b["area_mm2"] or 1e-6
        best = None
        best_diff = None
        for j in candidate_indices:
            if j in used_after:
                continue
            a = after[j]
            a_area = a["area_mm2"] or 1e-6
            rel_diff = abs(a_area - b_area) / b_area
            if rel_diff <= SIZE_TOL:
                if best is None or rel_diff < best_diff:
                    best = j
                    best_diff = rel_diff
        return best

    after_idx = list(range(len(after)))

    for i, b in enumerate(before):
        if b["class"] == "Bare Silicon Chip":
            # Gate: must cross the half (x: left -> right) and class-change to Exfoliated
            if b["center_x_mm"] >= 0:
                continue
            cand = [j for j in after_idx
                    if after[j]["class"] == "Exfoliated Silicon Chip"
                    and after[j]["center_x_mm"] > 0]
            j = best_after_idx(b, cand)

        elif b["class"] == "Raw Crystal Carrier":
            cand = [j for j in after_idx if after[j]["class"] == "Raw Crystal Carrier"]
            j = best_after_idx(b, cand)

        else:
            j = None

        if j is not None:
            used_after.add(j)
            matches.append((i, j))

    return matches


def append_history(record):
    with open("movement_history.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")

def write_permanent_file(kind, idx, record):
    # kind: "chip" or "carrier"; idx: integer id
    path = f"movement_records/{kind}_{idx}.json"
    json.dump(record, open(path, "w"), indent=2)

# --------------------------------------

# CALIBRATION (LEFT HALF)
H = np.array([
    [0.3584906,    0.00314465,  -342.880503],
    [0.0,         -0.3584906,    328.377358],
    [0.0,          0.0,            1.0]
])
# CALIBRATION (RIGHT HALF)
H_right = np.array([
    [0.367901779,  -0.001588596,  -355.870660],
    [0.000021395,  -0.359439869,   332.684766],
    [0.000010698,   0.000000047,     1.0]
])

UPDATE_INTERVAL_SECONDS = 10

def utc_now(): return datetime.now(timezone.utc).isoformat()

def pixel_to_adjusted_mm_dual(u, v, screen_w, screen_h):
    u_orig = u * VIRTUAL_WIDTH / screen_w
    v_orig = v * VIRTUAL_HEIGHT / screen_h
    H_use = H if u_orig < VIRTUAL_WIDTH / 2 else H_right
    denom = H_use[2, 0] * u_orig + H_use[2, 1] * v_orig + H_use[2, 2]
    X_mm = (H_use[0, 0] * u_orig + H_use[0, 1] * v_orig + H_use[0, 2]) / denom
    Y_mm = (H_use[1, 0] * u_orig + H_use[1, 1] * v_orig + H_use[1, 2]) / denom
    return X_mm, Y_mm

def px_to_mm(u_px, v_px):
    H_use = H if u_px < VIRTUAL_WIDTH / 2 else H_right
    denom = H_use[2,0]*u_px + H_use[2,1]*v_px + H_use[2,2]
    X_mm = (H_use[0,0]*u_px + H_use[0,1]*v_px + H_use[0,2]) / denom
    Y_mm = (H_use[1,0]*u_px + H_use[1,1]*v_px + H_use[1,2]) / denom
    return X_mm, Y_mm

def polygon_mm_metrics(px_pts_4x2):
    mm_pts = [px_to_mm(float(x), float(y)) for (x, y) in px_pts_4x2]
    def dist_mm(a, b): return math.hypot(a[0]-b[0], a[1]-b[1])
    w1 = dist_mm(mm_pts[0], mm_pts[1]); w2 = dist_mm(mm_pts[2], mm_pts[3])
    h1 = dist_mm(mm_pts[1], mm_pts[2]); h2 = dist_mm(mm_pts[3], mm_pts[0])
    return mm_pts, 0.5*(w1+w2), 0.5*(h1+h2)

# ---------- Geometry helpers ----------
def segment_midpoint(a, b): return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
def segment_length(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])

def polygon_centroid(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return (sum(xs)/len(xs), sum(ys)/len(ys))

def inset_midpoint_on_side_mm(a, b, poly_pts, inset_mm=1.0):
    """Move the side midpoint inward by inset_mm (mm) along inward normal; converts mm->px using local edge scale."""
    mx, my = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
    ex, ey = b[0] - a[0], b[1] - a[1]
    nx, ny = -ey, ex
    L = math.hypot(nx, ny) or 1.0
    nx /= L; ny /= L
    cx, cy = polygon_centroid(poly_pts)
    if (nx * (cx - mx) + ny * (cy - my)) < 0.0:
        nx, ny = -nx, -ny
    edge_len_px = math.hypot(ex, ey)
    a_mm = px_to_mm(a[0], a[1]); b_mm = px_to_mm(b[0], b[1])
    edge_len_mm = math.hypot(a_mm[0]-b_mm[0], a_mm[1]-b_mm[1]) or 1e-6
    inset_px = (inset_mm * edge_len_px) / edge_len_mm
    return (mx + nx * inset_px, my + ny * inset_px)

def point_on_segment(p, a, b, eps=1.0):
    return point_to_segment_dist(p, a, b) <= eps

def point_to_segment_dist(p, a, b):
    px, py = p; ax, ay = a; bx, by = b
    vx, vy = bx - ax, by - ay; wx, wy = px - ax, py - ay
    vv = vx*vx + vy*vy
    if vv == 0.0: return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx*vx + wy*vy) / vv))
    projx, projy = ax + t*vx, ay + t*vy
    return math.hypot(px - projx, py - projy)

def poly_edges(poly): return [(poly[i], poly[(i+1) % len(poly)]) for i in range(len(poly))]

def point_in_polygon(pt, polygon, include_boundary=True):
    x, y = pt; inside = False; n = len(polygon)
    if include_boundary:
        for i in range(n):
            a = polygon[i]; b = polygon[(i + 1) % n]
            if point_on_segment(pt, a, b, eps=1.0): return True
    for i in range(n):
        x0, y0 = polygon[i]; x1, y1 = polygon[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xin = (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0
            if x < xin: inside = not inside
    return inside

def segments_intersect(a, b, c, d, eps=1e-9):
    def cross(u, v): return u[0]*v[1] - u[1]*v[0]
    def sub(p, q): return (p[0]-q[0], p[1]-q[1])
    r = sub(b, a); s = sub(d, c); rxs = cross(r, s); q_p = sub(c, a)
    if abs(rxs) < eps:
        if abs(cross(q_p, r)) >= eps: return False
        return True
    t = cross(q_p, s) / rxs; u = cross(q_p, r) / rxs
    return 0.0 - eps <= t <= 1.0 + eps and 0.0 - eps <= u <= 1.0 + eps

def segment_to_segment_dist(a, b, c, d):
    if segments_intersect(a, b, c, d): return 0.0
    return min(
        point_to_segment_dist(a, c, d),
        point_to_segment_dist(b, c, d),
        point_to_segment_dist(c, a, b),
        point_to_segment_dist(d, a, b),
    )

# NEW: overlap helper (used for carriers)
def side_overlap_or_distance(side, reference_polys_px, clearance_px=4.0):
    a, b = side
    mid = segment_midpoint(a, b)
    min_dist = float("inf")
    for ref in reference_polys_px:
        if point_in_polygon(mid, ref, include_boundary=True):
            return True, 0.0
        for e in poly_edges(ref):
            d = segment_to_segment_dist(a, b, e[0], e[1])
            if d <= clearance_px:
                return True, 0.0
            if d < min_dist:
                min_dist = d
    if min_dist == float("inf"): min_dist = 1e9
    return False, min_dist
# -----------------------------------------------

class VirtualScreen:
    def __init__(self, width, height):
        self.width = width; self.height = height
        self.surface = pygame.Surface((width, height))
        self.scaled_surface = None
    def update_display(self, screen):
        screen_width, screen_height = screen.get_size()
        scale = min(screen_width / self.width, screen_height / self.height)
        new_w, new_h = int(self.width * scale), int(self.height * scale)
        if self.scaled_surface is None or new_w != self.scaled_surface.get_width():
            self.scaled_surface = pygame.Surface((new_w, new_h))
        pygame.transform.scale(self.surface, (new_w, new_h), self.scaled_surface)
        offset_x = (screen_width - new_w) // 2; offset_y = (screen_height - new_h) // 2
        screen.fill((0,0,0)); screen.blit(self.scaled_surface, (offset_x, offset_y))
        return offset_x, offset_y, scale

def load_image(name):
    try: return pygame.image.load(os.path.join("assets", name)).convert_alpha()
    except:
        surf = pygame.Surface((VIRTUAL_WIDTH, VIRTUAL_HEIGHT)); surf.fill((240,240,240)); return surf

pygame.init()
physical_screen = pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
pygame.display.set_caption("AI Exfoliation Simulator")
font = pygame.font.SysFont(None, 22)

virtual_screen = VirtualScreen(VIRTUAL_WIDTH, VIRTUAL_HEIGHT)
background_img = load_image("background.png"); virtual_screen.surface.blit(background_img, (0, 0))

clock = pygame.time.Clock(); running = True; last_save_time = time.time()
display_classes = {
    "Bare Silicon Chip": (128, 0, 128),
    "Exfoliated Silicon Chip": (0, 128, 128),
    "Raw Crystal Carrier": (255, 0, 0),
    "reference_side": (0, 0, 255),
}

def draw_filled_polygon(surface, color, pts_px):
    fill = pygame.Surface((VIRTUAL_WIDTH, VIRTUAL_HEIGHT), pygame.SRCALPHA)
    pygame.draw.polygon(fill, (*color, 70), pts_px); surface.blit(fill, (0, 0))
    pygame.draw.polygon(surface, color, pts_px, width=2)

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT: running = False
        elif event.type == pygame.VIDEORESIZE:
            physical_screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)

    offset_x, offset_y, scale = virtual_screen.update_display(physical_screen)
    virtual_screen.surface.blit(background_img, (0, 0))

    # unified list: both bare chip & carrier pickups go here
    pickup_events = []
    reference_polys_px = []
    frame_detections = []  # <-- for BEFORE/AFTER tracker

    try:
        with open("yolo_positions.json", "r") as f: raw_data = json.load(f)

        # collect reference polygons
        for obj in raw_data:
            if obj.get("class") != "reference_side": continue
            if "xyxyxyxy" in obj and len(obj["xyxyxyxy"]) == 8:
                pts = np.array(obj["xyxyxyxy"], dtype=float).reshape(4, 2)
                reference_polys_px.append(pts.tolist())

        # main loop
        for obj in raw_data:
            label = obj["class"]
            if label not in display_classes: continue
            x, y = float(obj["x"]), float(obj["y"])
            angle_deg = float(obj.get("angle_deg", 0))
            color = display_classes[label]

            # polygon (from xyxyxyxy) or oriented-rect fallback
            if "xyxyxyxy" in obj and len(obj["xyxyxyxy"]) == 8:
                pts_px = np.array(obj["xyxyxyxy"], dtype=float).reshape(4, 2)
            else:
                w = float(obj.get("w", 0)); h = float(obj.get("h", 0))
                theta = math.radians(-angle_deg)
                half_w, half_h = 0.5 * w, 0.5 * h
                rect = np.array([[-half_w, -half_h],
                                 [ half_w, -half_h],
                                 [ half_w,  half_h],
                                 [-half_w,  half_h]], dtype=float)
                R = np.array([[ math.cos(theta), -math.sin(theta)],
                              [ math.sin(theta),  math.cos(theta)]], dtype=float)
                pts_px = (rect @ R.T) + np.array([x, y])

            draw_filled_polygon(virtual_screen.surface, color, pts_px.astype(int).tolist())
            _, width_mm, height_mm = polygon_mm_metrics(pts_px)
            X_mm, Y_mm = px_to_mm(x, y)

            # -------- Bare Silicon Chip pickup: TOPMOST short side preference --------
            if label == "Bare Silicon Chip":
                # sides = [(pts_px[i], pts_px[(i+1)%4]) for i in range(4)]
                # lens  = [segment_length(a,b) for (a,b) in sides]
                # SHORT_THRESH = 60  # px

                # def side_mid_y(s):
                #     m = segment_midpoint(s[0], s[1]); return m[1]

                # short_sides = [s for s,l in zip(sides,lens) if l < SHORT_THRESH]
                # if short_sides:
                #     chosen = min(short_sides, key=side_mid_y)
                # else:
                #     chosen = min(sides, key=side_mid_y)

                # pickup_mid = inset_midpoint_on_side_mm(
                #     chosen[0], chosen[1], pts_px.tolist(),
                #     inset_mm=INSET_MM.get("Bare Silicon Chip", 1.0)
                # )
                # pygame.draw.circle(virtual_screen.surface, (255,255,0),
                #                    (int(pickup_mid[0]), int(pickup_mid[1])), 6)

                #pmx, pmy = px_to_mm(pickup_mid[0], pickup_mid[1])
                den = np.linalg.norm([X_mm, Y_mm]) * np.linalg.norm([10, 257]) + 1e-9
                cosv = np.dot([X_mm, Y_mm], [10, 257]) / den
                cosv = max(-1.0, min(1.0, cosv))
                angle_theta = np.degrees(np.arccos(cosv))
                angle_phi = angle_deg
                d = 10
                action = 'UP' if angle_phi < angle_theta else 'DOWN'
                rotate_angle = 90 + angle_phi - angle_theta if action == 'UP' else -(90 - (angle_phi - angle_theta))
                if action == 'UP': # if angle_phi > 0 and action == 'UP': 
                    pmx = X_mm - d*math.sin(math.radians(angle_phi))
                    pmy = Y_mm + d*math.cos(math.radians(angle_phi))
                elif action == 'DOWN': # elif angle_phi > 0 and action == 'DOWN':
                    pmx = X_mm + d*math.sin(math.radians(angle_phi))
                    pmy = Y_mm - d*math.cos(math.radians(angle_phi))
                pickup_events.append({
                    "class": "bare_silicon_chip",
                    "ts": utc_now(),
                    "center_x_mm": X_mm, "center_y_mm": Y_mm,
                    "width_mm": width_mm, "height_mm": height_mm,
                    "pickup_x_mm": pmx, "pickup_y_mm": pmy,
                    "angle_deg": angle_deg,
                    "rotate_angle": rotate_angle
                })
            # -------------------------------------------------------------------------

            # Carrier pickup (prefer overlapping short side; inset in mm)
            if label == "Raw Crystal Carrier":
                # sides = [(pts_px[i], pts_px[(i+1)%4]) for i in range(4)]
                # lens  = [segment_length(a,b) for (a,b) in sides]
                # idx_sorted = sorted(range(4), key=lambda i: lens[i])
                # s1, s2 = sides[idx_sorted[0]], sides[idx_sorted[1]]

                # o1, d1 = side_overlap_or_distance(s1, reference_polys_px, clearance_px=4.0)
                # o2, d2 = side_overlap_or_distance(s2, reference_polys_px, clearance_px=4.0)

                # if o1 and not o2:
                #     chosen = s1
                # elif o2 and not o1:
                #     chosen = s2
                # elif o1 and o2:
                #     def right_score(s): return max(s[0][0], s[1][0])
                #     chosen = s1 if right_score(s1) >= right_score(s2) else s2
                # else:
                #     chosen = s1 if d1 <= d2 else s2

                # if chosen:
                #     chosen_mid = inset_midpoint_on_side_mm(
                #         chosen[0], chosen[1], pts_px.tolist(),
                #         inset_mm=INSET_MM.get("Raw Crystal Carrier", 1.0)
                #     )
                #     pygame.draw.circle(virtual_screen.surface, (255,255,0),
                #                        (int(chosen_mid[0]), int(chosen_mid[1])), 6)
                angle_theta = np.degrees(np.arctan2(-X_mm, Y_mm))
                angle_phi = angle_deg
                d = 20.0
                rotate_angle = (angle_phi - angle_theta) if angle_phi > 0 else (180 + angle_phi - angle_theta)
                if angle_phi >= 0:
                    cmx = X_mm + d*math.sin(math.radians(angle_phi))
                    cmy = Y_mm - d*math.cos(math.radians(angle_phi))
                elif angle_phi < 0:
                    cmx = X_mm - d*math.sin(math.radians(angle_phi))
                    cmy = Y_mm + d*math.cos(math.radians(angle_phi))
                pickup_events.append({
                    "class": "raw_crystal_carrier",
                    "ts": utc_now(),
                    "center_x_mm": X_mm, "center_y_mm": Y_mm,
                    "width_mm": width_mm, "height_mm": height_mm,
                    "pickup_x_mm": cmx, "pickup_y_mm": cmy,
                    "angle_deg": angle_deg,
                    "rotate_angle": rotate_angle
                    })

            # Minimal label
            text = font.render(f"{label} ({X_mm:.1f}mm,{Y_mm:.1f}mm,{angle_deg:.1f}°)", True, (0, 0, 0))
            virtual_screen.surface.blit(text, (int(x) + 30, int(y) - 25))

            # ---- Add to tracker snapshot for this frame ----
            frame_detections.append({
                "class": label,
                "ts": utc_now(),
                "center_x_mm": X_mm, "center_y_mm": Y_mm,
                "width_mm": width_mm, "height_mm": height_mm,
                "angle_deg": angle_deg
            })

    except Exception as e:
        print("Error:", e)

    # single save target: new_chip.json (both classes)
    if time.time() - last_save_time > UPDATE_INTERVAL_SECONDS and pickup_events:
        try:
            with open("new_chip.json", "w") as out_f:
                json.dump(pickup_events, out_f, indent=2)
            print(f"[Saved] {len(pickup_events)} pickup events -> new_chip.json")
        except Exception as e:
            print("Error saving JSON:", e)
        last_save_time = time.time()

    # ---- CONTINUOUS BEFORE→AFTER cycle manager (no radius) ----
    now_t = time.time()

    # Initialize the very first BEFORE snapshot
    if before_snapshot is None and frame_detections:
        before_snapshot = snapshot_from_dets(frame_detections)
        cycle_start_ts = now_t

    # When interval elapses, treat current frame as AFTER, match, log, then roll
    if before_snapshot is not None and (now_t - cycle_start_ts) >= EXFOLIATION_INTERVAL_SEC:
        after_snapshot = snapshot_from_dets(frame_detections)

        # Match by size+class only
        matches = match_snapshots(before_snapshot, after_snapshot)

        # Write logs & permanent files
        for (i, j) in matches:
            b = before_snapshot[i]
            a = after_snapshot[j]

            if b["class"] == "Bare Silicon Chip":
                chip_id = STATE["next_chip_id"]; STATE["next_chip_id"] += 1
                record = {
                    "id": chip_id,
                    "type": "chip",
                    "created_at": utc_now(),
                    "before": {
                        "ts": b["ts"], "class": b["class"],
                        "center_mm": [b["center_x_mm"], b["center_y_mm"]],
                        "size_mm": [b["width_mm"], b["height_mm"]],
                        "angle_deg": b["angle_deg"]
                    },
                    "after": {
                        "ts": a["ts"], "class": a["class"],
                        "center_mm": [a["center_x_mm"], a["center_y_mm"]],
                        "size_mm": [a["width_mm"], a["height_mm"]],
                        "angle_deg": a["angle_deg"]
                    },
                    "name": f"Exfoliated Chip {chip_id}"
                }
                append_history({"event": "chip_movement", **record})
                write_permanent_file("chip", chip_id, record)

            elif b["class"] == "Raw Crystal Carrier":
                carrier_id = STATE["next_carrier_id"]; STATE["next_carrier_id"] += 1
                record = {
                    "id": carrier_id,
                    "type": "carrier",
                    "created_at": utc_now(),
                    "before": {
                        "ts": b["ts"], "class": b["class"],
                        "center_mm": [b["center_x_mm"], b["center_y_mm"]],
                        "size_mm": [b["width_mm"], b["height_mm"]],
                        "angle_deg": b["angle_deg"]
                    },
                    "after": {
                        "ts": a["ts"], "class": a["class"],
                        "center_mm": [a["center_x_mm"], a["center_y_mm"]],
                        "size_mm": [a["width_mm"], a["height_mm"]],
                        "angle_deg": a["angle_deg"]
                    },
                    "name": f"Carrier {carrier_id}"
                }
                append_history({"event": "carrier_movement", **record})
                write_permanent_file("carrier", carrier_id, record)

        # Persist counters
        save_state(STATE)

        # Roll the window: AFTER becomes the new BEFORE; restart the timer
        before_snapshot = after_snapshot
        cycle_start_ts = now_t
    # ------------------------------------------------------------

    virtual_screen.update_display(physical_screen)
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
