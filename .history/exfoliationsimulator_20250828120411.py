import pygame
import os
import json
import math
import numpy as np
import time
from datetime import datetime, timezone

VIRTUAL_WIDTH = 1920
VIRTUAL_HEIGHT = 1080

# ---------- Tracker config ----------
DISAPPEAR_GRACE = 0.6          # seconds a bare chip can vanish before counting as "picked up"
PLACEMENT_WINDOW = 180.0       # seconds after pickup to accept an exfoliated match
SIZE_TOL = 0.10                # relative size tolerance (10%)
ASPECT_TOL = 0.08              # aspect ratio tolerance
CENTER_MATCH_MM = 12.0         # mm to keep the same bare chip across frames
STATE_PATH = "tracker_state.json"
LOG_PATH = "chips_log.jsonl"
EXFOLIATED_DIR = "exfoliated_chips"
os.makedirs(EXFOLIATED_DIR, exist_ok=True)
# ------------------------------------

# NEW CALIBRATION (LEFT HALF)
H = np.array([
    [0.3584906,    0.00314465,  -342.880503],
    [0.0,         -0.3584906,    328.377358],
    [0.0,          0.0,            1.0]
])

# NEW CALIBRATION (RIGHT HALF)
H_right = np.array([
    [0.367901779,  -0.001588596,  -355.870660],
    [0.000021395,  -0.359439869,   332.684766],
    [0.000010698,   0.000000047,     1.0]
])

UPDATE_INTERVAL_SECONDS = 10

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def load_state():
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "next_chip_id": 1,
        "next_exfoliated_id": 1,
        "bare_open": {},        # chip_id -> record
        "picked_pool": {}       # chip_id -> record (awaiting placement)
    }

def save_state(state):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)

def log_event(chip_id, event_type, payload):
    rec = {"chip_id": chip_id, "type": event_type, **payload}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")

def write_exfoliated_file(exf_id, bare_rec, placed_payload):
    out = {
        "exfoliated_name": f"Exfoliated Chip {exf_id}",
        "chip_id": bare_rec["chip_id"],
        "bare": {
            "first_seen_ts": bare_rec["first_seen_ts"],
            "picked_up_ts": bare_rec.get("picked_up_ts"),
            "x_mm": bare_rec["center_mm"][0],
            "y_mm": bare_rec["center_mm"][1],
            "angle_deg": bare_rec.get("angle_deg"),
            "width_mm": bare_rec["fingerprint"]["w_mm"],
            "height_mm": bare_rec["fingerprint"]["h_mm"],
            "aspect": bare_rec["fingerprint"]["aspect"],
            "area_mm": bare_rec["fingerprint"]["area_mm"]
        },
        "exfoliated": {
            "placed_ts": placed_payload["ts"],
            "x_mm": placed_payload["x_mm"],
            "y_mm": placed_payload["y_mm"],
            "angle_deg": placed_payload.get("angle_deg"),
            "width_mm": placed_payload["w_mm"],
            "height_mm": placed_payload["h_mm"],
            "aspect": placed_payload["aspect"],
            "area_mm": placed_payload["area_mm"]
        }
    }
    path = os.path.join(EXFOLIATED_DIR, f"exfoliated_chip_{exf_id}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path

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
    w1 = dist_mm(mm_pts[0], mm_pts[1])
    w2 = dist_mm(mm_pts[2], mm_pts[3])
    h1 = dist_mm(mm_pts[1], mm_pts[2])
    h2 = dist_mm(mm_pts[3], mm_pts[0])
    width_mm  = 0.5 * (w1 + w2)
    height_mm = 0.5 * (h1 + h2)
    return mm_pts, width_mm, height_mm

# ---------- Geometry helpers ----------
def segment_midpoint(a, b): return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
def segment_length(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])

def point_to_segment_dist(p, a, b):
    px, py = p; ax, ay = a; bx, by = b
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    vv = vx*vx + vy*vy
    if vv == 0.0: return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx*vx + wy*vy) / vv))
    projx, projy = ax + t*vx, ay + t*vy
    return math.hypot(px - projx, py - projy)

def segments_intersect(a, b, c, d, eps=1e-9):
    def cross(u, v): return u[0]*v[1] - u[1]*v[0]
    def sub(p, q): return (p[0]-q[0], p[1]-q[1])
    r = sub(b, a); s = sub(d, c)
    rxs = cross(r, s); q_p = sub(c, a)
    if abs(rxs) < eps:
        if abs(cross(q_p, r)) >= eps:  # parallel
            return False
        t0 = (q_p[0]*r[0] + q_p[1]*r[1]) / (r[0]*r[0] + r[1]*r[1])
        t1 = t0 + (s[0]*r[0] + s[1]*r[1]) / (r[0]*r[0] + r[1]*r[1])
        return not (max(min(t0, t1), 0.0) > 1.0 or min(max(t0, t1), 1.0) < 0.0)
    t = cross(q_p, s) / rxs
    u = cross(q_p, r) / rxs
    return 0.0 - eps <= t <= 1.0 + eps and 0.0 - eps <= u <= 1.0 + eps

def segment_to_segment_dist(a, b, c, d):
    if segments_intersect(a, b, c, d): return 0.0
    return min(
        point_to_segment_dist(a, c, d),
        point_to_segment_dist(b, c, d),
        point_to_segment_dist(c, a, b),
        point_to_segment_dist(d, a, b),
    )

def poly_edges(poly): return [(poly[i], poly[(i+1) % len(poly)]) for i in range(len(poly))]

def point_on_segment(p, a, b, eps=1.0): return point_to_segment_dist(p, a, b) <= eps

def point_in_polygon(pt, polygon, include_boundary=True):
    x, y = pt
    if include_boundary:
        for i in range(len(polygon)):
            a = polygon[i]; b = polygon[(i + 1) % len(polygon)]
            if point_on_segment(pt, a, b, eps=1.0): return True
    inside = False
    for i in range(len(polygon)):
        x0, y0 = polygon[i]; x1, y1 = polygon[(i + 1) % len(polygon)]
        if (y0 > y) != (y1 > y):
            xin = (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0
            if x < xin: inside = not inside
    return inside

def side_disqualified(side, reference_polys_px, clearance_px=4.0):
    a, b = side
    mid = segment_midpoint(a, b)
    for ref in reference_polys_px:
        if point_in_polygon(mid, ref, include_boundary=True): return True
        for e in poly_edges(ref):
            if segment_to_segment_dist(a, b, e[0], e[1]) <= clearance_px: return True
    return False
# -----------------------------------------------

# ---------- Matching helpers ----------
def make_fingerprint(width_mm, height_mm):
    w = float(width_mm); h = float(height_mm)
    w_s, h_s = sorted([w, h])  # orientation agnostic
    aspect = w_s / max(h_s, 1e-6)
    area = w * h
    return {"w_mm": w_s, "h_mm": h_s, "aspect": aspect, "area_mm": area}

def similar_sizes(fp_a, fp_b):
    def rel_diff(a, b): return abs(a - b) / max(b, 1e-6)
    if rel_diff(fp_a["w_mm"], fp_b["w_mm"]) > SIZE_TOL: return False
    if rel_diff(fp_a["h_mm"], fp_b["h_mm"]) > SIZE_TOL: return False
    if abs(fp_a["aspect"] - fp_b["aspect"]) > ASPECT_TOL: return False
    return True
# --------------------------------------

class VirtualScreen:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.surface = pygame.Surface((width, height))
        self.scaled_surface = None
    def update_display(self, screen):
        screen_width, screen_height = screen.get_size()
        scale = min(screen_width / self.width, screen_height / self.height)
        new_w = int(self.width * scale); new_h = int(self.height * scale)
        if self.scaled_surface is None or new_w != self.scaled_surface.get_width():
            self.scaled_surface = pygame.Surface((new_w, new_h))
        pygame.transform.scale(self.surface, (new_w, new_h), self.scaled_surface)
        offset_x = (screen_width - new_w) // 2; offset_y = (screen_height - new_h) // 2
        screen.fill((0, 0, 0)); screen.blit(self.scaled_surface, (offset_x, offset_y))
        return offset_x, offset_y, scale

def load_image(name):
    try:
        return pygame.image.load(os.path.join("assets", name)).convert_alpha()
    except:
        surf = pygame.Surface((VIRTUAL_WIDTH, VIRTUAL_HEIGHT))
        surf.fill((240, 240, 240))
        return surf

pygame.init()
physical_screen = pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
pygame.display.set_caption("AI Exfoliation Simulator")
font = pygame.font.SysFont(None, 22)  # smaller label

virtual_screen = VirtualScreen(VIRTUAL_WIDTH, VIRTUAL_HEIGHT)
background_img = load_image("background.png")
virtual_screen.surface.blit(background_img, (0, 0))

clock = pygame.time.Clock()
running = True
last_save_time = time.time()

display_classes = {
    "Bare Silicon Chip": (128, 0, 128),
    "Exfoliated Silicon Chip": (0, 128, 128),
    "Raw Crystal Carrier": (255, 0, 0),
    "reference_side": (0, 0, 255),
}

def draw_filled_polygon(surface, color, pts_px):
    fill = pygame.Surface((VIRTUAL_WIDTH, VIRTUAL_HEIGHT), pygame.SRCALPHA)
    pygame.draw.polygon(fill, (*color, 70), pts_px)
    surface.blit(fill, (0, 0))
    pygame.draw.polygon(surface, color, pts_px, width=2)

# ---- Tracker state
state = load_state()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.VIDEORESIZE:
            physical_screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)

    offset_x, offset_y, scale = virtual_screen.update_display(physical_screen)
    virtual_screen.surface.blit(background_img, (0, 0))

    # Periodic buffers
    bare_chip_locations_mm = []   # -> new_chip.json
    carrier_pickups_mm = []       # -> carrier_pickups.json

    reference_polys_px = []  # for reference_side

    try:
        with open("yolo_positions.json", "r") as f:
            raw_data = json.load(f)

        # -------- PASS 1: collect reference polygons --------
        for obj in raw_data:
            if obj.get("class") != "reference_side":
                continue
            x = float(obj["x"]); y = float(obj["y"])
            angle_deg = float(obj.get("angle_deg", 0))
            if "xyxyxyxy" in obj and len(obj["xyxyxyxy"]) == 8:
                pts = np.array(obj["xyxyxyxy"], dtype=float).reshape(4, 2)
                reference_polys_px.append(pts.tolist())
            else:
                bar_w, bar_h = 160, 6
                bar = pygame.Surface((bar_w, bar_h), pygame.SRCALPHA)
                bar.fill((0,0,0,0))
                bar = pygame.transform.rotate(bar, -angle_deg)
                rect = bar.get_rect(center=(x, y))
                reference_polys_px.append([
                    [rect.left, rect.top],
                    [rect.right, rect.top],
                    [rect.right, rect.bottom],
                    [rect.left, rect.bottom]
                ])

        # ---- For tracker updates
        now_ts = time.time()
        now_iso = utc_now()
        seen_bare_ids_this_frame = set()
        bare_detections_this_frame = []
        exfol_detections_this_frame = []

        # -------- PASS 2: draw + collect detections --------
        for obj in raw_data:
            label = obj["class"]
            if label not in display_classes:
                continue

            x = float(obj["x"]); y = float(obj["y"])
            angle_deg = float(obj.get("angle_deg", 0))
            color = display_classes[label]

            # Draw reference_side
            if label == "reference_side":
                if "xyxyxyxy" in obj and len(obj["xyxyxyxy"]) == 8:
                    pts = np.array(obj["xyxyxyxy"], dtype=float).reshape(4, 2)
                    draw_filled_polygon(virtual_screen.surface, color, pts.astype(int).tolist())
                else:
                    bar_w, bar_h = 160, 6
                    bar = pygame.Surface((bar_w, bar_h), pygame.SRCALPHA)
                    bar.fill(color)
                    bar = pygame.transform.rotate(bar, -angle_deg)
                    virtual_screen.surface.blit(bar, bar.get_rect(center=(x, y)))
                ref_text = font.render("reference_side", True, (0, 0, 0))
                virtual_screen.surface.blit(ref_text, (int(x) + 12, int(y) - 12))
                continue

            # Build polygon
            has_poly = "xyxyxyxy" in obj and len(obj["xyxyxyxy"]) == 8
            if has_poly:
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

            # ----- Bare chip pickup dot (same logic as before)
            if label == "Bare Silicon Chip":
                sides = [(pts_px[i], pts_px[(i + 1) % 4]) for i in range(4)]
                lens = [segment_length(a, b) for (a, b) in sides]
                length_threshold = 60
                short_sides = [s for s, l in zip(sides, lens) if l < length_threshold]
                if short_sides:
                    def max_edge_x(side): return max(side[0][0], side[1][0])
                    pickup_side = max(short_sides, key=max_edge_x)
                else:
                    idx_short = min(range(4), key=lambda i: lens[i])
                    pickup_side = sides[idx_short]
                pickup_mid = segment_midpoint(pickup_side[0], pickup_side[1])
                pygame.draw.circle(virtual_screen.surface, (255, 255, 0), (int(pickup_mid[0]), int(pickup_mid[1])), 6)

                # Restore left-side save with pickup mm
                pickup_mm_x, pickup_mm_y = px_to_mm(pickup_mid[0], pickup_mid[1])
                if X_mm < 0:
                    bare_chip_locations_mm.append({
                        "ts": now_iso,
                        "x_px": round(float(x), 2),
                        "y_px": round(float(y), 2),
                        "x_mm": round(float(X_mm), 2),
                        "y_mm": round(float(Y_mm), 2),
                        "angle_deg": float(angle_deg),
                        "pickup_x_mm": round(float(pickup_mm_x), 2),
                        "pickup_y_mm": round(float(pickup_mm_y), 2)
                    })

            # ----- Carrier strict pickup + save
            if label == "Raw Crystal Carrier":
                sides = [(pts_px[i], pts_px[(i + 1) % 4]) for i in range(4)]
                lens = [segment_length(a, b) for (a, b) in sides]
                idx_sorted = sorted(range(4), key=lambda i: lens[i])
                s1, s2 = sides[idx_sorted[0]], sides[idx_sorted[1]]
                disq1 = side_disqualified(s1, reference_polys_px, clearance_px=4.0)
                disq2 = side_disqualified(s2, reference_polys_px, clearance_px=4.0)
                chosen_mid = None
                if not disq1 and disq2:
                    chosen_mid = segment_midpoint(s1[0], s1[1])
                elif not disq2 and disq1:
                    chosen_mid = segment_midpoint(s2[0], s2[1])
                elif not disq1 and not disq2:
                    def right_score(s): return max(s[0][0], s[1][0])
                    chosen = s1 if right_score(s1) >= right_score(s2) else s2
                    chosen_mid = segment_midpoint(chosen[0], chosen[1])
                if chosen_mid is not None:
                    pygame.draw.circle(virtual_screen.surface, (255, 255, 0), (int(chosen_mid[0]), int(chosen_mid[1])), 6)
                    c_px_mm, c_py_mm = px_to_mm(chosen_mid[0], chosen_mid[1])
                    carrier_pickups_mm.append({
                        "ts": now_iso,
                        "pickup_x_mm": round(float(c_px_mm), 2),
                        "pickup_y_mm": round(float(c_py_mm), 2),
                        "center_x_mm": round(float(X_mm), 2),
                        "center_y_mm": round(float(Y_mm), 2),
                        "angle_deg": float(angle_deg)
                    })

            # ---- Minimal label
            label_text = f"{label} ({X_mm:.1f}mm, {Y_mm:.1f}mm, {angle_deg:.1f}°)"
            text = font.render(label_text, True, (0, 0, 0))
            virtual_screen.surface.blit(text, (int(x) + 30, int(y) - 25))

            # ---- Collect for tracker
            fp = make_fingerprint(width_mm, height_mm)
            det = {
                "label": label, "ts": now_ts, "iso": now_iso,
                "x_mm": X_mm, "y_mm": Y_mm, "angle_deg": angle_deg,
                "w_mm": fp["w_mm"], "h_mm": fp["h_mm"],
                "aspect": fp["aspect"], "area_mm": fp["area_mm"]
            }
            if label == "Bare Silicon Chip": bare_detections_this_frame.append(det)
            elif label == "Exfoliated Silicon Chip": exfol_detections_this_frame.append(det)

        # ---- Associate bare detections to open bare records (keep stable chip_id)
        def dist_mm(a, b): return math.hypot(a[0]-b[0], a[1]-b[1])
        for det in bare_detections_this_frame:
            det_center = (det["x_mm"], det["y_mm"])
            det_fp = {"w_mm": det["w_mm"], "h_mm": det["h_mm"], "aspect": det["aspect"], "area_mm": det["area_mm"]}
            match_id = None; best_d = 1e9
            for chip_id, rec in state["bare_open"].items():
                if not similar_sizes(det_fp, rec["fingerprint"]): continue
                d = dist_mm(det_center, tuple(rec["center_mm"]))
                if d <= CENTER_MATCH_MM and d < best_d:
                    best_d = d; match_id = chip_id
            if match_id is None:
                chip_id = str(state["next_chip_id"]); state["next_chip_id"] += 1
                state["bare_open"][chip_id] = {
                    "chip_id": chip_id,
                    "first_seen_ts": det["iso"],
                    "last_seen_ts": det["iso"],
                    "last_seen_time": det["ts"],
                    "center_mm": [det["x_mm"], det["y_mm"]],
                    "angle_deg": det["angle_deg"],
                    "fingerprint": {"w_mm": det["w_mm"], "h_mm": det["h_mm"], "aspect": det["aspect"], "area_mm": det["area_mm"]}
                }
                log_event(chip_id, "bare_detected", {
                    "ts": det["iso"], "x_mm": det["x_mm"], "y_mm": det["y_mm"], "angle_deg": det["angle_deg"]
                })
                seen_bare_ids_this_frame.add(chip_id)
            else:
                rec = state["bare_open"][match_id]
                rec["last_seen_ts"] = det["iso"]
                rec["last_seen_time"] = det["ts"]
                rec["center_mm"] = [det["x_mm"], det["y_mm"]]
                rec["angle_deg"] = det["angle_deg"]
                seen_bare_ids_this_frame.add(match_id)

        # ---- Mark picked up (not seen this frame and past grace)
        to_pick = []
        for chip_id, rec in state["bare_open"].items():
            last_time = rec.get("last_seen_time", 0)
            if chip_id not in seen_bare_ids_this_frame and (now_ts - last_time) > DISAPPEAR_GRACE:
                to_pick.append(chip_id)
        for chip_id in to_pick:
            rec = state["bare_open"].pop(chip_id)
            rec["picked_up_ts"] = utc_now()
            rec["picked_up_time"] = time.time()
            state["picked_pool"][chip_id] = rec
            log_event(chip_id, "picked_up", {
                "ts": rec["picked_up_ts"],
                "x_mm": rec["center_mm"][0],
                "y_mm": rec["center_mm"][1]
            })

        # ---- Match exfoliated detections to recently picked chips
        to_remove_from_pool = []
        for det in exfol_detections_this_frame:
            det_fp = {"w_mm": det["w_mm"], "h_mm": det["h_mm"], "aspect": det["aspect"], "area_mm": det["area_mm"]}
            best_id = None; best_score = 1e9
            for chip_id, rec in state["picked_pool"].items():
                if (det["ts"] - rec.get("picked_up_time", 0)) > PLACEMENT_WINDOW: continue
                if not similar_sizes(det_fp, rec["fingerprint"]): continue
                szdiff = abs(det_fp["w_mm"]-rec["fingerprint"]["w_mm"]) + abs(det_fp["h_mm"]-rec["fingerprint"]["h_mm"])
                if szdiff < best_score:
                    best_score = szdiff; best_id = chip_id
            if best_id is not None:
                rec = state["picked_pool"][best_id]
                exf_id = state["next_exfoliated_id"]; state["next_exfoliated_id"] += 1
                placed_payload = {
                    "ts": det["iso"],
                    "x_mm": det["x_mm"], "y_mm": det["y_mm"],
                    "angle_deg": det["angle_deg"],
                    "w_mm": det["w_mm"], "h_mm": det["h_mm"],
                    "aspect": det["aspect"], "area_mm": det["area_mm"]
                }
                path = write_exfoliated_file(exf_id, rec, placed_payload)
                log_event(best_id, "placed_exfoliated", {
                    "ts": det["iso"], "x_mm": det["x_mm"], "y_mm": det["y_mm"],
                    "angle_deg": det["angle_deg"], "exfoliated_name": f"Exfoliated Chip {exf_id}",
                    "record_path": path
                })
                to_remove_from_pool.append(best_id)

        for chip_id in to_remove_from_pool:
            state["picked_pool"].pop(chip_id, None)

        # Optional: cull very old picked_pool entries
        old_ids = []
        for chip_id, rec in state["picked_pool"].items():
            if now_ts - rec.get("picked_up_time", 0) > (PLACEMENT_WINDOW + 30.0):
                old_ids.append(chip_id)
        for chip_id in old_ids:
            state["picked_pool"].pop(chip_id, None)

        save_state(state)

    except Exception as e:
        print("Error:", e)

    # Mouse readout (mm)
    mouse_pos = pygame.mouse.get_pos()
    mx = (mouse_pos[0] - offset_x) / scale
    my = (mouse_pos[1] - offset_y) / scale
    X_mouse, Y_mouse = pixel_to_adjusted_mm_dual(mx, my, VIRTUAL_WIDTH, VIRTUAL_HEIGHT)
    mouse_text = font.render(f"Mouse: ({X_mouse:.1f}mm, {Y_mouse:.1f}mm)", True, (0, 0, 0))
    virtual_screen.surface.blit(mouse_text, (10, VIRTUAL_HEIGHT - 30))

    # Periodic saves for pickups
    if time.time() - last_save_time > UPDATE_INTERVAL_SECONDS:
        try:
            if bare_chip_locations_mm:
                with open("new_chip.json", "w") as out_f:
                    json.dump(bare_chip_locations_mm, out_f, indent=2)
                print(f"[Saved chips] {len(bare_chip_locations_mm)} -> new_chip.json")
            if carrier_pickups_mm:
                with open("carrier_pickups.json", "w") as out_f:
                    json.dump(carrier_pickups_mm, out_f, indent=2)
                print(f"[Saved carriers] {len(carrier_pickups_mm)} -> carrier_pickups.json")
            last_save_time = time.time()
        except Exception as e:
            print("Error saving JSON:", e)

    virtual_screen.update_display(physical_screen)
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
