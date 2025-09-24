import pygame
import os
import json
import math
import numpy as np
import time
from datetime import datetime, timezone

VIRTUAL_WIDTH = 1920
VIRTUAL_HEIGHT = 1080

# --- CONFIG ---
VACUUM_INSET_PX = 8.0  # pixels inside polygon to place pickup dot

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

def inset_midpoint_on_side(a, b, poly_pts, inset_px=8.0):
    mx, my = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
    ex, ey = b[0] - a[0], b[1] - a[1]
    nx, ny = -ey, ex
    L = math.hypot(nx, ny) or 1.0
    nx /= L; ny /= L
    cx, cy = polygon_centroid(poly_pts)
    vx, vy = (cx - mx), (cy - my)
    if (nx * vx + ny * vy) < 0.0: nx, ny = -nx, -ny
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

def segment_to_segment_dist(a, b, c, d):
    if segments_intersect(a, b, c, d): return 0.0
    return min(
        point_to_segment_dist(a, c, d),
        point_to_segment_dist(b, c, d),
        point_to_segment_dist(c, a, b),
        point_to_segment_dist(d, a, b),
    )

def segments_intersect(a, b, c, d, eps=1e-9):
    def cross(u, v): return u[0]*v[1] - u[1]*v[0]
    def sub(p, q): return (p[0]-q[0], p[1]-q[1])
    r = sub(b, a); s = sub(d, c); rxs = cross(r, s); q_p = sub(c, a)
    if abs(rxs) < eps:
        if abs(cross(q_p, r)) >= eps: return False
        return True
    t = cross(q_p, s) / rxs; u = cross(q_p, r) / rxs
    return 0.0 - eps <= t <= 1.0 + eps and 0.0 - eps <= u <= 1.0 + eps

def side_disqualified(side, reference_polys_px, clearance_px=4.0):
    a, b = side; mid = segment_midpoint(a, b)
    for ref in reference_polys_px:
        if point_in_polygon(mid, ref, include_boundary=True): return True
        for e in poly_edges(ref):
            if segment_to_segment_dist(a, b, e[0], e[1]) <= clearance_px: return True
    return False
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
    bare_chip_locations_mm, carrier_pickups_mm = [], []
    reference_polys_px = []

    try:
        with open("yolo_positions.json", "r") as f: raw_data = json.load(f)

        # collect reference polygons
        for obj in raw_data:
            if obj.get("class") != "reference_side": continue
            if "xyxyxyxy" in obj and len(obj["xyxyxyxy"]) == 8:
                pts = np.array(obj["xyxyxyxy"], dtype=float).reshape(4, 2); reference_polys_px.append(pts.tolist())

        # main loop
        for obj in raw_data:
            label = obj["class"]
            if label not in display_classes: continue
            x, y = float(obj["x"]), float(obj["y"]); angle_deg = float(obj.get("angle_deg", 0))
            color = display_classes[label]

            has_poly = "xyxyxyxy" in obj and len(obj["xyxyxyxy"]) == 8
            pts_px = np.array(obj["xyxyxyxy"], dtype=float).reshape(4, 2) if has_poly else np.array([[x,y]]) # simplified
            draw_filled_polygon(virtual_screen.surface, color, pts_px.astype(int).tolist())
            _, width_mm, height_mm = polygon_mm_metrics(pts_px); X_mm, Y_mm = px_to_mm(x, y)

            # Bare chip pickup (inset)
            if label == "Bare Silicon Chip":
                sides = [(pts_px[i], pts_px[(i+1)%4]) for i in range(4)]
                lens = [segment_length(a,b) for (a,b) in sides]
                short_sides = [s for s,l in zip(sides,lens) if l<60]
                chosen = max(short_sides, key=lambda s:max(s[0][0],s[1][0])) if short_sides else sides[min(range(4), key=lambda i:lens[i])]
                pickup_mid = inset_midpoint_on_side(chosen[0], chosen[1], pts_px.tolist(), VACUUM_INSET_PX)
                pygame.draw.circle(virtual_screen.surface, (255,255,0), (int(pickup_mid[0]), int(pickup_mid[1])), 6)
                if X_mm<0: 
                #     pmx,pmy = px_to_mm(pickup_mid[0],pickup_mid[1])
                #     bare_chip_locations_mm.append({"ts":utc_now(),"x_mm":X_mm,"y_mm":Y_mm,"pickup_x_mm":pmx,"pickup_y_mm":pmy})
                    angle_theta = np.degrees(np.arccos(np.dot([X_mm, Y_mm], [10, 257]) / (np.linalg.norm([X_mm, Y_mm]) * np.linalg.norm([10, 257]))))
                    angle_phi = angle_deg
                    d = 9.025
                    action = 'UP' if angle_phi < angle_theta else 'DOWN'
                    stage_angle = 90 + angle_phi - angle_theta if action == 'UP' else -(90 - (angle_phi - angle_theta))
                    if action == 'UP': # if angle_phi > 0 and action == 'UP': 
                        pmx = X_mm - d*math.sin(math.radians(angle_phi))
                        pmy = Y_mm + d*math.cos(math.radians(angle_phi))
                    elif action == 'DOWN': # elif angle_phi > 0 and action == 'DOWN':
                        pmx = X_mm + d*math.sin(math.radians(angle_phi))
                        pmy = Y_mm - d*math.cos(math.radians(angle_phi))
                    # elif angle_phi < 0 and action == 'UP':  
                    #     pmx = X_mm - d*math.sin(math.radians(angle_phi))
                    #     pmy = Y_mm + d*math.cos(math.radians(angle_phi))

                    bare_chip_locations_mm.append({"ts":utc_now(),"angle_phi":angle_phi,"x_mm":X_mm,"y_mm":Y_mm,"pickup_x_mm":pmx,"pickup_y_mm":pmy, "stage_angle": stage_angle})

            # Carrier pickup (inset)
            if label == "Raw Crystal Carrier":
                sides=[(pts_px[i],pts_px[(i+1)%4]) for i in range(4)]
                lens=[segment_length(a,b) for (a,b) in sides]; idx_sorted=sorted(range(4),key=lambda i:lens[i])
                s1,s2=sides[idx_sorted[0]],sides[idx_sorted[1]]
                disq1=side_disqualified(s1,reference_polys_px,4.0); disq2=side_disqualified(s2,reference_polys_px,4.0)
                chosen=None
                if not disq1 and disq2: chosen=s1
                elif not disq2 and disq1: chosen=s2
                elif not disq1 and not disq2: chosen = s1 if max(s1[0][0],s1[1][0])>=max(s2[0][0],s2[1][0]) else s2
                if chosen: 
                    chosen_mid=inset_midpoint_on_side(chosen[0],chosen[1],pts_px.tolist(),VACUUM_INSET_PX)
                    pygame.draw.circle(virtual_screen.surface,(255,255,0),(int(chosen_mid[0]),int(chosen_mid[1])),6)
                    cmx,cmy=px_to_mm(chosen_mid[0],chosen_mid[1])
                    carrier_pickups_mm.append({"ts":utc_now(),"pickup_x_mm":cmx,"pickup_y_mm":cmy,"center_x_mm":X_mm,"center_y_mm":Y_mm})

            text=font.render(f"{label} ({X_mm:.1f}mm,{Y_mm:.1f}mm,{angle_deg:.1f}°)",True,(0,0,0))
            virtual_screen.surface.blit(text,(int(x)+30,int(y)-25))

    except Exception as e: print("Error:",e)

    if time.time()-last_save_time>UPDATE_INTERVAL_SECONDS:
        if bare_chip_locations_mm: json.dump(bare_chip_locations_mm, open("new_chip.json","w"), indent=2)
        if carrier_pickups_mm: json.dump(carrier_pickups_mm, open("carrier_pickups.json","w"), indent=2)
        last_save_time=time.time()

    virtual_screen.update_display(physical_screen); pygame.display.flip(); clock.tick(60)
pygame.quit()
