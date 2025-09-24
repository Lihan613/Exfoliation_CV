import pygame
import os
import json
import math
import numpy as np
import time

VIRTUAL_WIDTH = 1920
VIRTUAL_HEIGHT = 1080

H = np.array([
    [0.4251141, 0.0021658, -408.0182],
    [0.0035723, -0.4286728, 347.6000],
    [-8.717e-08, 5.223e-06, 1.0]
])
H_right = np.array([
    [0.4483407, 0.0040874, -428.5115],
    [-0.0012566, -0.4435946, 366.8326],
    [1.1278e-05, 1.6612e-05, 1.0]
])

UPDATE_INTERVAL_SECONDS = 10

def pixel_to_adjusted_mm_dual(u, v, screen_w, screen_h):
    u_orig = u * VIRTUAL_WIDTH / screen_w
    v_orig = v * VIRTUAL_HEIGHT / screen_h
    H_use = H if u_orig < VIRTUAL_WIDTH / 2 else H_right
    denom = H_use[2, 0] * u_orig + H_use[2, 1] * v_orig + H_use[2, 2]
    X_mm = (H_use[0, 0] * u_orig + H_use[0, 1] * v_orig + H_use[0, 2]) / denom
    Y_mm = (H_use[1, 0] * u_orig + H_use[1, 1] * v_orig + H_use[1, 2]) / denom
    return round(X_mm, 1), round(Y_mm, 1)

class VirtualScreen:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.surface = pygame.Surface((width, height))
        self.scaled_surface = None

    def update_display(self, screen):
        screen_width, screen_height = screen.get_size()
        scale = min(screen_width / self.width, screen_height / self.height)
        new_w = int(self.width * scale)
        new_h = int(self.height * scale)
        if self.scaled_surface is None or new_w != self.scaled_surface.get_width():
            self.scaled_surface = pygame.Surface((new_w, new_h))
        pygame.transform.scale(self.surface, (new_w, new_h), self.scaled_surface)
        offset_x = (screen_width - new_w) // 2
        offset_y = (screen_height - new_h) // 2
        screen.fill((0, 0, 0))
        screen.blit(self.scaled_surface, (offset_x, offset_y))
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
font = pygame.font.SysFont(None, 30)

virtual_screen = VirtualScreen(VIRTUAL_WIDTH, VIRTUAL_HEIGHT)
background_img = load_image("background.png")
virtual_screen.surface.blit(background_img, (0, 0))

clock = pygame.time.Clock()
running = True
last_save_time = time.time()

display_classes = {
    "Bare Silicon Chip": (128, 0, 128),
    "Exfoliated Silicon Chip": (0, 128, 128),
    "Raw Crystal Carrier": (255, 0, 0)
}

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.VIDEORESIZE:
            physical_screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)

    offset_x, offset_y, scale = virtual_screen.update_display(physical_screen)
    virtual_screen.surface.blit(background_img, (0, 0))
    bare_chip_locations_mm = []

    try:
        with open("yolo_positions.json", "r") as f:
            raw_data = json.load(f)

        for obj in raw_data:
            label = obj["class"]
            if label not in display_classes:
                continue

            x = obj["x"]
            y = obj["y"]
            angle_deg = obj.get("angle_deg", 0)
            X_mm, Y_mm = pixel_to_adjusted_mm_dual(x, y, VIRTUAL_WIDTH, VIRTUAL_HEIGHT)

            rect_size = 50 if "Chip" in label else 80
            box_surface = pygame.Surface((rect_size, rect_size), pygame.SRCALPHA)
            box_surface.fill(display_classes[label])
            rotated_box = pygame.transform.rotate(box_surface, -angle_deg)
            virtual_screen.surface.blit(rotated_box, rotated_box.get_rect(center=(x, y)))

            pickup_x, pickup_y = x, y
            pickup_x_mm, pickup_y_mm = X_mm, Y_mm

            if "xyxyxyxy" in obj and "Chip" in label:
                try:
                    box = np.array(obj["xyxyxyxy"]).reshape(4, 2)
                    sides = [(box[i], box[(i + 1) % 4]) for i in range(4)]
                    lens = [np.linalg.norm(a - b) for a, b in sides]

                    # Threshold for "short" sides (tune if needed)
                    length_threshold = 60
                    short_sides = [s for s, l in zip(sides, lens) if l < length_threshold]

                    if short_sides:
                        def max_edge_x(side):
                            return max(side[0][0], side[1][0])

                        pickup_side = max(short_sides, key=max_edge_x)
                        pickup_point = (pickup_side[0] + pickup_side[1]) / 2
                        pickup_x, pickup_y = float(pickup_point[0]), float(pickup_point[1])
                        pickup_x_mm, pickup_y_mm = pixel_to_adjusted_mm_dual(
                            pickup_x, pickup_y, VIRTUAL_WIDTH, VIRTUAL_HEIGHT)

                        # Optional: draw pickup point
                        pygame.draw.circle(virtual_screen.surface, (255, 255, 0), (int(pickup_x), int(pickup_y)), 6)

                except Exception as e:
                    print("Pickup logic error:", e)

            label_text = f"{label} ({X_mm}mm, {Y_mm}mm, {angle_deg:.1f}°)"
            text = font.render(label_text, True, (0, 0, 0))
            virtual_screen.surface.blit(text, (x + 30, y - 25))

            if label == "Bare Silicon Chip" and X_mm < 0:
                bare_chip_locations_mm.append({
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "x_mm": X_mm,
                    "y_mm": Y_mm,
                    "angle_deg": angle_deg,
                    "pickup_x_mm": pickup_x_mm,
                    "pickup_y_mm": pickup_y_mm
                })

    except Exception as e:
        print("Error loading JSON:", e)

    mouse_pos = pygame.mouse.get_pos()
    mx = (mouse_pos[0] - offset_x) / scale
    my = (mouse_pos[1] - offset_y) / scale
    X_mouse, Y_mouse = pixel_to_adjusted_mm_dual(mx, my, VIRTUAL_WIDTH, VIRTUAL_HEIGHT)
    mouse_text = font.render(f"Mouse: ({X_mouse}mm, {Y_mouse}mm)", True, (0, 0, 0))
    virtual_screen.surface.blit(mouse_text, (10, VIRTUAL_HEIGHT - 30))

    if time.time() - last_save_time > UPDATE_INTERVAL_SECONDS and bare_chip_locations_mm:
        try:
            with open("new_chip.json", "w") as out_f:
                json.dump(bare_chip_locations_mm, out_f, indent=2)
            print(f"[Saved] {len(bare_chip_locations_mm)} chips")
            last_save_time = time.time()
        except Exception as e:
            print("Error saving JSON:", e)

    virtual_screen.update_display(physical_screen)
    pygame.display.flip()
    clock.tick(60)

pygame.quit()