import cv2
import numpy as np
import pygame

# ==========================================
# 1. CONFIGURATION & SETUP
# ==========================================
WIDTH, HEIGHT = 800, 600
NUM_PARTICLES = 6000  # Dense, but contained

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Contained Holographic Aura")
clock = pygame.time.Clock()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# ==========================================
# 2. THE CONTAINED PHYSICS ENGINE
# ==========================================
# Columns: [x, y, vx, vy, lifespan, max_lifespan]
particles = np.zeros((NUM_PARTICLES, 6))

particle_layer = pygame.Surface((WIDTH, HEIGHT))
particle_layer.fill((0, 0, 0))

fade_layer = pygame.Surface((WIDTH, HEIGHT))
fade_layer.fill((0, 0, 0))
# 45/255: Faster fade so the light doesn't stretch too far across the room
fade_layer.set_alpha(45)

time_step = 0.0


def emit_contained_aura(xs, ys, num_to_spawn=400):
    """Spawns particles that stay glued to the phone's shape"""
    dead_mask = particles[:, 4] <= 0
    dead_indices = np.where(dead_mask)[0]

    if len(dead_indices) > 0 and len(xs) > 0:
        spawn_count = min(num_to_spawn, len(dead_indices))
        spawn_idx = dead_indices[:spawn_count]

        # Spawn perfectly on the phone screen mask
        random_indices = np.random.randint(0, len(xs), spawn_count)

        particles[spawn_idx, 0] = xs[random_indices]
        particles[spawn_idx, 1] = ys[random_indices]

        # ⚡ VELOCITY CHANGE: Barely any movement. They just vibrate slightly.
        particles[spawn_idx, 2] = np.random.uniform(-0.5, 0.5, spawn_count)
        particles[spawn_idx, 3] = np.random.uniform(-1.5, 0.5, spawn_count)  # Tiny upward bias

        # ⚡ LIFESPAN CHANGE: Extremely short. They die before they can float away.
        lifespans = np.random.uniform(10, 25, spawn_count)
        particles[spawn_idx, 4] = lifespans
        particles[spawn_idx, 5] = lifespans


# ==========================================
# 3. THE MAIN RENDER LOOP
# ==========================================
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    ret, frame = cap.read()
    if not ret:
        print("Could not read camera frame.")
        break

    frame = cv2.flip(frame, 1)

    # --- A. DRAW THE WEBCAM FEED ---
    dark_frame = cv2.convertScaleAbs(frame, alpha=0.5, beta=0)
    rgb_frame = cv2.cvtColor(dark_frame, cv2.COLOR_BGR2RGB)
    rgb_frame = np.swapaxes(rgb_frame, 0, 1)
    frame_surface = pygame.surfarray.make_surface(rgb_frame)
    screen.blit(pygame.transform.scale(frame_surface, (WIDTH, HEIGHT)), (0, 0))

    # --- B. SHAPE-TRACKING THE PHONE SCREEN ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)

    _, bright_mask = cv2.threshold(blurred, 235, 255, cv2.THRESH_BINARY)
    ys, xs = np.where(bright_mask > 0)

    if len(xs) > 15:
        emit_contained_aura(xs, ys, num_to_spawn=400)

    # --- C. UPDATE PHYSICS (HIGH FRICTION) ---
    time_step += 0.05
    active_mask = particles[:, 4] > 0

    active_x = particles[active_mask, 0]
    active_y = particles[active_mask, 1]

    # Very subtle magnetic wobble (no wild swirling)
    particles[active_mask, 2] += np.sin(active_y * 0.1 + time_step) * 0.1
    particles[active_mask, 3] += np.cos(active_x * 0.1 - time_step) * 0.1

    # ⚡ HIGH FRICTION: Forces particles to stop moving almost immediately
    particles[active_mask, 2] *= 0.80
    particles[active_mask, 3] *= 0.80

    particles[active_mask, 0] += particles[active_mask, 2]
    particles[active_mask, 1] += particles[active_mask, 3]
    particles[active_mask, 4] -= 1  # Fast aging

    # --- D. RENDER THE TOUCHDESIGNER FEEDBACK LOOP ---
    particle_layer.blit(fade_layer, (0, 0))

    for p in particles[active_mask]:
        ratio = max(0.0, min(1.0, p[4] / p[5]))

        # Color: Intense Electric Cyan fading to Deep Blue
        r = int(100 * ratio)
        g = int(220 * ratio)
        b = 255

        r = max(0, min(255, r))
        g = max(0, min(255, g))

        # Micro-dots for a high-res look
        radius = 2 if ratio > 0.5 else 1

        pygame.draw.circle(particle_layer, (r, g, b), (int(p[0]), int(p[1])), radius)

    screen.blit(particle_layer, (0, 0), special_flags=pygame.BLEND_ADD)

    pygame.display.flip()
    clock.tick(60)

cap.release()
pygame.quit()
