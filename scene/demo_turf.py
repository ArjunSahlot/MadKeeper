"""Match-day pitch albedo and grass geometry.

source/Grass005.jpg combines the color and ambient occlusion maps from
ambientCG's Grass 005, licensed under CC0 1.0. The bundled source makes
the generator usable offline. Grass005_normal.jpg holds its OpenGL normal map. https://ambientcg.com/a/Grass005
"""

import struct
from pathlib import Path

import numpy as np
from PIL import Image

LENGTH, HALF_WIDTH, PAINT_WIDTH = 73.5, 23.8, 0.084
# World-space rectangles (metres), also used to assign UVs to the blades.
PITCH = (-6, 79.5, -31, 31)
BOX = (-2, 14, -6, 6)
SPOT = (6.1, 9.3, -1.6, 1.6)
# Three 5.5 m mowing bands reach the penalty area; the rest meet at halfway.
MOW_EDGES = np.array([0, 3.85, 7.7, 11.55, 15.75, 19.95, 24.15, 28.35, 32.55, 36.75])
SOURCE = Path(__file__).parent / "source" / "Grass005.jpg"


def uv(x, y, bounds):
    xmin, xmax, ymin, ymax = bounds
    return (x - xmin) / (xmax - xmin), (y - ymin) / (ymax - ymin)


def line_distance(x, y):
    """Signed distance to paint. Position and width match the shared pitch scale."""
    # Fold all four quadrants, drawing one half of one penalty area.
    ex = np.minimum(x, LENGTH - x)
    ay = np.abs(y)
    half = PAINT_WIDTH / 2
    goal = np.maximum(abs(ex - half), ay - HALF_WIDTH + half)
    touch = np.maximum(abs(ay - HALF_WIDTH + half), half - ex)
    center = np.maximum(abs(x - LENGTH / 2), ay - HALF_WIDTH + half)
    center_ring = abs(np.hypot(x - LENGTH / 2, y) - 6.405)
    # Each folded rectangle has one front and one side segment.
    edges = np.minimum(np.minimum(goal, touch), np.minimum(center, center_ring))
    for depth, width in [(3.85, 6.412), (11.55, 14.112)]:
        side = np.maximum(abs(ay - width + half), np.maximum(half - ex, ex - depth + half))
        front = np.maximum(abs(ex - depth + half), ay - width + half)
        edges = np.minimum(edges, np.minimum(side, front))
    arc = np.maximum(abs(np.hypot(ex - 7.7, y) - 6.405), 11.55 - ex)
    corner = np.maximum(abs(np.hypot(ex, ay - HALF_WIDTH) - 0.7), np.maximum(-ex, ay - HALF_WIDTH))
    edges = np.minimum(edges, np.minimum(arc, corner)) - half
    spots = np.minimum(np.hypot(ex - 7.7, y), np.hypot(x - LENGTH / 2, y)) - 0.075
    return np.minimum(edges, spots)


def divots(rng):
    # Concentrated around set-piece spots and the keeper's lateral push-off area.
    marks = []
    for end in (0, LENGTH):
        sign = 1 if end == 0 else -1
        for center, scatter, count in [((1.0, 0), (0.83, 2.0), 90), ((7.7, 0), (0.82, 0.58), 45)]:
            xs, ys = rng.normal(center, scatter, (count, 2)).T
            for px, py in zip(xs, ys):
                angle = rng.uniform(-1.0, 1.0)
                marks.append((end + sign * px, py, np.cos(angle), np.sin(angle),
                              rng.uniform(0.018, 0.068), rng.uniform(0.006, 0.022),
                              rng.uniform(0.16, 0.54)))
    return marks


def write_albedo(out, label, bounds, resolution, source, marks, normal_source=None):
    xmin, xmax, ymin, ymax = bounds
    width, height = resolution
    dx, dy = (xmax - xmin) / width, (ymax - ymin) / height
    x = (xmin + (np.arange(width, dtype=np.float32) + 0.5) * dx)[None, :]
    # Sample a prefiltered source at the texel footprint of this particular camera region.
    period = 0.90
    sample_size = max(32, min(source.width, round(period / dx)))
    sample = np.asarray(source.resize((sample_size, sample_size), Image.Resampling.LANCZOS), np.float32)
    sample_mean = sample.mean(axis=(0, 1))
    if normal_source:
        normal = np.asarray(normal_source.resize((sample_size, sample_size), Image.Resampling.LANCZOS), np.float32)
        normal_image = np.empty((height, width, 3), np.uint8)
    image = np.empty((height, width, 3), np.uint8)
    # Lateral wheel marks, growth variation and paint use world coordinates on both UV charts.
    for first in range(0, height, 64):
        last = min(first + 64, height)
        y = (ymax - (np.arange(first, last, dtype=np.float32) + 0.5) * dy)[:, None]
        ex = np.minimum(x, LENGTH - x)
        # Short, irregular wheel-overlap ridges and gentle changes in roller direction.
        seam = 0.012 * np.sin(y * 0.65 + 0.16 * x) + 0.012 * np.sin(0.28 * y - 0.1 * x)
        mow_x = np.clip(ex + seam, 0.001, LENGTH / 2 - 0.001)
        band = np.searchsorted(MOW_EDGES, mow_x, side="right") - 1
        t = (mow_x - MOW_EDGES[band]) / (MOW_EDGES[band + 1] - MOW_EDGES[band])
        direction = (1 - 2 * (band % 2)) * np.where(x < LENGTH / 2, 1, -1)
        boundary = np.maximum(0, 1 - np.minimum(t, 1 - t) * 70)
        hatch = np.tanh(3.2 * np.sin(y * np.pi / 4.0))
        mown = direction * (1 - boundary) * 0.102 + 0.021 * hatch
        tracks = 0.012 * np.cos(4 * np.pi * t) + 0.014 * np.cos(8 * np.pi * t)
        # Distort the sample coordinates gradually to suppress visible texture repetition.
        sx = x / period + 0.12 * np.sin(1.9 * y + x * 0.3)
        sy = y / period + 0.12 * np.sin(1.4 * x - y * 0.5)
        iy = np.floor(sy * sample_size).astype(int) % sample_size
        ix = np.floor(sx * sample_size).astype(int) % sample_size
        grain = sample[iy, ix]
        if normal_source:
            # Fade the relief across the seam between the close and medium shots.
            edge = np.minimum(np.minimum(x - xmin, xmax - x), np.minimum(y - ymin, ymax - y))
            strength = np.clip(edge * 4, 0, 1) * 0.72
            flat = np.array([127.5, 127.5, 255])
            normal_image[first:last] = (flat + strength[..., None] * (normal[iy, ix] - flat)).astype(np.uint8)
        tone = (grain / sample_mean - 1).clip(-0.75, 0.75)
        growth = 0.024 * np.sin(1.7 * x + 0.83 * y) * np.cos(1.18 * y - 0.1 * x)
        growth += 0.013 * np.sin(6.8 * x - 1.65 * y) * np.cos(4.93 * y + 1.65 * x)
        outdist = np.maximum(-ex, np.abs(y) - HALF_WIDTH)
        inside = np.clip(1 - outdist * 5, 0, 1)
        shade = 1 + growth + inside * (mown + tracks) - (1 - inside) * 0.11
        color = np.array([51, 109, 47], dtype=np.float32) * shade[..., None] * (1 + 0.84 * tone)
        wear = np.exp(-((ex - 0.55) / 1.15) ** 2 - (y / 2.5) ** 4) * 0.28
        wear += np.exp(-((ex - 7.7) ** 2 + (1.6 * y) ** 2) / 0.58) * 0.31
        for px, py, a, b, length, span, strength in marks:
            if py + length < y[-1, 0] or py - length > y[0, 0] or px + length < xmin or px - length > xmax:
                continue
            sl = slice(max(0, int((px - length - xmin) / dx) - 1),
                       min(width, int((px + length - xmin) / dx) + 2))
            ox, oy = x[:, sl] - px, y - py
            radius = ((a * ox + b * oy) / length) ** 2 + ((a * oy - b * ox) / span) ** 2
            wear[:, sl] += strength * np.maximum(0, 1 - radius)
        wear = np.clip(wear * (0.86 - tone[..., 1]), 0, 0.82)
        earth = np.array([98, 88, 58]) * (1 + 0.58 * tone)
        color += wear[..., None] * (earth - color)
        # Pale warm line paint follows the individual blades, with a feathered and chipped edge.
        distance = line_distance(x, y) + tone[..., 1] * 0.013
        paint = np.clip(0.5 - distance / max(0.005, dx), 0, 1)
        paint *= np.clip(0.93 + 0.23 * tone[..., 1], 0.67, 1)
        chalk = np.array([210, 218, 201]) * (1 + 0.23 * tone)
        color += paint[..., None] * (chalk - color)
        # A narrow flush drainage channel separates the grass apron from the service strip.
        apron = np.clip((outdist - 1.92) / 0.025, 0, 1)
        grate = np.where((outdist > 1.91) & (outdist < 2.02),
                         np.where(np.cos(np.where(-ex > np.abs(y) - HALF_WIDTH, y, x) * 95) > 0.2, 0.65, 1.2), 1)
        rubber = np.array([43, 65, 56]) * grate[..., None] * (1 + tone * 0.42)
        image[first:last] = np.clip(color + apron[..., None] * (rubber - color), 0, 255).astype(np.uint8)
    Image.fromarray(image).save(out / f"turf_{label}.png", compress_level=1)
    if normal_source:
        Image.fromarray(normal_image).save(out / f"turf_{label}_normal.png", compress_level=1)


def write_surface(out, label, bounds, faces):
    # A hidden underside vertex provides a 3-D convex hull for MuJoCo mesh compilation.
    vertices, coords, polys = [], [], []
    for xmin, xmax, ymin, ymax in faces:
        base = len(vertices) + 1
        for x, y in [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]:
            vertices.append((x, y, 0))
            coords.append(uv(x, y, bounds))
        polys.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    vertices.append((bounds[0], bounds[2], -0.08))
    coords.append((0, 0))
    polys.append((len(vertices), 2, 1))
    with (out / f"turf_{label}.obj").open("w") as f:
        f.writelines("v %.6f %.6f %.6f\n" % v for v in vertices)
        f.writelines("vt %.8f %.8f\n" % p for p in coords)
        f.write("vn 0 0 1\nvn 0 -1 0\n")
        for i, face in enumerate(polys):
            normal = 2 if i == len(polys) - 1 else 1
            f.write("f " + " ".join(f"{p}/{p}/{normal}" for p in face) + "\n")


def write_blades(out, rng):
    # A continuous falloff avoids a disc of dark geometry around the penalty spot in the TV view.
    xmin, xmax, ymin, ymax = BOX
    x = rng.uniform(xmin, xmax, 240_000)
    y = rng.uniform(ymin, ymax, len(x))
    density = 0.065 + 0.75 * np.exp(-((x - 7.7) / 3.6) ** 2 - (y / 2.4) ** 2)
    density += 0.54 * np.exp(-((x - 1.1) / 2.5) ** 2 - (y / 3.4) ** 2)
    edge = np.minimum.reduce((x - xmin, xmax - x, y - ymin, ymax - y))
    keep = rng.random(len(x)) < density * np.clip(edge, 0, 1)
    # Two to four leaves emerge together, each leaning with its individual mowing pass.
    x, y = x[keep], y[keep]
    # Extra tufts at the grass-level replay lens, falling off toward the edges of its chart.
    close_x = rng.normal(7.7, 0.63, 56_000)
    close_y = rng.normal(0, 0.56, len(close_x))
    x = np.concatenate((x, close_x))
    y = np.concatenate((y, close_y))
    inside = (x >= SPOT[0]) & (x < SPOT[1]) & (y >= SPOT[2]) & (y < SPOT[3])
    return (write_leaves(out, "blades", x[~inside], y[~inside], BOX, rng)
            + write_leaves(out, "close_blades", x[inside], y[inside], SPOT, rng))


def write_leaves(out, label, x, y, bounds, rng):
    counts = rng.integers(2, 5, size=len(x))
    x, y = np.repeat(x, counts), np.repeat(y, counts)
    n = len(x)
    x += rng.normal(0, 0.002, n)
    y += rng.normal(0, 0.002, n)
    base = np.column_stack((x, y, np.zeros(n)))
    height = rng.uniform(0.007, 0.015, n)
    yaw = rng.uniform(-np.pi, np.pi, n)
    width = rng.uniform(0.0017, 0.0034, n)
    side = np.column_stack((np.cos(yaw) * width / 2, np.sin(yaw) * width / 2, np.zeros(n)))
    lane = np.searchsorted(MOW_EDGES, x, side="right") % 2
    bend = np.column_stack((rng.normal(0, 0.38, n), (lane * 2 - 1) * 0.70 + rng.normal(0, 0.40, n), np.ones(n)))
    tips = base + height[:, None] * bend
    # An off-center fold keeps the leaf wide until mid-height, then narrows it at the tip.
    fold = base + (tips - base) * 0.42 + side * 0.94
    fold[:, 1] -= bend[:, 1] * height * 0.17
    verts = np.stack((base - side * 0.75, base + side * 0.75, fold, tips), axis=1).reshape(-1, 3)
    verts = verts.astype('<f4')
    # The mostly upright canopy normals keep fine leaves from becoming black specks at a distance.
    # Tilt roots and tips differently so the central fold catches the light at grass level.
    tilt = np.array([0.63, 0.52, 0.42, 0.16])[None, :]
    angles = yaw[:, None] + np.array([-0.26, 0.26, 0.40, 0.35])
    normals = np.stack((tilt * np.sin(angles), -tilt * np.cos(angles),
                        np.broadcast_to(np.sqrt(1 - tilt ** 2), angles.shape)), axis=2)
    normals = normals.astype('<f4').reshape(-1, 3)
    u, v = uv(verts[:, 0], verts[:, 1], bounds)
    uvs = np.column_stack((u, v)).astype('<f4')
    start = np.arange(n, dtype='<i4')[:, None, None] * 4
    face_indices = np.array([[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]], dtype='<i4')
    faces = (start + face_indices).reshape(-1, 3)
    with (out / f"turf_{label}.msh").open("wb") as f:
        f.write(struct.pack("<4i", len(verts), len(normals), len(uvs), len(faces)))
        for values in (verts, normals, uvs, faces):
            f.write(values.tobytes())
    return n


def surrounding_faces(outer, inner):
    xmin, xmax, ymin, ymax = outer
    x0, x1, y0, y1 = inner
    return [(xmin, x0, ymin, ymax), (x1, xmax, ymin, ymax),
            (x0, x1, ymin, y0), (x0, x1, y1, ymax)]


def build_turf(out):
    source = Image.open(SOURCE).convert("RGB")
    rng = np.random.default_rng(58023)
    marks = divots(rng)
    write_albedo(out, "pitch", PITCH, (4096, 2970), source, marks)
    write_albedo(out, "box", BOX, (3072, 2304), source, marks)
    normals = Image.open(SOURCE.with_name("Grass005_normal.jpg")).convert("RGB")
    write_albedo(out, "spot", SPOT, (2048, 2048), source, marks, normal_source=normals)
    write_surface(out, "pitch", PITCH, surrounding_faces(PITCH, BOX))
    write_surface(out, "box", BOX, surrounding_faces(BOX, SPOT))
    write_surface(out, "spot", SPOT, [SPOT])
    return write_blades(out, rng)
