"""Generates textures, meshes and net_rope.xml for the scene. Run: uv run --with pillow scene/make_assets.py"""

import pathlib
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).parent
OUT = HERE / "assets"
FONT = pathlib.Path(mujoco.__file__).parent / "studio" / "assets" / "AtkinsonHyperlegibleNext[wght].ttf"

# Real pitch x 0.7. x = 0 is the back edge of our goal line, the far goal line is at x = LENGTH.
LENGTH, HALF_WIDTH = 73.5, 23.8
LINE = 0.042
STRIPES = 19

# Stadium bowl: rounded rectangle around the pitch, rows stepping up and back from a front wall.
BOWL = dict(x0=-4.6, x1=LENGTH + 4.6, y0=-28.2, y1=28.2, r=6.0)
ROWS, TREAD, RISE, FRONT_Z = 22, 0.5, 0.36, 1.0
ROOF_Z, ROOF_IN = 11.6, 4.0
BOARDS = dict(x0=-3.0, x1=LENGTH + 3.0, y0=-26.6, y1=26.6, r=3.0)
BOARD_H, AD_LEN = 0.63, 20.16
CROWD_TILE_U, CROWD_TILE_ROWS = 51.2, 40


def rng():
    return np.random.default_rng(580)


def save_png(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(OUT / name)


def smooth_noise(r, h, w, cell):
    small = r.random((h // cell + 2, w // cell + 2))
    img = Image.fromarray((small * 255).astype(np.uint8)).resize((w + 2 * cell, h + 2 * cell), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32)[cell : cell + h, cell : cell + w] / 255.0


def font(size):
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_name("Bold")
    return f


# ---------------------------------------------------------------- textures


def grass():
    r, n = rng(), 1024
    stripe = (np.arange(n) / n < 0.5)[None, :].repeat(n, 0).astype(np.float32)
    light, dark = np.array([92, 158, 70], np.float32), np.array([64, 126, 52], np.float32)
    col = stripe[..., None] * light + (1 - stripe[..., None]) * dark
    shade = 1 + 0.10 * (smooth_noise(r, n, n, 3) - 0.5) + 0.08 * (smooth_noise(r, n, n, 24) - 0.5) \
        + 0.10 * (smooth_noise(r, n, n, 160) - 0.5)
    save_png("grass.png", col * shade[..., None])


def ball():
    # Truncated icosahedron: a direction belongs to the face whose plane the ray from the centre hits first.
    phi = (1 + 5**0.5) / 2
    ico = np.array([np.roll(v, k) for v in [(0, a, b * phi) for a in (-1, 1) for b in (-1, 1)] for k in range(3)], float)
    pent = ico / np.linalg.norm(ico, axis=1, keepdims=True)
    faces = [(i, j, k) for i in range(12) for j in range(i + 1, 12) for k in range(j + 1, 12)
             if all(np.dot(pent[a], pent[b]) > 0.4 for a, b in ((i, j), (j, k), (i, k)))]
    hexa = np.array([pent[list(f)].sum(0) for f in faces])
    hexa /= np.linalg.norm(hexa, axis=1, keepdims=True)
    verts = np.array([(2 * pent[a] + pent[b]) / 3 for a in range(12) for b in range(12)
                      if a != b and np.dot(pent[a], pent[b]) > 0.4])
    normals = np.vstack([pent, hexa])
    heights = (verts @ normals.T).max(0)
    n = 512
    t = (np.arange(n) + 0.5) / n * 2 - 1
    sc, tc = np.meshgrid(t, t)
    one = np.ones_like(sc)
    # OpenGL cube-map face order and orientation: +x, -x, +y, -y, +z, -z.
    dirs = [(one, -tc, -sc), (-one, -tc, sc), (sc, one, tc), (sc, -one, -tc), (sc, -tc, one), (-sc, -tc, -one)]
    for name, (x, y, z) in zip(["px", "nx", "py", "ny", "pz", "nz"], dirs):
        d = np.stack([x, y, z], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        score = (d @ normals.T) / heights
        order = np.sort(score, -1)
        col = np.where((score.argmax(-1) < 12)[..., None], np.array([22, 22, 26]), np.array([246, 246, 242]))
        col = np.where(((order[..., -1] - order[..., -2]) < 0.012)[..., None], np.array([120, 120, 120]), col)
        save_png(f"ball_{name}.png", col)


def boards():
    h, seg = 128, 1024
    ads = [("MADKEEPER", (197, 5, 12), (255, 255, 255)),
           ("CS 580 · INTELLIGENT ROBOTICS", (18, 24, 44), (255, 255, 255)),
           ("UW–MADISON", (255, 255, 255), (197, 5, 12)),
           ("POWERED BY MUJOCO", (10, 10, 10), (120, 210, 255))]
    strip = Image.new("RGB", (seg * len(ads), h))
    draw = ImageDraw.Draw(strip)
    for i, (text, bg, fg) in enumerate(ads):
        draw.rectangle([i * seg, 0, (i + 1) * seg - 1, h - 1], fill=bg)
        size = 84
        while draw.textlength(text, font=font(size)) > seg * 0.88:
            size -= 4
        draw.text((i * seg + seg / 2, h / 2), text, font=font(size), fill=fg, anchor="mm")
    strip.save(OUT / "boards.png")


def scoreboard():
    w, h = 1600, 480
    img = Image.new("RGB", (w, h), (8, 10, 16))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 120], fill=(197, 5, 12))
    draw.text((w / 2, 60), "MADKEEPER", font=font(92), fill=(255, 255, 255), anchor="mm")
    draw.text((w * 0.25, 250), "G1", font=font(120), fill=(255, 255, 255), anchor="mm")
    draw.text((w * 0.5, 250), "0 – 0", font=font(150), fill=(255, 214, 90), anchor="mm")
    draw.text((w * 0.75, 250), "BALL", font=font(120), fill=(255, 255, 255), anchor="mm")
    draw.text((w / 2, 410), "PENALTY  ·  CS 580 INTELLIGENT ROBOTICS", font=font(54), fill=(140, 200, 255), anchor="mm")
    img.save(OUT / "scoreboard.png")


SHIRTS = np.array([[175, 20, 24], [175, 20, 24], [175, 20, 24], [205, 205, 205], [32, 34, 42], [32, 34, 42],
                   [58, 62, 74], [40, 60, 110], [120, 110, 95], [150, 40, 50], [90, 30, 34], [190, 160, 70]], float)


def crowd():
    # One texture row per stand step, CROWD_TILE_ROWS steps per tile; heads near the top of each row.
    r, w, h = rng(), 2048, 1024
    row_h = h // CROWD_TILE_ROWS
    img = np.zeros((h, w, 3), np.float32) + np.array([24, 25, 30])
    for row in range(CROWD_TILE_ROWS):
        y0 = row * row_h
        img[y0 + row_h - 4 : y0 + row_h] = [44, 46, 54]
        x = int(r.integers(0, 6))
        while x < w - 18:
            pw = int(r.integers(12, 18))
            if r.random() < 0.1:
                img[y0 + 10 : y0 + row_h - 4, x + 2 : x + pw - 2] = [52, 56, 66]
            else:
                shirt = SHIRTS[r.integers(len(SHIRTS))] * r.uniform(0.75, 1.1)
                skin = np.array([215, 170, 135]) * r.uniform(0.4, 1.0)
                top, cx = y0 + int(r.integers(0, 4)), x + pw // 2
                img[top + 8 : y0 + row_h - 4, x + 1 : x + pw - 1] = shirt
                img[top + 8 : y0 + row_h - 4, x + 1 : x + 3] = shirt * 0.7
                img[top + 1 : top + 8, cx - 3 : cx + 3] = skin
                img[top : top + 3, cx - 3 : cx + 3] = np.array([30, 24, 20]) * r.uniform(0.6, 2.2)
            x += pw + int(r.integers(0, 3))
    save_png("crowd.png", img)


def seats():
    # Same layout as crowd.png, but empty seats: the 3D crowd stands on these.
    r, w, h = rng(), 2048, 1024
    row_h = h // CROWD_TILE_ROWS
    img = np.zeros((h, w, 3), np.float32) + np.array([50, 52, 58])
    for row in range(CROWD_TILE_ROWS):
        y0 = row * row_h
        img[y0 + row_h - 6 : y0 + row_h] = [70, 72, 78]
        for x in range(2, w - 14, 16):
            img[y0 + 6 : y0 + row_h - 8, x : x + 12] = np.array([150, 18, 24]) * r.uniform(0.85, 1.0)
            img[y0 + 6 : y0 + 9, x : x + 12] *= 1.25
    save_png("seats.png", img)


# ---------------------------------------------------------------- mesh helpers


class Mesh:
    """Triangles with per-corner normals and texture coordinates, written as one OBJ (one draw call)."""

    def __init__(self):
        self.v, self.vt, self.vn, self.f = [], [], [], []

    def quad(self, corners, normal, uvs=((0, 0), (1, 0), (1, 1), (0, 1))):
        corners = [np.asarray(c, float) for c in corners]
        normal = np.asarray(normal, float)
        if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal) < 0:
            corners, uvs = corners[::-1], list(uvs)[::-1]
        b = len(self.v)
        self.v += corners
        self.vt += list(uvs)
        self.vn.append(normal / np.linalg.norm(normal))
        n = len(self.vn)
        self.f += [(b + 1, b + 2, b + 3, n), (b + 1, b + 3, b + 4, n)]

    def box(self, center, half, yaw=0.0, uv=(0, 0)):
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        for axis in range(3):
            for sign in (-1, 1):
                u, w = [a for a in range(3) if a != axis]
                corners = []
                for du, dw in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.zeros(3)
                    p[axis], p[u], p[w] = sign, du, dw
                    corners.append(rot @ (p * half) + center)
                normal = np.zeros(3)
                normal[axis] = sign
                self.quad(corners, rot @ normal, [uv] * 4)

    def segment(self, p0, p1, r):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        half = np.abs(p1 - p0) / 2
        half[half == 0] = r
        self.box((p0 + p1) / 2, half)

    def save(self, name):
        with open(OUT / name, "w") as f:
            f.writelines(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in self.v)
            f.writelines(f"vt {a:.4f} {b:.4f}\n" for a, b in self.vt)
            f.writelines(f"vn {a:.3f} {b:.3f} {c:.3f}\n" for a, b, c in self.vn)
            f.writelines(f"f {a}/{a}/{n} {b}/{b}/{n} {c}/{c}/{n}\n" for a, b, c, n in self.f)


def ring(x0, x1, y0, y1, r, offset, corner_segments=12):
    """Closed rounded rectangle pushed outward by offset: points, outward normals, arc length (same samples for any offset)."""
    centers = [(x1 - r, y0 + r), (x1 - r, y1 - r), (x0 + r, y1 - r), (x0 + r, y0 + r)]
    pts, nrm = [], []
    for k, (cx, cy) in enumerate(centers):
        for a in np.linspace(-np.pi / 2 + k * np.pi / 2, k * np.pi / 2, corner_segments + 1):
            n = np.array([np.cos(a), np.sin(a)])
            pts.append(np.array([cx, cy]) + (r + offset) * n)
            nrm.append(n)
    pts.append(pts[0])
    nrm.append(nrm[0])
    pts, nrm = np.array(pts), np.array(nrm)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return pts, nrm, s


def wall(mesh, ring_args, offset, z0, z1, facing, v=(0, 1), u_scale=None):
    """Vertical band along the ring at one offset; facing = -1 faces the pitch, +1 faces outward."""
    pts, nrm, s = ring(**ring_args, offset=offset)
    for i in range(len(pts) - 1):
        u0, u1 = (s[i] / u_scale, s[i + 1] / u_scale) if u_scale else (0, 0)
        corners = [(*pts[i], z0), (*pts[i + 1], z0), (*pts[i + 1], z1), (*pts[i], z1)]
        mesh.quad(corners, (*(facing * (nrm[i] + nrm[i + 1]) / 2), 0), [(u0, v[0]), (u1, v[0]), (u1, v[1]), (u0, v[1])])


def flat(mesh, ring_args, off0, off1, z, up=True, uv=None):
    """Horizontal band between two offsets at height z."""
    a, _, s = ring(**ring_args, offset=off0)
    b, _, _ = ring(**ring_args, offset=off1)
    for i in range(len(a) - 1):
        corners = [(*a[i], z), (*a[i + 1], z), (*b[i + 1], z), (*b[i], z)]
        uvs = uv(s[i], s[i + 1]) if uv else [(0, 0)] * 4
        mesh.quad(corners, (0, 0, 1 if up else -1), uvs)


# ---------------------------------------------------------------- meshes


def lines():
    m, z, hz = Mesh(), 0.0012, 0.001

    def strip(x, y, sx, sy):
        m.box(np.array([x, y, z]), np.array([sx, sy, hz]))

    def arc(cx, cy, radius, start, step, count, half_len):
        for k in range(count):
            a = np.radians(start + k * step)
            m.box(np.array([cx + radius * np.cos(a), cy + radius * np.sin(a), z]), np.array([LINE, half_len, hz]), a)

    def spot(cx, cy):
        for k in range(4):
            m.box(np.array([cx, cy, z]), np.array([0.075, 0.075, hz]), k * np.pi / 8)

    mid = LENGTH / 2
    strip(mid, -HALF_WIDTH + LINE, mid, LINE)
    strip(mid, HALF_WIDTH - LINE, mid, LINE)
    strip(mid, 0, LINE, HALF_WIDTH)
    arc(mid, 0, 6.405, 0, 5, 72, 0.29)
    spot(mid, 0)
    for end, sign in ((0.0, 1), (LENGTH, -1)):
        x = lambda d: end + sign * d
        strip(x(LINE), 0, LINE, HALF_WIDTH)
        for depth, half in ((3.85, 6.412), (11.55, 14.112)):
            strip(x(depth / 2), -half + LINE, depth / 2, LINE)
            strip(x(depth / 2), half - LINE, depth / 2, LINE)
            strip(x(depth - LINE), 0, LINE, half)
        spot(x(7.7), 0)
        arc(x(7.7), 0, 6.405, -53.05 if sign > 0 else 126.95, 5.05, 22, 0.29)
        for cy, start in ((-HALF_WIDTH, 0 if sign > 0 else 90), (HALF_WIDTH, -90 if sign > 0 else 180)):
            arc(end, cy, 0.7, start, 15, 7, 0.1)
    m.save("lines.obj")


def net():
    # Static box net for development: posts at y = +-2.604, x = 0.042; back at x = -1.4; roof at z = 1.75.
    m, r = Mesh(), 0.0035
    y0, front, back, top = -2.604, 0.042, -1.4, 1.75
    for k in range(44):
        y = y0 + k * 0.12112
        m.segment((back, y, 0), (back, y, top), r)
        m.segment((front, y, top), (back, y, top), r)
    for k in range(1, 15):
        m.segment((back, -y0, 0.125 * k), (back, y0, 0.125 * k), r)
    for k in range(12):
        x = -0.078 - 0.12 * k
        m.segment((x, y0, top), (x, -y0, top), r)
        for y in (y0, -y0):
            m.segment((x, y, 0), (x, y, top), r)
            m.segment((front, y, 0.125 * (k + 1)), (back, y, 0.125 * (k + 1)), r)
    for k in range(13, 15):
        for y in (y0, -y0):
            m.segment((front, y, 0.125 * k), (back, y, 0.125 * k), r)
    m.save("net.obj")


def step_z(row):
    return FRONT_Z + row * RISE


def stands():
    # Seating: one tread and one riser per row; texture v advances one crowd row per step.
    seat = Mesh()
    for row in range(ROWS):
        v0, v1 = 1 - row / CROWD_TILE_ROWS, 1 - (row + 1) / CROWD_TILE_ROWS
        vm = v0 - 0.6 / CROWD_TILE_ROWS
        flat(seat, BOWL, row * TREAD, (row + 1) * TREAD, step_z(row),
             uv=lambda s0, s1, vm=vm, v1=v1: [(s0 / CROWD_TILE_U, v1), (s1 / CROWD_TILE_U, v1),
                                               (s1 / CROWD_TILE_U, vm), (s0 / CROWD_TILE_U, vm)])
        if row + 1 < ROWS:
            wall(seat, BOWL, (row + 1) * TREAD, step_z(row), step_z(row + 1), -1, v=(vm, v0), u_scale=CROWD_TILE_U)
    seat.save("stands.obj")

    concrete = Mesh()
    wall(concrete, BOWL, 0, 0, FRONT_Z, -1)
    back = ROWS * TREAD
    wall(concrete, BOWL, back, step_z(ROWS - 1), ROOF_Z, -1)
    wall(concrete, BOARDS, 0.06, 0, BOARD_H, 1)
    flat(concrete, BOARDS, 0, 0.06, BOARD_H)
    concrete.save("concrete.obj")

    roof = Mesh()
    flat(roof, BOWL, ROOF_IN, back + 0.4, ROOF_Z, up=False)
    flat(roof, BOWL, ROOF_IN, back + 0.4, ROOF_Z + 0.35)
    wall(roof, BOWL, ROOF_IN, ROOF_Z, ROOF_Z + 0.35, -1)
    wall(roof, BOWL, back + 0.4, 0, ROOF_Z + 0.35, 1)
    roof.save("roof.obj")

    lights = Mesh()
    flat(lights, BOWL, ROOF_IN + 0.1, ROOF_IN + 0.5, ROOF_Z - 0.02, up=False)
    lights.save("roof_lights.obj")

    ads = Mesh()
    wall(ads, BOARDS, 0, 0, BOARD_H, -1, v=(0, 1), u_scale=-AD_LEN)
    ads.save("boards.obj")

    screen = Mesh()
    screen.quad([(0, -4.2, -1.26), (0, 4.2, -1.26), (0, 4.2, 1.26), (0, -4.2, 1.26)], (1, 0, 0),
                [(0, 0), (1, 0), (1, 1), (0, 1)])
    screen.save("screen.obj")


# ---------------------------------------------------------------- rope net


def rope_net(cell_width=0.11, bulge=0.16):
    """Build a continuous hexagonal net. Adjacent panels share their edge knots."""
    # The mouth sits just behind the goal frame, where the lacing wraps the posts.
    front, back, top, floor, half_y = 0.006, -1.42, 1.747, 0.015, 2.604
    row_pitch = cell_width * np.sqrt(3) / 2
    ys = np.linspace(-half_y, half_y, round(4 * half_y / cell_width) + 1)
    xs = np.linspace(front, back, round((front - back) / row_pitch) + 1)
    zs = np.linspace(floor, top, round((top - floor) / row_pitch) + 1)
    pts, index, edges, triangles, pinned = [], {}, set(), [], set()

    def panel(grid, outward, pocket):
        grid = np.asarray(grid)
        h, w = grid.shape[:2]
        ids = np.empty((h, w), int)
        for i in range(h):
            for j in range(w):
                p = grid[i, j]
                key = tuple(p.round(5))
                if key not in index:
                    index[key] = len(pts)
                    u, v = j / (w - 1), i / (h - 1)
                    dx = (front - p[0]) / (front - back)
                    # A tension cable spanning the rear posts hangs a little at midspan.
                    cable_sag = -0.055 * dx * (1 - (p[1] / half_y) ** 2) * (p[2] - floor) / (top - floor)
                    pos = p + [0, 0, cable_sag]
                    if 0 < i < h - 1 and 0 < j < w - 1:
                        # Stagger alternate courses by a third of a row to form six-sided cells.
                        sign = 1 if (i + j) % 2 == 0 else -1
                        pos += sign * (grid[1, j] - grid[0, j]) / 6
                        slack = np.sin(np.pi * u) * np.sin(np.pi * v)
                        pos += outward * pocket * slack
                    elif p[0] == front or p[2] == floor or pos[2] >= top - 0.11:
                        # Bind the roof, ground frame and goalmouth. The rear vertical
                        # seams can travel with a shot into either side of the net.
                        pinned.add(len(pts))
                    pts.append(pos)
                ids[i, j] = index[key]
        for i in range(h):
            for j in range(w):
                if j + 1 < w:
                    edges.add(tuple(sorted((ids[i, j], ids[i, j + 1]))))
                if i + 1 < h and ((i + j) % 2 == 0 or j in (0, w - 1)):
                    edges.add(tuple(sorted((ids[i, j], ids[i + 1, j]))))
                if i + 1 < h and j + 1 < w:
                    # A ball wider than the aperture spans each cell. Its contact surface
                    # follows the same moving knots and has no additional spring forces.
                    a, b = ids[i, j], ids[i, j + 1]
                    c, d = ids[i + 1, j], ids[i + 1, j + 1]
                    if np.dot(np.cross(grid[i, j + 1] - grid[i, j], grid[i + 1, j] - grid[i, j]), outward) < 0:
                        triangles.extend(((a, c, b), (b, c, d)))
                    else:
                        triangles.extend(((a, b, c), (b, d, c)))

    panel([[(back, y, z) for y in ys] for z in zs], np.array([-1, 0, 0]), bulge)
    panel([[(x, y, top) for y in ys] for x in xs], np.array([0, 0, -1]), 0.035)
    for side in (-1, 1):
        panel([[(x, side * half_y, z) for x in xs] for z in zs], np.array([0, side, 0]), 0.07)
    return np.array(pts), sorted(edges), triangles, pinned


def rope_skin(pts, edges, pinned, radius=0.0028):
    """Rounded nylon cord with heavier bound hems and small whipped junctions."""
    verts, faces, uvs = [], [], []
    circumference = np.arange(6) / 6
    at_knot = [[] for _ in pts]
    angle = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ring_x, ring_y = np.cos(angle)[:, None], np.sin(angle)[:, None]

    def join_rings(start, end):
        for k in range(6):
            nxt = (k + 1) % 6
            faces.extend(((start+k, start+nxt, end+nxt), (start+k, end+nxt, end+k)))

    for i, j in edges:
        d = pts[j] - pts[i]
        d /= np.linalg.norm(d)
        a = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        thickness = radius * (2.15 if i in pinned and j in pinned else 1.0)
        offsets = thickness * (ring_x * a + ring_y * b)
        base = len(verts)
        for knot, axial in ((i, 0), (j, 1)):
            uvs.extend((u, axial) for u in circumference)
            at_knot[knot].extend(range(len(verts), len(verts) + 6))
            verts.extend(pts[knot] + offsets)
        join_rings(base, base + 6)

    # Compact splices fill the gaps where three differently angled tube ends meet.
    # A tapered two-ring whipping reads cleanly from the camera behind the net.
    for knot, p in enumerate(pts):
        if knot in pinned:
            continue
        tangent = np.array([0, 0, 1]) if p[2] < 1.62 else np.array([1, 0, 0])
        a = np.array([0, 1, 0])
        b = np.cross(tangent, a)
        base = len(verts)
        for along, size in ((-1.75, 0.65), (-0.8, 1.65), (0.8, 1.65), (1.75, 0.65)):
            verts.extend(p + radius * (along * tangent + size * (ring_x * a + ring_y * b)))
            uvs.extend((u, along / 3.5 + 0.5) for u in circumference)
        at_knot[knot].extend(range(base, base + 24))
        for start in range(base, base + 18, 6):
            join_rings(start, start + 6)
        for k in range(1, 5):
            faces.extend(((base, base+k+1, base+k), (base+18, base+18+k, base+19+k)))

    bones = [("world", [v for k in sorted(pinned) for v in at_knot[k]], np.zeros(3))]
    bones += [(f"rope_net_{k}", at_knot[k], pts[k]) for k in range(len(pts)) if k not in pinned]
    return np.array(verts), np.array(faces), np.array(uvs), bones


def skin_xml(verts, faces, uvs, bones):
    # Written inline: MuJoCo 4.0.1 resolves skin file paths inconsistently between loaders.
    fmt = lambda a: " ".join(f"{v:.4f}".rstrip("0").rstrip(".") for v in np.ravel(a))
    bone_xml = "\n".join(f'      <bone body="{name}" bindpos="{fmt(pos)}" bindquat="1 0 0 0" vertid="{" ".join(map(str, ids))}" '
                         f'vertweight="{" ".join(["1"] * len(ids))}"/>' for name, ids, pos in bones)
    return (f'    <skin name="rope_net" material="match_cord" vertex="{fmt(verts)}"\n          texcoord="{fmt(uvs)}"\n          face="{" ".join(map(str, np.ravel(faces)))}">\n'
            f"{bone_xml}\n    </skin>")


def net_hardware():
    """Rear stanchions, ground frame, tension cords, and the lacing around the goalmouth."""
    pieces = []

    def cord(a, b, radius, material):
        ends = " ".join(f"{x:.4f}" for p in (a, b) for x in p)
        pieces.append(f'      <geom class="visual" type="capsule" fromto="{ends}" size="{radius}" material="{material}"/>')

    for sign in (-1, 1):
        y = sign * 2.604
        mast_y = sign * 2.83
        cord((-1.83, mast_y, 0.03), (-1.86, mast_y, 1.90), 0.017, "net_stanchion")
        cord((-1.83, mast_y, 0.065), (-1.845, mast_y, 0.93), 0.032, "net_padding")
        cord((-1.86, mast_y, 1.88), (-1.42, y, 1.747), 0.005, "match_cord")
        cord((0.01, y, 0.014), (-1.42, y, 0.014), 0.011, "frame")
        # Wraps lie over the paint and meet the load-bearing hem behind each post.
        for z in np.linspace(0.11, 1.69, 11):
            pieces.append(f'      <geom class="visual" type="cylinder" pos="0.042 {y:.4f} {z:.4f}" size="0.043 0.0035" material="match_cord"/>')
    for y in np.linspace(-2.52, 2.52, 29):
        pieces.append(f'      <geom class="visual" type="cylinder" pos="0.042 {y:.4f} 1.75" euler="90 0 0" size="0.043 0.0035" material="match_cord"/>')
    cord((-1.42, -2.604, 0.014), (-1.42, 2.604, 0.014), 0.011, "frame")
    return "\n".join(pieces)


def net_rope_xml(drag_size=0.18, mass=4.125, bulge=0.16, back=-1.64, backstop='0.012 6'):
    """Knot bodies on sliding joints, joined by a 1D flex of springy rope segments. Each knot gets the inertia of a
    drag_size box, so MuJoCo's air model gives it the drag of a patch of net (rotation is locked, so nothing else changes)."""
    pts, edges, triangles, pinned = rope_net(bulge=bulge)
    skin = skin_xml(*rope_skin(pts, edges, pinned))
    hardware = net_hardware()
    pinned = set(pinned)
    m = mass / len(pts)
    inertia = 2 * m * (drag_size / 2) ** 2 / 3
    knots = "\n".join(f'      <body name="rope_net_{k}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}"><inertial pos="0 0 0" mass="{m:.6f}" '
                       f'diaginertia="{inertia:.3e} {inertia:.3e} {inertia:.3e}"/><joint axis="1 0 0"/><joint axis="0 1 0"/>'
                       f'<joint axis="0 0 1"/></body>' for k, p in enumerate(pts) if k not in pinned)
    bodies = " ".join("world" if k in pinned else f"rope_net_{k}" for k in range(len(pts)))
    vertex = " ".join(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" if k in pinned else "0 0 0" for k, p in enumerate(pts))
    element = " ".join(f"{a} {b}" for a, b in edges)
    xml = f"""<mujoco>
  <!-- Generated by make_assets.py. Rope net (demo): knot bodies on sliding joints with aerodynamic drag, joined by springy hexagonal cords.
       The second flex distributes ball contact over the same knots. Both are in hidden group 3;
       the skinned mesh draws the cord and splices. A damped rear stop limits extreme extension. -->
  <asset>
    <material name="match_cord" rgba="0.93 0.945 0.92 1" roughness="0.72" specular="0.2"/>
    <material name="net_stanchion" rgba="0.24 0.28 0.30 1" metallic="0.65" roughness="0.42"/>
    <material name="net_padding" rgba="0.08 0.15 0.18 1" roughness="0.85"/>
  </asset>
  <default>
    <default class="knot">
      <joint type="slide"/>
    </default>
  </default>
  <deformable>
    <flex name="rope_net" dim="1" radius="0.004" group="3" material="net" body="{bodies}" vertex="{vertex}" element="{element}">
      <edge stiffness="50" damping="0.06"/>
      <contact contype="0" conaffinity="0" selfcollide="none"/>
    </flex>
    <flex name="net_contact" dim="2" radius="0.006" group="3" body="{bodies}" vertex="{vertex}" element="{' '.join(str(k) for tri in triangles for k in tri)}">
      <edge damping="0.008"/>
      <contact contype="0" conaffinity="2" priority="2" condim="3" friction="0.4 0.002 0.001" selfcollide="none"
               solref="0.006 3" solimp="0.03 0.35 0.08"/>
    </flex>
{skin}
  </deformable>
  <worldbody>
    <frame name="net_rope" childclass="knot">
{knots}
{hardware}
      <geom class="catcher" name="net_back" solref="{backstop}" euler="0 8 0" pos="{back - 0.5:.2f} 0 1.0" size="0.5 2.9 1.1"/>
      <geom class="catcher" name="net_roof" solref="{backstop}" pos="-1.04 0 2.08" size="1.04 3.0 0.03"/>
      <geom class="catcher" name="net_left" solref="{backstop}" pos="-1.04 -2.80 1.0" size="1.04 0.05 1.1"/>
      <geom class="catcher" name="net_right" solref="{backstop}" pos="-1.04 2.80 1.0" size="1.04 0.05 1.1"/>
    </frame>
  </worldbody>
</mujoco>
"""
    # Studio may be watching this file while the asset build runs. Replace it
    # only once all of the inline skin and bone data has reached disk.
    with TemporaryDirectory(dir=HERE) as temporary_dir:
        output = pathlib.Path(temporary_dir) / "net_rope.xml"
        output.write_text(xml)
        output.replace(HERE / output.name)
    return len(pts), len(edges), len(pinned)


if __name__ == "__main__":
    from demo_turf import build_turf
    from match_graphics import match_graphics
    from match_stadium import stadium

    OUT.mkdir(exist_ok=True)
    for make in (grass, ball, boards, scoreboard, crowd, seats, lines, net, stands):
        make()
    match_graphics(OUT, font)
    n = stadium()
    blades = build_turf(OUT)
    knots, ropes, pins = net_rope_xml()
    print(f"assets written to {OUT}: {n} spectators, {blades} grass blades, rope net with {knots} knots and {ropes} ropes")
