"""Original match ball graphics, electronic ribbon and stadium screen."""

import numpy as np
from PIL import Image, ImageDraw


def match_graphics(out, font):
    # Each quarter of the ribbon spans one five-metre LED panel.
    width, height = 1024, 128
    ads = [
        ("MADKEEPER", "FINAL PROJECT", "#a51533", "#fff3ed"),
        ("CS 580", "INTELLIGENT ROBOTICS", "#132339", "#ffeed7"),
        ("WISCONSIN", "UW–MADISON", "#f3eee5", "#98172f"),
        ("MADKEEPER", "GOALKEEPING DEMO", "#172138", "#fff1d8"),
    ]
    ribbon = Image.new("RGB", (4 * width, height))
    draw = ImageDraw.Draw(ribbon)
    for i, (name, caption, ground, ink) in enumerate(ads):
        x = width * i
        draw.rectangle((x, 0, x + width, height), fill=ground)
        for j in range(3):
            dx = x + 24 + 20 * j
            draw.polygon([(dx, 88), (dx + 14, 88), (dx + 47, 38), (dx + 33, 38)], fill=ink)
        draw.text((x + 128, 60), name, font=font(67), anchor="lm", fill=ink)
        draw.text((x + width - 34, 66), caption, font=font(26), anchor="rm", fill=ink)
    pixels = np.array(ribbon)
    pixels[::4] = (pixels[::4].astype(float) * 0.80).astype(np.uint8)
    Image.fromarray(pixels).save(out / "match_boards.png")

    # The stadium screen identifies the project and course.
    screen = Image.new("RGB", (1200, 360), "#12202c")
    draw = ImageDraw.Draw(screen)
    draw.rectangle((0, 0, 1200, 7), fill="#eb4257")
    draw.text((70, 58), "UW–MADISON", font=font(41), anchor="lm", fill="#f6f5e8")
    draw.text((1128, 58), "CS 580", font=font(38), anchor="rm", fill="#f6f5e8")
    draw.rectangle((68, 98, 1132, 100), fill="#55656e")
    draw.text((600, 190), "MADKEEPER", font=font(126), anchor="mm", fill="#f7f5e8")
    draw.text((600, 293), "INTELLIGENT ROBOTICS  /  FINAL PROJECT", font=font(37), anchor="mm", fill="#c3d2ce")
    screen.save(out / "match_screen.png")

    # Use twelve inked five-sided panels, with a scarlet speed mark on each shoulder.
    # Work in each panel's tangent plane so the ink crosses cube faces freely.
    phi = (1 + np.sqrt(5)) / 2
    poles = np.array([np.roll((0, a, b * phi), axis) for a in (-1, 1) for b in (-1, 1) for axis in range(3)])
    poles /= np.linalg.norm(poles, axis=1, keepdims=True)
    tangent = np.cross(poles, [0, 0, 1])
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    bitangent = np.cross(poles, tangent)
    n = 384
    t = (np.arange(n) + 0.5) * 2 / n - 1
    s, v = np.meshgrid(t, t)
    one = np.ones_like(s)
    faces = ((one, -v, -s), (-one, -v, s), (s, one, v), (s, -one, -v), (s, -v, one), (-s, -v, -one))
    cube = Image.new("RGB", (3 * n, 2 * n))
    for i, face in enumerate(faces):
        ray = np.stack(face, -1)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        dots = ray @ poles.T
        panel = dots.argmax(-1)
        cos_radius = dots.max(-1)
        radius = np.arccos(cos_radius)
        angle = np.arctan2((ray * bitangent[panel]).sum(-1), (ray * tangent[panel]).sum(-1))
        sector = (angle + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5
        edge = np.tan(radius) * np.cos(sector) - 0.269
        colors = np.empty((n, n, 3))
        colors[:] = (242, 243, 237)
        colors[edge < 0] = (24, 35, 49)
        # Taper the outer graphic to a sharp tip as it leaves each corner.
        flank = (sector + np.pi / 5) * 5 / (2 * np.pi)
        accent = (edge > 0.014) & (edge < 0.018 + 0.11 * flank**3)
        colors[accent] = (227, 69, 45)
        panel_groove = np.clip(abs(edge) / 0.012, 0, 1)
        colors *= (0.70 + 0.30 * panel_groove)[..., None]
        # Bonded channel at each panel edge and fine polyurethane dimples.
        second = np.partition(dots, -2, axis=-1)[..., -2]
        colors *= (0.77 + 0.23 * np.clip((cos_radius - second) / 0.013, 0, 1))[..., None]
        emboss = np.sin(172 * angle) * np.cos(215 * radius)
        colors *= (0.99 + 0.01 * emboss)[..., None]
        cube.paste(Image.fromarray(colors.astype(np.uint8)), (i % 3 * n, i // 3 * n))
    cube.save(out / "match_ball.png")
