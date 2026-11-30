"""Build the demo terraces, textured supporters and matchday furniture."""

import struct
from functools import cache

import numpy as np
from make_assets import (
    BOWL,
    HERE,
    OUT,
    RISE,
    ROOF_IN,
    ROOF_Z,
    ROWS,
    TREAD,
    Mesh,
    font,
    ring,
    step_z,
)
from PIL import Image, ImageDraw, ImageFilter

SECTIONS = 18
BASE, NORMALS, ARC = ring(**BOWL, offset=0, corner_segments=40)
CIRCUIT = ARC[-1]
BAY = CIRCUIT / SECTIONS
CELL_W, CELL_H = 128, 256
SEATED = (9, 10, 13, 14)
STANDING = (0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 15)
# From the field each rear-tier supporter covers only a few dozen pixels.
# Preserve crown, chin, shoulders, hip and shoes as the ring count falls.
PROFILES = (
    ((.008, .035, .07, .115, .15, .185, .235, .31, .39, .49, .56, .64, .73, .85, .93, .978, .995), 3),
    ((.008, .045, .115, .16, .23, .36, .53, .64, .79, .94, .995), 2),
    ((.012, .065, .145, .23, .46, .64, .91, .992), 2),
)


def station(distance, offset):
    """Position and local axes at a fixed station around the front of the terrace."""
    d = distance % CIRCUIT
    i = min(np.searchsorted(ARC, d, side='right') - 1, len(BASE) - 2)
    f = (d - ARC[i]) / (ARC[i + 1] - ARC[i])
    n = NORMALS[i] * (1 - f) + NORMALS[i + 1] * f
    n /= np.linalg.norm(n)
    xy = BASE[i] * (1 - f) + BASE[i + 1] * f + n * offset
    tangent = np.array([-n[1], n[0]])
    return xy, tangent, n


def sample_portraits():
    """Pad silhouette edges with adjacent cloth colour to keep mipmapping clean."""
    image = Image.open(HERE / "source" / "supporters.png").convert("RGBA")
    masks = []
    atlas = Image.new("RGB", (16 * CELL_W, 6 * CELL_H))
    for i in range(16):
        row, col = divmod(i, 8)
        l, r = (round(j * image.width / 8) for j in (col, col + 1))
        t, b = ((0, 446), (446, image.height))[row]
        cell = image.crop((l, t, r, b))
        bbox = cell.getchannel('A').point(lambda x: 255 if x >= 130 else 0).getbbox()
        rgba = np.array(cell.crop(bbox).resize((CELL_W, CELL_H), Image.Resampling.LANCZOS))
        mask = rgba[:, :, 3] >= 120
        masks.append((mask, (bbox[2] - bbox[0]) / (bbox[3] - bbox[1])))
        rgb = rgba[:, :, :3].copy()
        for y, line in enumerate(mask):
            inside = np.flatnonzero(line)
            if len(inside):
                for c in range(3):
                    rgb[y, :, c] = np.interp(np.arange(CELL_W), inside, rgb[y, inside, c])
        # Wardrobe variants target only scarlet fabric, preserving skin and other clothing.
        red, green, blue = np.moveaxis(rgb.astype(float) / 255, -1, 0)
        red_cloth = np.clip((red - green - 0.09) * 5, 0, 1) * np.clip((blue - 0.48 * green) * 16, 0, 1)
        for variant, tint in enumerate((None, (0.32, 0.68, 1.0), (0.68, 0.66, 0.64))):
            pixels = rgb.astype(float)
            if tint:
                cloth = (0.68 * red + 0.32 * blue)[..., None] * np.array(tint) * 255
                pixels += (cloth - pixels) * red_cloth[..., None]
            atlas.paste(Image.fromarray(np.uint8(pixels)), (i * CELL_W, variant * CELL_H))
            # The reverse samples the fringe or cap and the side fabric of the coat.
            # Mask the front portrait to avoid showing a face or scarf on the back.
            back = pixels.copy()
            for y in range(CELL_H):
                x = np.flatnonzero(mask[y])
                if not x.size:
                    continue
                sample = min(y, 7) if y < CELL_H * .14 else y
                u = np.linspace(x[0], x[-1], CELL_W)
                if y > CELL_H * .14:
                    u = np.interp(u, (x[0], np.mean(x), x[-1]), (x[0], x[0] * .72 + x[-1] * .28, x[0]))
                back[y] = pixels[sample, u.astype(int)] * .78
            atlas.paste(Image.fromarray(np.uint8(back)), (i * CELL_W, (variant + 3) * CELL_H))
    # Recover the midtones of dark coats under the covered stands with enough
    # local contrast to distinguish scarves and faces after mipmapping.
    atlas = atlas.point([round(255*(i/255)**.89) for i in range(256)] * 3)
    atlas.filter(ImageFilter.UnsharpMask(radius=.9, percent=85, threshold=3)).save(OUT / "match_supporters.png")
    return masks


def intervals(mask, y):
    line = mask[y].copy()
    # Fine holes in coat fabric are texture detail; wider openings separate limbs.
    filled = np.flatnonzero(line)
    if len(filled) == 0:
        return []
    breaks = np.flatnonzero(np.diff(filled) > 5)
    groups = np.split(filled, breaks + 1)
    return [(g[0], g[-1]) for g in groups if len(g) >= 3]


def portrait_mesh(mask, aspect, column, detail=0):
    """Elliptical cross-sections trace heads, shoulders, hands and individual legs."""
    profile, sides = PROFILES[detail]
    samples = np.array(profile) * (CELL_H - 1)
    runs = [intervals(mask, int(y)) for y in samples]
    vertices, coords, faces = [], [], []
    # Each half ring has its own UV seam between the front image and the back fabric.
    @cache
    def cross(y, left, right, rear):
        center = (right + left) / 2
        width = max(1, right - left) / CELL_W * aspect
        radius = min(.097, width * .46)
        angles = np.linspace(0, np.pi, sides + 1) + (np.pi if rear else 0)
        idx = len(vertices)
        for angle in angles:
            px = center + np.cos(angle) * (right - left) * .5
            depth = np.sin(angle) * radius
            vertices.append(((px / CELL_W - .5) * aspect, depth, 1 - y / CELL_H))
            coords.append(((column + np.clip(px / CELL_W, .003, .997)) / 16,
                           ((3 if rear else 0) + np.clip(y / CELL_H, .003, .997)) / 6))
        return idx

    for i, (upper, lower) in enumerate(zip(runs, runs[1:])):
        for a, b in upper:
            for c, d in lower:
                if min(b, d) - max(a, c) < -3:
                    continue
                # At hips or shoulders, subdivide the ring that feeds two separate limbs.
                top = (max(a, c - 4), min(b, d + 4)) if len(lower) > len(upper) else (a, b)
                bot = (max(c, a - 4), min(d, b + 4)) if len(upper) > len(lower) else (c, d)
                for rear in (False, True):
                    hi = cross(samples[i], *top, rear)
                    lo = cross(samples[i + 1], *bot, rear)
                    for k in range(sides):
                        faces.extend(((hi+k, lo+k, lo+k+1), (hi+k, lo+k+1, hi+k+1)))
    return np.array(vertices), np.array(coords, np.float32), np.array(faces, np.int32)[:, ::-1]


def supporters():
    masks = sample_portraits()
    templates = [[portrait_mesh(mask, aspect, i, level) for i, (mask, aspect) in enumerate(masks)]
                 for level in range(len(PROFILES))]
    rng = np.random.default_rng(8724)
    # Stream row chunks to arrays. The geometry shares vertices along the height of
    # the person, allowing the lighting to follow their coat and head contours.
    names = ["match_people", "near_goal_fans_a", "near_goal_fans_b", "near_goal_fans_c"]
    groups = [([], [], []) for _ in names]
    counts = [0] * len(groups)
    count = 0
    for row in range(ROWS):
        people = templates[0 if row < 3 else 1 if row < 10 else 2]
        previous = None
        offset = row * TREAD + .27
        _, _, outer_arc = ring(**BOWL, offset=offset, corner_segments=40)
        for d in np.arange(rng.uniform(.1, .35), outer_arc[-1] - .1, .435):
            base_d = np.interp(d, outer_arc, ARC)
            aisle = abs((base_d + BAY / 2) % BAY - BAY / 2)
            if aisle < .58 or (12 <= row < 16 and aisle < 1.19) or rng.random() < .055:
                continue
            p, t, n = station(base_d, offset + rng.uniform(-.045, .045))
            angle = rng.normal(0, .14)
            across = t * np.cos(angle) + n * np.sin(angle)
            inward = np.array([-across[1], across[0]])
            # From the field the image's right points opposite the path tangent.
            across = -across
            seated = rng.random() < .38
            choices = (SEATED if seated else STANDING)
            person = int(rng.choice([i for i in choices if i != previous]))
            previous = person
            v, uv, f = people[person]
            height = rng.uniform(.82, .97) if seated else rng.uniform(1.08, 1.31)
            shade = rng.random()
            away = BAY * 2 < base_d < BAY * 4
            variant = 1 if away and shade < .85 else (2 if shade < .42 else 0)
            # Transform from portrait space into the row's local tangent frame.
            side = v[:, 0] * height * rng.uniform(.87, 1.05)
            front = v[:, 1] * height
            verts = np.empty(v.shape, np.float32)
            verts[:, :2] = p + side[:, None] * across + front[:, None] * inward
            verts[:, 2] = step_z(row) + height * v[:, 2]
            # Three independent pockets of standing home fans can react to a goal.
            home = p[0] < BOWL["x0"] + 4
            group = 1 + int(rng.integers(3)) if home and not seated and rng.random() < .35 else 0
            vert_rows, uv_rows, face_rows = groups[group]
            vert_rows.append(verts)
            uv_rows.append(uv + np.array([0, variant / 6], np.float32))
            face_rows.append(f + counts[group])
            counts[group] += len(v)
            count += 1
    for name, size, (verts, uvs, faces) in zip(names, counts, groups):
        with open(OUT / f"{name}.msh", "wb") as stream:
            stream.write(struct.pack("4i", size, 0, size, sum(map(len, faces))))
            for chunks in (verts, uvs, faces):
                for chunk in chunks:
                    stream.write(chunk.tobytes())
    return count


class Structure:
    """Colour-atlased mesh for roof steel, aisle fittings and press equipment."""
    colours = [(41,51,58), (86,100,104), (131,143,140), (207,164,73),
               (81,74,69), (31,40,44), (143,45,48), (245,183,54),
               (13,21,28), (80,103,98), (49,112,86), (216,218,202),
               (208,87,34), (62,75,91), (152,106,77), (222,177,144)]

    def __init__(self):
        self.mesh = Mesh()

    def uv(self, c):
        return ((c + .5) / len(self.colours), .5)

    def prism(self, start, end, width, height, colour):
        p, q = np.asarray(start, float), np.asarray(end, float)
        direction = q - p
        axis = direction / np.linalg.norm(direction)
        across = np.cross(axis, (0,0,1) if abs(axis[2]) < .95 else (0,1,0))
        across *= width / (2 * np.linalg.norm(across))
        up = np.cross(across / np.linalg.norm(across), axis) * height / 2
        ends = [np.array([point + s * across + t * up for s,t in ((-1,-1),(1,-1),(1,1),(-1,1))]) for point in (p,q)]
        uv = [self.uv(colour)] * 4
        self.mesh.quad(ends[0], -axis, uv)
        self.mesh.quad(ends[1], axis, uv)
        for k, normal in enumerate((-up, across, up, -across)):
            j = (k + 1) % 4
            self.mesh.quad([ends[0][k],ends[0][j],ends[1][j],ends[1][k]], normal, uv)

    def box(self, center, size, tangent, colour):
        self.mesh.box(center, np.array(size) / 2, np.arctan2(tangent[1], tangent[0]), self.uv(colour))


def banner_atlas():
    img = Image.new("RGB", (1024, 1024))
    draw = ImageDraw.Draw(img)
    labels = ("MADKEEPER", "UW–MADISON", "CS 580", "ROBOTICS", "MADKEEPER", "CS 580", "UW–MADISON", "MADKEEPER")
    for i, label in enumerate(labels):
        y = i * 128
        field = (47,73,99) if i in (3, 7) else (132,35,45)
        ivory, ink = (214,209,185), (36,42,46)
        draw.rectangle((0,y,1023,y+127), fill=field)
        if i in (2,5):
            for x in range(-64,1100,96):
                draw.polygon([(x,y),(x+32,y),(x-18,y+127),(x-50,y+127)],fill=(151,47,54))
        if i == 4:
            for x in range(0,1024,64):
                for row in range(2):
                    if (x//64 + row) % 2 == 0:
                        draw.rectangle((x,y+row*64,x+63,y+row*64+63),fill=ivory)
            draw.rectangle((200,y+12,824,y+117),fill=field)
        for yoff in (5,119):
            draw.rectangle((0,y+yoff,1024,y+yoff+3),fill=ivory)
        draw.text((512,y+66),label, font=font(94), anchor='mm',fill=ivory, stroke_width=1,stroke_fill=ink)
        # Chevron ends remain distinct from text even when a broadcast shot is wide.
        for x, sign in ((52,1),(972,-1)):
            for off in (0,28):
                draw.line([(x+sign*off,y+29),(x+sign*(off+18),y+64),(x+sign*off,y+99)],fill=ivory,width=7)
    img.save(OUT / "match_banners.png")


def architecture():
    frame, light, cloth = Structure(), Mesh(), Mesh()
    Image.fromarray(np.uint8([Structure.colours] * 8)).resize((512,16), Image.Resampling.NEAREST).save(OUT / "match_materials.png")
    banner_atlas()
    for index in range(SECTIONS):
        d = index * BAY
        p, t, n = station(d, 0)
        def at(along, out, z):
            return np.array([*(p + along*t + out*n), z])
        # Concrete aisle, high-visibility tread edges and central handrails.
        for row in range(ROWS):
            z, out = step_z(row), row * TREAD
            frame.box(at(0,out+.24,z+.016), (1.10,.49,.027), t, 4)
            if row:
                frame.box(at(0,out-.016,z-RISE/2), (1.10,.027,RISE), t, 4)
            frame.box(at(0,out+.045,z+.033), (1.03,.041,.012), t, 3)
        for lo, hi in ((0,5), (6,11), (16,21)):
            for row in (lo,hi):
                frame.prism(at(0,row*TREAD+.23,step_z(row)+.02),at(0,row*TREAD+.23,step_z(row)+.56),.036,.036,2)
            frame.prism(at(0,lo*TREAD+.23,step_z(lo)+.56),at(0,hi*TREAD+.23,step_z(hi)+.56),.046,.04,2)
        # Dark access mouths set into the terrace behind the stair landings.
        z, out = step_z(12), 12*TREAD+.1
        frame.box(at(0,out+.08,z+.59),(2.18,.16,1.18),t,8)
        for side in (-1,1):
            frame.box(at(side*1.13,out,z+.64),(.15,.46,1.28),t,2)
        frame.box(at(0,out,z+1.24),(2.4,.55,.14),t,2)
        frame.box(at(0,out-.3,z+1.2),(.33,.05,.15),t,10)

        # A projecting pitched truss at each bay centre. Cross ties follow the whole
        # bowl, including at the turn of the rounded corners.
        for half in (0, .5):
            pos = d + half*BAY
            p, t, n = station(pos, 0)
            a, b = ROOF_IN+.08, ROWS*TREAD-.16
            frame.prism(at(0,b,step_z(21)+.2),at(0,b,ROOF_Z-.12),.15,.17,0)
            frame.prism(at(0,a,ROOF_Z-.23),at(0,b,ROOF_Z-.23),.12,.14,1)
            frame.prism(at(0,a,ROOF_Z-.31),at(0,b,ROOF_Z-1.19),.12,.14,0)
            for j in range(6):
                u, v = j / 6, (j+1) / 6
                frame.prism(at(0,a+(b-a)*u,ROOF_Z-.31-.88*u),at(0,a+(b-a)*v,ROOF_Z-.23),.062,.062,1)
            for off, height, thick in ((a,ROOF_Z-.23,.12),(b,ROOF_Z-.95,.11),(a+2,ROOF_Z-.49,.067)):
                q, _, _ = station(pos+.5*BAY, off)
                frame.prism(at(0,off,height),(*q,height),thick,thick,1)
            # A dark housing and six separately louvered luminous panels; lamp faces
            # aim towards the pitch and down, so the housings read in silhouette.
            frame.box(at(0,a,ROOF_Z-.49),(1.66,.3,.34),t,0)
            for j in range(6):
                u = (j-2.5)*.262
                light.quad([at(u-.107,a-.17,ROOF_Z-.367),at(u+.107,a-.17,ROOF_Z-.367),
                            at(u+.107,a-.10,ROOF_Z-.62),at(u-.107,a-.10,ROOF_Z-.62)],(*-n,-.28))

        # Hand-tied cloth hangs below the crowd sightline; each fold has a different
        # pitch-facing normal and the bottom edge hangs a little lower in the middle.
        p, t, n = station(d + BAY*.48,0)
        width = (4.25,3.0,4.75,3.5)[index % 4]
        style = (3,7)[index % 2] if 2 <= index < 4 else (0,1,2,4,5,6)[index % 6]
        def hem(f, top):
            sag = np.sin(np.pi*f)
            disp = (.08+.045*np.cos(f*31+index))*(1 if top else 1.5)
            return at((f-.5)*width,-disp,1.26-.07*sag if top else .58-.12*sag+.023*np.cos(f*16))
        for j in range(20):
            u,v = j/20,(j+1)/20
            cloth.quad([hem(u,False),hem(v,False),hem(v,True),hem(u,True)],(*-n,0),
                       [(1-u,1-(style+.993)/8),(1-v,1-(style+.993)/8),(1-v,1-(style+.007)/8),(1-u,1-(style+.007)/8)])
        # Low barrier with narrow vertical infill, wrapping in short straight runs
        # to match the actual terrace face at the corners.
        for j in range(10):
            dp = d + BAY*j/10
            xy, _, _ = station(dp, .016)
            q, _, _ = station(dp+BAY/10,.016)
            frame.prism((*xy,1.02),(*xy,1.52),.029,.029,1)
            frame.prism((*xy,1.50),(*q,1.50),.033,.042,2)
            frame.prism((*xy,1.29),(*q,1.29),.022,.025,1)

    press_line(frame)
    frame.mesh.save("match_structure.obj")
    light.save("match_lamps.obj")
    cloth.save("match_flags.obj")


def press_line(frame):
    """Cameras, monopods and seated operators beside the end-line LED boards."""
    for end in (0, 1):
        direction = 1 if end == 0 else -1
        goal = 0 if end == 0 else 73.5
        for i, y in enumerate((-15,-11.7,-8,-5.7,6.0,8.4,12.6,16.2)):
            x = goal - 3.25*direction
            t = np.array([0,1.0])
            # Stool, bent legs and two-tone media tabard on the seated operator.
            frame.box((x-.32*direction,y,.21),(.31,.28,.40),t,8)
            for offset in (-.072,.072):
                frame.prism((x-.25*direction,y+offset,.43),(x-.07*direction,y+offset,.39),.095,.115,13)
                frame.prism((x-.07*direction,y+offset,.4),(x-.09*direction,y+offset,.08),.093,.091,13)
            frame.box((x-.28*direction,y,.63),(.275,.18,.42),t,9 if i % 4 else 12)
            frame.box((x-.27*direction,y,.91),(.139,.15,.166),t,14+i%2)
            frame.box((x-.29*direction,y,.987),(.151,.157,.06),t,8)
            for side in (-1,1):
                frame.prism((x-.24*direction,y+side*.134,.76),(x-.06*direction,y+side*.11,.69),.08,.082,13)
                frame.prism((x-.06*direction,y+side*.11,.69),(x+.012*direction,y+side*.046,.80),.072,.075,13)
            frame.box((x,y,.82),(.141,.095,.104),t,8)
            frame.prism((x+.04*direction,y,.835),(x+.32*direction,y,.835),.08,.08,11)
            frame.prism((x+.25*direction,y,.835),(x+.29*direction,y,.835),.088,.088,8)
            frame.prism((x+.12*direction,y,.78),(x+.15*direction,y,.03),.025,.025,0)


def stadium():
    count = supporters()
    architecture()
    return count


if __name__ == "__main__":
    print(f"Generated match stadium with {stadium()} supporters")
