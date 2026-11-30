"""Render a single MadKeeper shot and two synchronized replays using Studio's Filament renderer."""

import argparse
import ctypes
import math
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from make_assets import font
from mujoco import mjrf
from mujoco.rendering.filament.model_scene import ModelScene
from mujoco.rendering.filament.renderer import Renderer, View
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FPS = 30
KICK = 3.6
# Camera, first simulation time, screen duration, playback rate.
CUTS = (
    ("corner", 0.0, 1.5, 1.0),
    ("turf_cam", 1.5, 1.5, 1.0),
    ("main_gantry", 3.0, 1.5, 1.0),
    ("near_goal_crowd", 4.5, 1.2, 1.0),
    ("goal_iso", 3.46, 2.7, 0.32),
    ("net_cam", 3.85, 2.8, 0.25),
)


def simulate(model, times):
    """Take position snapshots only at exposure times, including those reused by replays."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("keeper-stand").id)
    ball = model.joint("ball").dofadr[0]
    step = model.opt.timestep
    kick_tick = round(KICK / step)
    indices = sorted({round(t / step) for t in times})
    states = {}
    scored = None
    next_sample = 0
    arms = [model.actuator("keeper-" + s + "_shoulder_roll_joint").id for s in ("left", "right")]
    radius = model.geom("ball").size[0]
    mouth = model.site("goal_mouth")
    pos = data.joint("ball").qpos[:3]
    line = mouth.pos[0] - radius
    previous = pos.copy()
    for tick in range(indices[-1] + 1):
        if tick == kick_tick:
            data.qvel[ball : ball + 6] = (-20.9, 4.8, 5.36, 0, 0, 24)
        # A scripted reach for the film uses ordinary G1 position actuators.
        t = tick * step
        reach = np.clip((t - KICK - 0.10) / 0.24, 0, 1) * np.clip((KICK + 1.25 - t) / 0.5, 0, 1)
        ready = min(t / 0.5, 1)
        data.ctrl[arms] = (0.2 + 0.48 * ready + 0.62 * reach, -0.2 - 0.48 * ready)
        if scored is None and previous[0] >= line > pos[0]:
            fraction = (line - previous[0]) / (pos[0] - previous[0])
            crossing = previous + fraction * (pos - previous)
            if (
                abs(crossing[1]) + radius <= mouth.size[1]
                and crossing[2] + radius <= mouth.pos[2] + mouth.size[2]
            ):
                scored = (tick - 1 + fraction) * step
        previous[:] = pos
        if tick == indices[next_sample]:
            states[tick] = data.qpos.copy()
            next_sample += 1
        mujoco.mj_step(model, data)
    return states, scored


def graphic(image, time, scored, replay, typeface):
    scale = image.width / 1920

    def px(v):
        return round(scale * v)

    draw = ImageDraw.Draw(image)
    x, y = px(75), px(52)

    def block(text, w, bg, ink):
        nonlocal x
        width, height = px(w), px(48)
        draw.rectangle((x, y, x + width - 1, y + height - 1), fill=bg)
        draw.text((x + width // 2, y + height // 2), text, anchor="mm", font=typeface, fill=ink)
        x += width

    if replay:
        block("REPLAY", 142, "#142531", "#f2f4eb")
        block("×0.32" if replay == "goal_iso" else "×0.25", 110, "#ecede8", "#192c3a")
    else:
        clock = int(time)
        block("MADKEEPER", 186, "#9d1a36", "#fff9f2")
        block("GOAL" if scored is not None and time >= scored else "PENALTY", 136, "#f1f0e7", "#172633")
        block(f"{clock // 60:02}:{clock % 60:02}", 118, "#182832", "#f5f6ed")


def record(output, height):
    if not shutil.which("ffmpeg"):
        raise SystemExit("Recording requires ffmpeg on PATH.")
    width = height * 16 // 9
    model = mujoco.MjModel.from_xml_path(str(HERE / "demo_g1.xml"))
    frames = [
        (cam, start + i * speed / FPS, i / (duration * FPS))
        for cam, start, duration, speed in CUTS
        for i in range(round(duration * FPS))
    ]
    states, scored = simulate(model, [t for _, t, _ in frames])
    data = mujoco.MjData(model)
    typeface = font(round(27 * height / 1080))
    # The renderer reads into the same buffer every frame. Stream the result
    # straight into ffmpeg so memory use is independent of recording length.
    ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
    # Mesa can unload WSL's D3D12 driver while a Filament worker is still
    # running its thread-local destructor. Keep that already-loaded driver mapped.
    driver = Path("/usr/lib/wsl/lib/libd3d12core.so")
    if driver.exists():
        try:
            ctypes.CDLL(str(driver), mode=os.RTLD_NOLOAD | os.RTLD_NODELETE)
        except OSError:
            pass  # A software-rendered WSL session has no loaded D3D12 driver.
    renderer = Renderer(ctx)
    scene = ModelScene(ctx, model, renderer.scene("match"))
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    renderer.target("screen", pixels)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    scn = mujoco.MjvScene(model, 1)
    duration = len(frames) / FPS
    # The second field recording enters when the goal is seen on the live camera.
    kick = (
        f"aevalsrc=0.54*exp(-36*t)*sin(2*PI*(82*t+0.85*(1-exp(-42*t))))"
        f"+0.14*exp(-125*t)*sin(2*PI*570*t):s=48000:d=0.22,"
        f"adelay={round(KICK * 1000)}:all=1[kick];"
    )
    mix = "[1:a][kick]amix=inputs=2:normalize=0,"
    if scored is not None:
        mix = (
            f"[2:a]volume=0.8,adelay={round(scored * 1000) + 160}:all=1[cheer];"
            "[1:a][kick][cheer]amix=inputs=3:normalize=0,"
        )
    fade_start = max(0, duration - 0.45)
    audio = kick + mix + f"volume=0.74,afade=t=in:d=0.25,afade=t=out:st={fade_start}:d=0.45[a]"
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = TemporaryDirectory(dir=output.parent)
    movie = Path(staging.name) / "matchday.mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(HERE / "audio/terrace.mp3"),
        "-i",
        str(HERE / "audio/cheer.mp3"),
        "-filter_complex",
        audio,
        "-map",
        "0:v",
        "-map",
        "[a]",
        "-t",
        str(duration),
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-metadata",
        "comment=Stadium recordings by Dan_AudioFile, trimmed and mixed. "
        "https://freesound.org/s/654084/ and https://freesound.org/s/654085/ "
        "under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
        str(movie),
    ]
    cheers = [model.body("near_goal_fans_" + s).mocapid[0] for s in "abc"]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for name, t, progress in frames:
                data.time = t
                data.qpos[:] = states[round(t / model.opt.timestep)]
                for j, idx in enumerate(cheers):
                    elapsed = t - (scored if scored is not None else math.inf) - 0.18 - 0.09 * j
                    data.mocap_pos[idx, 2] = 0.006 * (1 + math.sin(2.4 * t + j)) + (
                        0.105 * abs(math.sin(4.6 * elapsed)) * math.exp(-0.65 * elapsed) if elapsed > 0 else 0
                    )
                mujoco.mj_forward(model, data)
                cam.fixedcamid = model.camera(name).id
                mujoco.mjv_updateCamera(model, data, cam, scn)
                lens = mujoco.mjv_averageCamera(*scn.camera)
                # A small optical push on the two establishing shots.
                zoom = 1 + 0.065 * progress if name in ("corner", "turf_cam") else 1
                lens.frustum_top /= zoom
                lens.frustum_bottom /= zoom
                scene.update(data)
                renderer.render(
                    [
                        View(
                            scene="match",
                            target="screen",
                            camera=lens,
                            headlight=True,
                            headlight_color=tuple(model.vis.headlight.diffuse),
                            headlight_intensity=1,
                        )
                    ]
                )
                image = Image.fromarray(pixels)
                graphic(image, t, scored, name if name in ("goal_iso", "net_cam") else None, typeface)
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg could not encode the recording")
        movie.replace(output)
    finally:
        staging.cleanup()
        # ModelScene and Renderer own native resources allocated by ctx.
        # Release them before Python drops the context at function return.
        del scene
        del renderer
        del ctx
    print(f"{output}: {len(frames)} frames at {FPS} fps. Goal time: {scored}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=HERE / "media" / "matchday.mp4")
    parser.add_argument("--height", type=int, choices=(720, 1080), default=1080)
    args = parser.parse_args()
    record(args.output, args.height)
