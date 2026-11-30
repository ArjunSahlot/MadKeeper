# MadKeeper scenes

The stadium for the demo. It has its own environment because it needs MuJoCo 4 (Studio, Filament, flex nets), while training uses mjlab's MuJoCo 3.11. From this folder, build the assets once and open the scene in MuJoCo Studio:

```bash
cd scene
uv run make_assets.py
uv run mujoco-studio --gfx web demo_g1.xml
```

Start with the **turf_cam** camera to see the ball on the spot. **main_gantry** frames the entire penalty, **goal_iso** gives a tighter view of the keeper, and **net_cam** looks through the mesh from behind the goal. The **corner** camera shows the full ground.

For development, open `scene/keeper_g1.xml`. Both scenes get the ball, posts, ground contact and G1 from the same definitions. In the demo, the net uses a triangular contact surface attached to the visible hexagonal cords. Its tension, pocket depth, air drag and the backup catchers are tuned for shots at this robot scale.

## XML layout

| Load this file | What it assembles |
| --- | --- |
| [keeper_g1.xml](keeper_g1.xml) | Development. Adds [daylight and markings](daylight.xml), a [static net and catchers](net.xml), and a [lightweight crowd](crowd.xml). |
| [demo_g1.xml](demo_g1.xml) | Showcase. Adds [broadcast lighting and cameras](matchday.xml), the generated rope net, a [3D stadium and crowd](crowd_3d.xml), and [detailed turf](grass_3d.xml). |

[pitch_geometry.inc.xml](pitch_geometry.inc.xml) is the shared include. It defines the timestep, contact plane, ball, posts, goal markers and common cameras. Both G1 entry points attach the [Menagerie robot](../menagerie/unitree_g1/g1.xml) with a `keeper-` prefix on its names. [make_assets.py](make_assets.py) builds the meshes, textures and `net_rope.xml` used by the scene. Change the generator when editing the rope net so the change survives a rebuild.

## Match recording

The [original 1080p recording](media/matchday.mp4) follows one simulated penalty through a live angle and two slow-motion replays. It still shows the branding from that shoot. The current scene and any future exports use MadKeeper, UW–Madison and CS 580.

The cameras are normal MuJoCo cameras. In [matchday.xml](matchday.xml), `pos` moves the camera in world coordinates, `xyaxes` sets its aim and roll, and `fovy` changes how wide the lens is. Distance changes perspective, while a narrower field of view brings the subject closer in the frame. The shared cameras are defined in [pitch_geometry.inc.xml](pitch_geometry.inc.xml).

The edit lives in [record_match.py](record_match.py). Each item in `CUTS` contains a camera name, the start time in the simulation, the shot length on screen, and the playback rate. For example, `("net_cam", 3.85, 2.8, 0.25)` shows 0.7 seconds of simulation over 2.8 seconds of video. `KICK` sets when the scripted launch happens. Use a different output filename while trying new angles and timings.

The script steps MuJoCo once and saves position snapshots. It samples that same run for every angle and uses MuJoCo Studio's Filament renderer to draw the frames. Python draws the broadcast graphic and animates groups of fans for the recording. FFmpeg encodes the frames and mixes the sound.

With FFmpeg available on your PATH, render the sequence again at 1080p, or add `--height 720` for a smaller recording.

```bash
uv run record_match.py media/matchday.mp4
```

On this WSL workstation, the asset build took 9 seconds and the 11.2-second 1080p film rendered in 29 seconds on the RTX 5070 Ti Laptop GPU. For a WSL recording with Mesa, select the GPU with `GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` before the recording command.

## Asset credits

- Greg Zaal's *Kloofendal 48d Partly Cloudy* panorama was converted to a cube map for the sky. [Poly Haven, CC0](https://polyhaven.com/a/kloofendal_48d_partly_cloudy)
- The pitch uses color, occlusion and normal data derived from *Grass 005*. The mowing, wear and painted lines are generated in pitch coordinates. [ambientCG, CC0](https://ambientcg.com/view?id=Grass005)
- Dan_AudioFile recorded the Wimbledon terrace sounds. The film trims and mixes *Football-match_Chanting-crowd_Ambience .stereo* and *Football-match_Cheering_Large-crowd_Ambience .stereo*. [Chant recording](https://freesound.org/people/Dan_AudioFile/sounds/654084/) · [Cheer recording](https://freesound.org/people/Dan_AudioFile/sounds/654085/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The supporter portraits were generated for this scene.
