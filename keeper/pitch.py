"""The penalty at 0.7 scale: the G1 is to this goal what a 1.9 m keeper is to a real one."""
import mujoco

spot_x = 7.7                       # penalty spot, metres in front of the goal line (x = 0)
keeper_x = 0.4                     # the plane where the keeper meets the ball
half_width, height = 2.562, 1.708  # goal mouth, inside the posts
radius, mass = 0.077, 0.147        # ball


def ball_spec():
    spec = mujoco.MjSpec()
    ball = spec.worldbody.add_body(name="ball", pos=[spot_x, 0, radius])
    ball.add_freejoint(name="ball")
    # same contact as the stadium ball (scene/pitch_geometry.inc.xml): bouncy, with rolling friction
    ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], mass=mass, rgba=[1, 1, 1, 1],
                  condim=6, friction=[0.6, 0.005, 0.0022], priority=1, solref=[0.02, 0.13])
    return spec


def add_goal(spec):
    # posts and crossbar are only for looking at; a shot is judged by where the ball crosses x = 0
    bar = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.042, 0, 0], contype=0, conaffinity=0, rgba=[1, 1, 1, 1])
    for y in (-2.604, 2.604):
        spec.worldbody.add_geom(fromto=[0.042, y, 0, 0.042, y, 1.792], **bar)
    spec.worldbody.add_geom(fromto=[0.042, -2.646, 1.75, 0.042, 2.646, 1.75], **bar)
