import mujoco


SPOT_X = 7.7  # penalty spot, in front of the goal line (x = 0)
KEEPER_X = 0.4  # where the keeper meets the ball
GOAL_HALF_WIDTH, GOAL_HEIGHT = 2.562, 1.708  # inside the posts
BALL_RADIUS, BALL_MASS = 0.077, 0.147


def get_ball_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    ball = spec.worldbody.add_body(name="ball", pos=[SPOT_X, 0, BALL_RADIUS])
    ball.add_freejoint(name="ball")
    # same contact as the stadium ball in scene/pitch_geometry.inc.xml
    ball.add_geom(
        name="ball",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[BALL_RADIUS, 0, 0],
        mass=BALL_MASS,
        rgba=[1, 1, 1, 1],
        condim=6,
        friction=[0.6, 0.005, 0.0022],
        priority=1,
        solref=[0.02, 0.13],
    )
    return spec


def add_goal(spec: mujoco.MjSpec) -> None:
    # just for looks, a shot is judged by where the ball crosses x = 0
    bar = {
        "type": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "size": [0.042, 0, 0],
        "contype": 0,
        "conaffinity": 0,
        "rgba": [1, 1, 1, 1],
    }
    for y in (-2.604, 2.604):
        spec.worldbody.add_geom(fromto=[0.042, y, 0, 0.042, y, 1.792], **bar)
    spec.worldbody.add_geom(fromto=[0.042, -2.646, 1.75, 0.042, 2.646, 1.75], **bar)
