"""A traffic-light controller as an Enum state machine.

`step` advances the light on a timer tick; `on_request` handles a pedestrian
button. The verified invariants: the light never jumps from GREEN straight to
RED, a pedestrian request never lengthens a red phase, and every phase is
eventually left (`step` changes the state).
"""
from enum import Enum, auto


class Light(Enum):
    RED = auto()
    RED_AMBER = auto()
    GREEN = auto()
    AMBER = auto()


def step(s: Light) -> Light:
    #@ ensures result != s
    #@ ensures s == Light.GREEN ==> result == Light.AMBER
    #@ ensures result == Light.RED ==> s == Light.AMBER
    match s:
        case Light.RED:
            return Light.RED_AMBER
        case Light.RED_AMBER:
            return Light.GREEN
        case Light.GREEN:
            return Light.AMBER
        case Light.AMBER:
            return Light.RED


def safe_to_cross(s: Light) -> bool:
    #@ ensures result == (s == Light.RED)
    return s is Light.RED


def on_request(s: Light) -> Light:
    """A pedestrian presses the button: a green light starts to change; nothing else does."""
    #@ ensures s != Light.GREEN ==> result == s
    #@ ensures s == Light.GREEN ==> result == step(s)
    if s == Light.GREEN:
        return step(s)
    return s


def run(s: Light, n: int) -> Light:
    """`n` timer ticks: four ticks bring the light back to where it started."""
    #@ requires n >= 0
    #@ ensures n % 4 == 0 ==> result == s
    #@ decreases n
    if n == 0:
        return s
    if n >= 4:
        return run(s, n - 4)
    return run(step(s), n - 1)
