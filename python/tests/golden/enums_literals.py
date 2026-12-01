"""Enums and Literal types are string unions of member names / values: members
and literal strings lower to constructors; `match`, `==`, `is` and `in` on them."""
from enum import Enum, auto
from typing import Literal

Mode = Literal["off", "eco", "full"]


class Color(Enum):
    RED = auto()
    GREEN = auto()
    BLUE = auto()


class Signal(Enum):
    STOP = "stop"
    GO = "go"


def rotate(c: Color) -> Color:
    #@ ensures result != c
    match c:
        case Color.RED:
            return Color.GREEN
        case Color.GREEN:
            return Color.BLUE
        case Color.BLUE:
            return Color.RED


def warm(c: Color) -> bool:
    #@ ensures result == (c == Color.RED)
    return c is Color.RED


def power(m: Mode) -> int:
    #@ ensures 0 <= result <= 100
    match m:
        case "off":
            return 0
        case "eco" | "full":
            return 50 if m == "eco" else 100


def louder(m: Mode) -> Mode:
    #@ ensures m != "full" ==> result != m
    if m == "off":
        return "eco"
    return "full"


def flip(s: Signal) -> Signal:
    #@ ensures result != s
    if s is Signal.STOP:
        return Signal.GO
    return Signal.STOP


def cool_count(cs: list[Color]) -> int:
    #@ ensures 0 <= result <= len(cs)
    n = 0
    for i, c in enumerate(cs):
        #@ invariant 0 <= n <= i
        if c in [Color.GREEN, Color.BLUE]:
            n += 1
    return n


def first_or(m: Literal["a", "b"]) -> bool:
    return m == "a"
