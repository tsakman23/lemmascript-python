"""Sliding-window rate limiting: admit a request or refuse it.

A port of `admit` from midspiral/hono-rate-limiter-with-lemmascript, with
`prune_window` / `count_in` copied from prune_window.py (cross-module imports
come later). The log holds admitted request timestamps (integer ms); a
request at `now` is admitted when fewer than `limit` admissions fall in the
window (now - w, now], and the returned log is then the pruned log plus
`now`. The verified guarantee is the limiter's point: an admitted request
never leaves more than `limit` entries in the window.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class AdmitResult:
    log: list[int]
    ok: bool


def count_in(log: list[int], now: int, w: int) -> int:
    """How many timestamps fall in (now - w, now]."""
    #@ decreases len(log)
    if not log:
        return 0
    return (1 if now - w < log[0] <= now else 0) + count_in(log[1:], now, w)


def prune_window(log: list[int], now: int, w: int) -> list[int]:
    #@ requires forall(k, 0 <= k < len(log) ==> log[k] <= now)
    #@ decreases len(log)
    #@ ensures len(result) <= len(log)
    #@ ensures forall(k, 0 <= k < len(result) ==> now - w < result[k] <= now)
    #@ ensures len(result) == count_in(log, now, w)
    if not log:
        return []
    rest = prune_window(log[1:], now, w)
    if log[0] > now - w:
        return [log[0]] + rest
    return rest


def admit(log: list[int], now: int, w: int, limit: int) -> AdmitResult:
    #@ requires w > 0
    #@ requires forall(k, 0 <= k < len(log) ==> log[k] <= now)
    #@ ensures result.ok == (count_in(log, now, w) < limit)
    #@ ensures result.ok ==> len(result.log) == count_in(log, now, w) + 1 and len(result.log) <= limit
    #@ ensures not result.ok ==> len(result.log) == count_in(log, now, w)
    #@ ensures forall(k, 0 <= k < len(result.log) ==> now - w < result.log[k] <= now)
    #@ ensures result.ok ==> result.log[len(result.log) - 1] == now
    pruned = prune_window(log, now, w)
    if len(pruned) < limit:
        return AdmitResult(pruned + [now], True)
    return AdmitResult(pruned, False)
