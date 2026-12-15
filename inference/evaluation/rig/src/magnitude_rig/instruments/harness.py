"""Shared executable for in-process evaluation. Under ab, RECORD captures the base
run's actual compiler artifacts and REPLAY requires an identical set on subsequent runs.
"""

from ..engine import Step

EXECUTABLE = "{target}/release/magnitude-harness"
BUILD = Step("harness", ("cargo", "build", "--release", "-p", "magnitude-harness"))
PINS = "{runs}/tuning-pins.json"
RECORD = ("--tuning-record", PINS)
REPLAY = ("--tuning-replay", PINS)


def streamed(cap: int) -> str:
    """The job (and its results' directory) of a harness run streamed under weight cap `cap`."""
    return f"streamed-{cap}"
