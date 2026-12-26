"""The clock that every measured time goes by."""

import re
import sys
import time
from pathlib import Path

import pytest

from modelknots import clock

SOURCE = Path(clock.__file__).parent


def test_it_counts_seconds():
    began = clock.now()
    time.sleep(0.2)

    # A sleep goes by the usual clock, which may be off by some percent. Hence this one.
    assert 0.15 < clock.now() - began < 5


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has a clock that nobody adjusts")
def test_on_linux_nobody_can_make_it_run_faster():
    before = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    now = clock.now()

    assert before <= now <= time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def test_nothing_is_measured_by_another_one():
    """`monotonic` is for how long to wait, where some percent make no difference."""
    others = [
        path.name for path in SOURCE.rglob("*.py")
        if re.search(r"perf_counter|time\.time\(", path.read_text(encoding="utf-8"))
    ]

    assert others == ["clock.py"]
