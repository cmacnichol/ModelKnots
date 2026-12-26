"""The clock that every measured time goes by."""

import sys
import time

if sys.platform == "linux":

    def now() -> float:
        """Seconds since some moment. Only the difference between two of them says anything.

        The usual clocks of Linux can be told to run faster or slower, to bring the time of day
        right again. In the virtual machine of Docker Desktop they ran 7% too fast for that reason,
        so every measured time would have been too long. Nobody can do that to this one."""
        return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)

else:

    def now() -> float:
        """Seconds since some moment. Only the difference between two of them says anything."""
        return time.perf_counter()
