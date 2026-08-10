"""Freeze the one clock the time-window resolver reads.

Calendar-relative parsing is a function of *when the question is asked*: which year a
bare "August" means, whether "the second week of August" has finished, how far back "the
last 24 hours" reaches. A test that does not pin the clock is asserting whatever the
calendar said on the day it was written, and it fails later for a reason that has nothing
to do with the code — which is exactly what happened to
``test_second_week_of_month_offsets_by_seven_days`` on August 10th, 2026: the week it
names was still running, the window was correctly capped at the present, and the test's
hardcoded 7-day expectation lost.

``time_windows.now()`` is the single clock (see its docstring), so freezing it here
freezes every resolver at once. Patch it rather than the ``datetime`` module: that keeps
``datetime`` itself real, so window arithmetic under test is the same arithmetic that
runs in production.
"""

from contextlib import contextmanager
from datetime import datetime
from unittest import mock

from executors.db_support import time_windows as db_time_windows


@contextmanager
def frozen_clock(year, month, day, hour=12, minute=0):
    """Run the block as if it were this moment, in the display timezone."""
    moment = datetime(
        year, month, day, hour, minute, tzinfo=db_time_windows.target_tz()
    )
    with mock.patch.object(db_time_windows, "now", return_value=moment):
        yield moment
