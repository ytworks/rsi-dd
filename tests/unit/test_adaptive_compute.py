"""Fewer GPU hours for the same learning signal (dev instruction 2/2 item 3): adaptive student sampling,
the teacher's early stop and per-level yield, and too-long examples found before they are trained on."""
import pytest

from rsi.orchestrator.stages import StageFailure
from rsi.pipeline import student as st


def test_the_student_schedule_and_when_a_task_gets_more_samples():
    assert st.sample_schedule({}, 8) == [8]  # fixed, as before
    assert st.sample_schedule({"schedule": [2, 4, 8]}, 8) == [2, 4, 8]
    assert st.sample_schedule({"schedule": [8, 2, 16]}, 8) == [2, 8]  # sorted, capped at n_attempts
    with pytest.raises(StageFailure, match="positive integers"):
        st.sample_schedule({"schedule": [0, 2]}, 8)
    assert not st.keep_sampling([True, True], 4)  # solved every time: nothing to learn
    assert st.keep_sampling([False, False], 4)  # two failures: maybe a sample passes
    assert not st.keep_sampling([False] * 4, 4)  # four failures: the teacher's
    assert st.keep_sampling([True, False], 4) and st.keep_sampling([True, False, False, False], 4)  # unstable
