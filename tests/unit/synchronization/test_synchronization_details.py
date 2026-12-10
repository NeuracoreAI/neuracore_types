"""Tests for SynchronizationDetails."""

import pytest
from pydantic import ValidationError

from neuracore_types.synchronization.synchronization import SynchronizationDetails


def test_synthesize_done_tail_s_defaults_to_none() -> None:
    assert SynchronizationDetails(frequency=10).synthesize_done_tail_s is None


@pytest.mark.parametrize("tail_s", [0, -0.5])
def test_synthesize_done_tail_s_must_be_positive(tail_s: float) -> None:
    with pytest.raises(ValidationError):
        SynchronizationDetails(frequency=10, synthesize_done_tail_s=tail_s)


def test_synthesize_done_tail_s_changes_the_hash() -> None:
    without = SynchronizationDetails(frequency=10)
    with_tail = SynchronizationDetails(frequency=10, synthesize_done_tail_s=0.5)
    other_tail = SynchronizationDetails(frequency=10, synthesize_done_tail_s=1.0)

    assert len({hash(without), hash(with_tail), hash(other_tail)}) == 3
    assert hash(with_tail) == hash(
        SynchronizationDetails(frequency=10, synthesize_done_tail_s=0.5)
    )
