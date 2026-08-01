"""
Tests for the HoldSource seam.

The point of these is that ManualHoldSource satisfies the protocol without
reading the image, so a detector can be substituted later without any caller
changing.
"""

from __future__ import annotations

from pathlib import Path

from climb.core import Hold, HoldSource, ManualHoldSource


def test_manual_source_returns_the_placed_holds() -> None:
    """Whatever the human placed comes back, image path notwithstanding."""
    holds = [
        Hold(hold_id="h1", x=10.0, y=20.0, hold_type="jug"),
        Hold(hold_id="h2", x=30.0, y=40.0, hold_type="crimp"),
    ]
    source = ManualHoldSource(holds)

    got = source.get_holds(Path("does/not/exist.jpg"))

    assert [h.hold_id for h in got] == ["h1", "h2"]
    assert got[1].hold_type == "crimp"


def test_manual_source_hands_out_copies() -> None:
    """Mutating the returned list cannot corrupt the source's own holds."""
    source = ManualHoldSource([Hold(hold_id="h1", x=1.0, y=2.0)])

    returned = source.get_holds(Path("x.jpg"))
    returned.clear()

    assert len(source.get_holds(Path("x.jpg"))) == 1


def test_manual_source_satisfies_the_protocol() -> None:
    """ManualHoldSource is substitutable wherever a HoldSource is expected."""
    assert isinstance(ManualHoldSource([]), HoldSource)
