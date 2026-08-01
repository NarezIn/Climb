"""
The seam between "where holds come from" and everything that uses them.

Today the only implementation is ManualHoldSource: a human clicks the holds
in the web UI and the app hands them straight back. Tomorrow a detector
trained on the Stage 1 dataset becomes DetectorHoldSource, implementing the
same protocol, and nothing downstream changes.

That is the entire point of this module — the planner and the web app depend
on HoldSource, never on a detector, and never on the Stage 1 pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from climb.core.route import Hold


@runtime_checkable
class HoldSource(Protocol):
    """
    Anything that can produce the holds for a route photo.

    Implementations must be deterministic for a given image: the web app
    calls this once per plan request and the user has to be able to trust
    that what they see is what was planned on.
    """

    def get_holds(self, image_path: Path) -> list[Hold]:
        """
        Produce the holds for one route photo.

        Args:
            image_path (Path): The route photo on disk.

        Returns:
            list[Hold]: The holds, in image pixel coordinates.
        """
        ...


class ManualHoldSource:
    """
    Holds a human placed by clicking them in the UI.

    The image is not read at all — the holds are already known. It takes the
    path anyway so it satisfies HoldSource and can be swapped for a detector
    without touching the caller.

    Attributes:
        holds (list[Hold]): The holds the human placed.
    """

    def __init__(self, holds: list[Hold]) -> None:
        """
        Store the human-placed holds.

        Args:
            holds (list[Hold]): The holds, in image pixel coordinates.

        Returns:
            None
        """
        self.holds = list(holds)

    def get_holds(self, image_path: Path) -> list[Hold]:
        """
        Return the holds the human placed.

        Args:
            image_path (Path): Ignored — kept for protocol compatibility with
                sources that actually look at the photo.

        Returns:
            list[Hold]: A copy of the placed holds.
        """
        return list(self.holds)
