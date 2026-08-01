"""
Shared fixtures for the planner tests: a synthetic ladder route and a body.

The route is deliberately generous — two columns of holds a comfortable
reach apart — so that a beta clearly exists and any failure to find one is a
bug in the planner rather than a hard problem.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from climb.core import BodyModel, Hold, Route

# 4 px per cm: a 175 cm climber is 700 px tall, which is a realistic scale
# for a phone photo of a 4 m wall.
SCALE_PX_PER_CM = 4.0


def ladder_holds(
    rungs: int = 7,
    spacing_cm: float = 45.0,
    width_cm: float = 50.0,
    base_y_cm: float = 400.0,
    center_x_cm: float = 150.0,
) -> list[Hold]:
    """
    Build two columns of holds like the rungs of a ladder.

    Args:
        rungs (int): How many pairs of holds.
        spacing_cm (float): Vertical gap between rungs, in centimetres.
        width_cm (float): Horizontal gap between the two columns.
        base_y_cm (float): Height of the bottom rung above the image top, in
            centimetres (y grows downward, so this is the largest y).
        center_x_cm (float): Horizontal centre of the ladder.

    Returns:
        list[Hold]: The holds, bottom rung first.
    """
    holds: list[Hold] = []
    for rung in range(rungs):
        y_cm = base_y_cm - rung * spacing_cm
        for side, offset in (("l", -width_cm / 2.0), ("r", width_cm / 2.0)):
            holds.append(
                Hold(
                    hold_id=f"{side}{rung}",
                    x=(center_x_cm + offset) * SCALE_PX_PER_CM,
                    y=y_cm * SCALE_PX_PER_CM,
                    hold_type="jug",
                    on_route=True,
                )
            )
    return holds


@pytest.fixture
def scale() -> float:
    """
    The pixels-per-centimetre scale the synthetic routes are built at.

    Returns:
        float: Pixels per centimetre.
    """
    return SCALE_PX_PER_CM


@pytest.fixture
def make_ladder() -> Callable[..., list[Hold]]:
    """
    The ladder-hold factory, as a fixture.

    Tests import nothing from this module directly — pytest's importlib mode
    does not put the tests directory on sys.path — so shared builders are
    handed out as fixtures.

    Returns:
        Callable[..., list[Hold]]: The ladder_holds function.
    """
    return ladder_holds


@pytest.fixture
def ladder_route() -> Route:
    """
    A seven-rung ladder route with the hands starting on the second rung.

    Returns:
        Route: The synthetic problem.
    """
    holds = ladder_holds()
    return Route(
        route_id="ladder",
        image_ref="ladder.jpg",
        image_width=1200,
        image_height=1800,
        holds=holds,
        wall_angle_deg=0.0,
        scale_px_per_cm=SCALE_PX_PER_CM,
        start_hold_ids=["l2", "r2"],
        finish_hold_id="r6",
    )


@pytest.fixture
def climber() -> BodyModel:
    """
    An average climber: 175 cm, neutral ape index, middling flexibility.

    Returns:
        BodyModel: The body model used across the planner tests.
    """
    return BodyModel(height_cm=175.0, ape_index_cm=0.0, flexibility=0.5)
