"""
2D geometry primitives shared by the planner and the web app.

COORDINATE CONVENTION — used everywhere in this project:
image pixel space, x increasing to the RIGHT and y increasing DOWNWARD.
"Higher on the wall" therefore means a *smaller* y. Every comparison that
means "above" is written as ``a.y < b.y`` and flagged as such, because the
inverted axis is the single easiest thing to get wrong here.

Point is a frozen stdlib dataclass rather than a pydantic model: the IK inner
loop builds hundreds of thousands of them, and pydantic still serializes it
correctly when it appears as a field on a model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Point:
    """
    A point in image pixel space (x right, y down).

    Attributes:
        x (float): Horizontal position in pixels.
        y (float): Vertical position in pixels, increasing downward.
    """

    x: float
    y: float

    def __add__(self, other: "Point") -> "Point":
        """
        Add two points componentwise (vector addition).

        Args:
            other (Point): The point to add.

        Returns:
            Point: The sum.
        """
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Point") -> "Point":
        """
        Subtract another point componentwise (vector from other to self).

        Args:
            other (Point): The point to subtract.

        Returns:
            Point: The difference.
        """
        return Point(self.x - other.x, self.y - other.y)

    def scaled(self, factor: float) -> "Point":
        """
        Scale this point (as a vector) by a factor.

        Args:
            factor (float): The multiplier.

        Returns:
            Point: The scaled vector.
        """
        return Point(self.x * factor, self.y * factor)

    def length(self) -> float:
        """
        Length of this point treated as a vector from the origin.

        Returns:
            float: The Euclidean norm in pixels.
        """
        return math.hypot(self.x, self.y)

    def distance_to(self, other: "Point") -> float:
        """
        Euclidean distance to another point.

        Args:
            other (Point): The other point.

        Returns:
            float: The distance in pixels.
        """
        return math.hypot(self.x - other.x, self.y - other.y)


def midpoint(a: Point, b: Point) -> Point:
    """
    The point halfway between two points.

    Args:
        a (Point): First point.
        b (Point): Second point.

    Returns:
        Point: Their midpoint.
    """
    return Point((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)


def rotate(vector: Point, angle_deg: float) -> Point:
    """
    Rotate a vector by an angle.

    Because y points down, a positive angle rotates CLOCKWISE on screen.

    Args:
        vector (Point): The vector to rotate.
        angle_deg (float): The rotation angle in degrees.

    Returns:
        Point: The rotated vector.
    """
    radians = math.radians(angle_deg)
    cos_a, sin_a = math.cos(radians), math.sin(radians)
    return Point(
        vector.x * cos_a - vector.y * sin_a,
        vector.x * sin_a + vector.y * cos_a,
    )


def cross_z(a: Point, b: Point) -> float:
    """
    Z component of the cross product of two vectors.

    Sign tells you which side of ``a`` the vector ``b`` lies on. With y down,
    a positive result means ``b`` is clockwise from ``a`` on screen.

    Args:
        a (Point): First vector.
        b (Point): Second vector.

    Returns:
        float: ax*by - ay*bx.
    """
    return a.x * b.y - a.y * b.x


def centroid(points: list[Point]) -> Point:
    """
    Arithmetic mean of a non-empty list of points.

    Args:
        points (list[Point]): The points to average.

    Returns:
        Point: Their centroid.

    Raises:
        ValueError: If the list is empty.
    """
    if not points:
        raise ValueError("centroid() needs at least one point")
    return Point(
        sum(p.x for p in points) / len(points),
        sum(p.y for p in points) / len(points),
    )
