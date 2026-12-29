import pytest

from app.services.geometry import (
    cross,
    path_length,
    point_in_polygon,
    polygon_area,
    segments_intersect,
    signed_distance,
    to_pixels,
)


def test_to_pixels_scales_normalised_points():
    assert to_pixels([(0.5, 0.25), (1, 1)], 200, 100) == [(100, 25), (200, 100)]


def test_cross_sign_is_right_hand_positive_in_image_coordinates():
    # Line pointing right; "below" on screen (larger y) is the right-hand side.
    assert cross((0, 0), (10, 0), (5, 5)) > 0
    assert cross((0, 0), (10, 0), (5, -5)) < 0
    assert cross((0, 0), (10, 0), (5, 0)) == 0


def test_signed_distance_and_degenerate_line():
    assert signed_distance((0, 0), (10, 0), (3, 4)) == pytest.approx(4)
    with pytest.raises(ValueError):
        signed_distance((1, 1), (1, 1), (0, 0))


@pytest.mark.parametrize(
    "p1,p2,q1,q2,expected",
    [
        ((0, 0), (10, 10), (0, 10), (10, 0), True),  # X shape
        ((0, 0), (4, 4), (6, 6), (10, 10), False),  # collinear, disjoint
        ((0, 0), (5, 5), (5, 5), (10, 0), True),  # touching endpoint
        ((0, 5), (10, 5), (20, 0), (20, 10), False),  # would only hit the extension
    ],
)
def test_segments_intersect(p1, p2, q1, q2, expected):
    assert segments_intersect(p1, p2, q1, q2) is expected


def test_point_in_polygon_concave_and_edges():
    # "U" shape: inside the arms, outside the notch
    u = [(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)]
    assert point_in_polygon((0.5, 2), u)
    assert point_in_polygon((2.5, 2), u)
    assert not point_in_polygon((1.5, 2), u)
    assert point_in_polygon((0, 1.5), u)  # on edge
    assert not point_in_polygon((5, 5), u)


def test_area_and_path_length():
    assert polygon_area([(0, 0), (4, 0), (4, 3), (0, 3)]) == 12
    assert path_length([(0, 0), (3, 4), (3, 10)]) == pytest.approx(11)
    assert path_length([(1, 1)]) == 0
