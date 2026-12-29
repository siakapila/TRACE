"""Tests for frontend utility functions and module imports."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from utils import fmt_num, fmt_seconds, parse_points  # noqa: E402


def test_parse_points_valid():
    pts = parse_points("10,20; 50,20; 50,80; 10,80")
    assert pts == [(0.1, 0.2), (0.5, 0.2), (0.5, 0.8), (0.1, 0.8)]


def test_parse_points_rejects_invalid():
    with pytest.raises(ValueError):
        parse_points("10,20; 50,20")  # fewer than 3 points
    with pytest.raises(ValueError):
        parse_points("10,20; 150,20; 50,80")  # > 100%
    with pytest.raises(ValueError):
        parse_points("not-a-point; 10,20; 30,40")


def test_formatting_helpers():
    assert fmt_seconds(None) == "—"
    assert fmt_seconds(12.34) == "12.3s"
    assert fmt_seconds(75.5) == "1:15.5"
    assert fmt_num(42.0, 1) == "42"
    assert fmt_num(3.456, 2) == "3.46"


def test_frontend_modules_import_cleanly():
    import api_client  # noqa: F401
    import charts  # noqa: F401
    import theme  # noqa: F401
    from views import analyze, history, live, results, settings_history  # noqa: F401
