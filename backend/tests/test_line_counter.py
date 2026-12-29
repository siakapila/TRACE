from app.services.line_counter import LineCounter

# Vertical line at x=100 drawn top -> bottom. Its right-hand side (on screen)
# is the LEFT half of the image, so moving left -> right is an OUT crossing.
TOP, BOTTOM = (100.0, 0.0), (100.0, 200.0)


def _walk(counter: LineCounter, track_id: int, xs, y=100.0):
    for frame, x in enumerate(xs):
        counter.update(frame, frame / 10, {track_id: (x, y)})


def test_left_to_right_is_out_for_top_to_bottom_line():
    c = LineCounter(TOP, BOTTOM)
    _walk(c, 1, [50, 80, 120, 150])
    assert (c.entries, c.exits) == (0, 1)
    assert c.events[0].track_id == 1 and c.events[0].frame == 2


def test_reversing_the_line_reverses_direction():
    c = LineCounter(BOTTOM, TOP)
    _walk(c, 1, [50, 80, 120, 150])
    assert (c.entries, c.exits) == (1, 0)


def test_round_trip_counts_both_directions():
    c = LineCounter(BOTTOM, TOP)
    _walk(c, 1, [50, 150, 50])
    assert (c.entries, c.exits) == (1, 1)


def test_jitter_inside_hysteresis_band_is_ignored():
    c = LineCounter(TOP, BOTTOM, margin_px=5)
    _walk(c, 1, [50, 98, 102, 99, 103, 97, 101, 50])
    assert c.events == []


def test_passing_beyond_the_line_end_is_not_counted():
    c = LineCounter(TOP, BOTTOM)
    _walk(c, 1, [50, 150], y=300)  # below the end of the segment
    assert c.events == []


def test_tracks_are_independent_and_first_sighting_never_counts():
    c = LineCounter(BOTTOM, TOP)
    c.update(0, 0.0, {1: (50, 100), 2: (150, 100)})
    c.update(1, 0.1, {1: (150, 100), 2: (150, 110)})
    assert [(e.track_id, e.direction) for e in c.events] == [(1, "in")]
