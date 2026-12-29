"""Shared Plotly figure builders for video scene previews and spatial overlays."""

from __future__ import annotations

import plotly.graph_objects as go

import theme as t


def scene_figure(source: str, img_w: int, img_h: int, x_extent: float, y_extent: float, height: int = 520) -> go.Figure:
    """A figure showing an image whose axes span [0, x_extent] x [0, y_extent]."""
    fig = go.Figure(
        go.Image(
            source=source,
            x0=0,
            y0=0,
            dx=x_extent / img_w,
            dy=y_extent / img_h,
            hovertemplate="x %{x:.1f} · y %{y:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(
        range=[0, x_extent],
        showgrid=False,
        zeroline=False,
        ticks="outside",
        tickfont=dict(size=10, color=t.DIM),
    )
    fig.update_yaxes(
        range=[y_extent, 0],
        showgrid=False,
        zeroline=False,
        ticks="outside",
        tickfont=dict(size=10, color=t.DIM),
        scaleanchor="x",
        scaleratio=(img_h / y_extent) / (img_w / x_extent),
    )
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=4, b=0),
        plot_bgcolor="#05080D",
        showlegend=False,
        dragmode=False,
    )
    return fig


def add_line(fig: go.Figure, start, end, name: str, aspect: float) -> None:
    """Draw a counting line plus an arrow pointing to its IN side."""
    (x1, y1), (x2, y2) = start, end
    fig.add_trace(
        go.Scatter(
            x=[x1, x2],
            y=[y1, y2],
            mode="lines+markers+text",
            text=[name, ""],
            textposition="top center",
            textfont=dict(color=t.TEXT, size=11),
            line=dict(color=t.CYAN, width=2.8),
            marker=dict(size=8, color=t.CYAN, line=dict(color="#05080D", width=1)),
            hoverinfo="skip",
        )
    )
    dx, dy = (x2 - x1) * aspect, (y2 - y1)
    norm = (dx * dx + dy * dy) ** 0.5 or 1
    nx, ny = -dy / norm, dx / norm
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    length = 9
    fig.add_annotation(
        x=mx + nx * length / aspect,
        y=my + ny * length,
        ax=mx,
        ay=my,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=3,
        arrowsize=1.2,
        arrowwidth=2.2,
        arrowcolor=t.GREEN,
        text="IN",
        font=dict(color=t.GREEN, size=11),
    )


def add_zone(fig: go.Figure, points, name: str, colour: str) -> None:
    xs = [p[0] for p in points] + [points[0][0]]
    ys = [p[1] for p in points] + [points[0][1]]
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            fill="toself",
            fillcolor=_alpha(colour, 0.15),
            line=dict(color=colour, width=2),
            name=name,
            hoverinfo="name",
        )
    )
    top = min(points, key=lambda p: p[1])
    fig.add_annotation(
        x=top[0],
        y=top[1],
        text=name,
        showarrow=False,
        yshift=10,
        font=dict(color="#061312", size=11),
        bgcolor=_alpha(colour, 0.9),
        borderpad=3,
    )


def _alpha(hex_colour: str, a: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"
