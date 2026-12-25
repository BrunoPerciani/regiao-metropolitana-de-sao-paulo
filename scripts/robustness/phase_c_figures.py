"""Phase C, step C1: Sankey diagram and map of the main land-cover transitions."""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from rasterio.warp import Resampling, calculate_default_transform, reproject

import phase_c_transitions as T

INK, MUTED, OTHER = "#191919", "#666666", "#9a9a9a"
# Class colours follow the MapBiomas legend. UPPER classes sit above the grey "other transitions" lane,
# LOWER classes below it. Forest plantation gains are always drawn in their own colour, even when
# small, because the published papers grouped plantations with native vegetation.
COLORS = {"natural": "#008a17", "farming": "#f2a600", "urban": "#ec4647",
          "forest_plantation": "#6a4ce2", "other_non_vegetated": "#ee7fac", "water": "#257de0"}
UPPER = ["natural", "farming", "urban"]                       # above the "other transitions" lane
LOWER = ["forest_plantation", "other_non_vegetated", "water"]            # below it
OWN_BAND = "forest_plantation"                                           # gains always drawn, whatever their size
LABELS = {"natural": "Natural vegetation", "farming": "Farming", "urban": "Urban area", "forest_plantation": "Forest plantation",
          "other_non_vegetated": "Other non-vegetated", "water": "Water"}
MAP_LABELS = ["Natural vegetation → farming", "Farming → natural vegetation", "Urban expansion (any origin)",
              "Forest plantation expansion (any origin)", "Other transitions", "Urban area on both dates"]


def _band(ax, x0, x1, a0, a1, h, **kw):
    """Flow of constant height h from top a0 (at x0) to top a1 (at x1); y grows downwards."""
    # A flow is a closed shape: an S-curve (cubic Bezier) along the top edge, a vertical edge, the same
    # S-curve back along the bottom edge. The control points at mid-width make the curve leave and arrive
    # horizontally.
    xm = (x0 + x1) / 2
    v = [(x0, a0), (xm, a0), (xm, a1), (x1, a1), (x1, a1 + h), (xm, a1 + h), (xm, a0 + h), (x0, a0 + h), (x0, a0)]
    c = [MPath.MOVETO] + [MPath.CURVE4] * 3 + [MPath.LINETO] + [MPath.CURVE4] * 3 + [MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(v, c), lw=0, **kw))


def _side(m, axis, threshold):
    """Split each class on one side of a period into: major flows up, persistence, major flows down, grouped."""
    order, out = UPPER + LOWER, {}
    for c in order:
        i, flows = T.NAMES.index(c), {}
        for d in order:
            j = T.NAMES.index(d)
            flows[d] = m[i, j] if axis == 0 else m[j, i]
        # "major" flows (at least `threshold` km2, or a forest plantation gain) are drawn on their own; the
        # rest of the flows of the class are added up into "other" and go through the grey lane.
        major = {d: v for d, v in flows.items()
                 if d != c and v > 0 and (v >= threshold or OWN_BAND == (d if axis == 0 else c))}
        pos = order.index(c)
        out[c] = {"up": {d: v for d, v in major.items() if order.index(d) < pos}, "keep": flows[c],
                  "down": {d: v for d, v in major.items() if order.index(d) > pos},
                  "other": sum(v for d, v in flows.items() if d != c and d not in major)}
    return out


def _layout(side, top, upper):
    """Top of every strip of one class, starting at `top`. Grouped flows leave towards the lane."""
    y, pos = top, {}
    if not upper:
        pos["other"] = y
        y += side["other"]
    for d, v in side["up"].items():
        pos[d] = y
        y += v
    pos["keep"] = y
    y += side["keep"]
    for d, v in side["down"].items():
        pos[d] = y
        y += v
    if upper:
        pos["other"] = y
    return pos


def sankey(m1, m2, min_share=0.01):
    """Sankey 2000-2010-2022. Persistence is exactly horizontal; transitions below `min_share` of the
    area go through one grey lane, except the gains of forest plantation, shown in their own colour
    and labelled with their sum. Heights are proportional to km2 and flows take the colour of the
    class they turn into. Returns the figure and the flows drawn."""
    total = m1.sum()
    threshold = min_share * total
    gap, small_gap, lane = 230, 250, 760
    years, xs, w = T.YEARS, (0.0, 1.0, 2.0), 0.035
    mats = (m1, m2)
    sides = [(_side(m, 0, threshold), _side(m, 1, threshold)) for m in mats]
    area = [m1.sum(1), m1.sum(0), m2.sum(0)]

    # Vertical position of the nodes: the persistence strip has the same height at both ends of a period
    # Each class is shifted vertically at each date so that its persistence strip enters and leaves the
    # middle date at the same height, and persistence lines are perfectly horizontal.
    keep_off = lambda s, c: _layout(s[c], 0, c in UPPER)["keep"]
    shift = {c: [0, keep_off(sides[0][0], c) - keep_off(sides[0][1], c)] for c in COLORS}
    for c in COLORS:
        shift[c].append(shift[c][1] + keep_off(sides[1][0], c) - keep_off(sides[1][1], c))
    tops, y = {}, 0
    for c in UPPER + LOWER:
        i = T.NAMES.index(c)
        y -= min(shift[c])
        tops[c] = [y + s for s in shift[c]]
        y = max(t + a[i] for t, a in zip(tops[c], area))
        if c == UPPER[-1]:
            lane_top = y
            y += lane
        else:
            y += gap if c in UPPER else small_gap
    bottom = y

    fig, ax = plt.subplots(figsize=(12, 7.8), facecolor="white")
    drawn = []
    for p, (m, (src, dst)) in enumerate(zip(mats, sides)):
        x0, x1 = xs[p] + w, xs[p + 1] - w
        a = {c: _layout(src[c], tops[c][p], c in UPPER) for c in COLORS}
        b = {c: _layout(dst[c], tops[c][p + 1], c in UPPER) for c in COLORS}
        for c in COLORS:
            _band(ax, x0, x1, a[c]["keep"], b[c]["keep"], src[c]["keep"], fc=COLORS[c], alpha=0.22, zorder=1)
        # grouped transitions: one grey lane in the middle of the period
        # The small transitions of all classes converge into one grey rectangle in the middle of the period
        # and leave it towards their destination classes.
        grouped = sum(s["other"] for s in src.values())
        centre, half = (x0 + x1) / 2, 0.13
        y_lane = lane_top + 170
        ya = yb = y_lane
        for c in UPPER + LOWER:
            _band(ax, x0, centre - half, a[c]["other"], ya, src[c]["other"], fc=OTHER, alpha=0.6, zorder=2)
            _band(ax, centre + half, x1, yb, b[c]["other"], dst[c]["other"], fc=OTHER, alpha=0.6, zorder=2)
            ya, yb = ya + src[c]["other"], yb + dst[c]["other"]
        ax.add_patch(Rectangle((centre - half, y_lane), 2 * half, grouped, fc=OTHER, alpha=0.6, lw=0, zorder=2))
        ax.text(centre - 0.07, y_lane + grouped + 45, f"Other transitions: {grouped:,.0f} km²",
                ha="center", va="top", fontsize=9, color=INK, zorder=6,
                bbox={"fc": "white", "ec": "none", "pad": 0.8, "alpha": 0.9})
        drawn.append({"period": f"{years[p]}-{years[p + 1]}", "from": "other_transitions", "to": "other_transitions",
                      "km2": grouped})
        for c in COLORS:
            for d, v in {**src[c]["up"], **src[c]["down"]}.items():
                _band(ax, x0, x1, a[c][d], b[d][c], v, fc=COLORS[d], alpha=0.85, zorder=3)
                drawn.append({"period": f"{years[p]}-{years[p + 1]}", "from": c, "to": d, "km2": v})
                if d == OWN_BAND:
                    continue
                f = 0.30 if d == "farming" else 0.72             # label near the origin or the destination
                t = np.linspace(0, 1, 200)
                # Point on the Bezier curve of the flow where the label goes (near the origin for flows into farming,
                # near the destination for the others), so labels sit on their band.
                bx = x0 + (x1 - x0) * (1.5 * t * (1 - t) ** 2 + 1.5 * t ** 2 * (1 - t) + t ** 3)
                by = a[c][d] + (b[d][c] - a[c][d]) * (3 * t ** 2 * (1 - t) + t ** 3)
                k = np.argmin(abs(bx - (x0 + f * (x1 - x0))))
                ax.text(bx[k], by[k] + v / 2, f"{v:,.0f}", ha="center", va="center", fontsize=9.5, color=INK,
                        zorder=6, bbox={"fc": "white", "ec": "none", "pad": 1.6, "alpha": 0.9})
        gains = {**dst[OWN_BAND]["up"], **dst[OWN_BAND]["down"]}
        ax.text(x1 - 0.075, b[OWN_BAND][next(iter(gains))] - 25, f"+{sum(gains.values()):,.0f}", ha="right",
                va="center", fontsize=9.5, color=INK, zorder=6,
                bbox={"fc": "white", "ec": "none", "pad": 1.6, "alpha": 0.9})

    for k, (x, year) in enumerate(zip(xs, years)):
        ax.text(x, -150, str(year), ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
        for c in COLORS:
            v = area[k][T.NAMES.index(c)]
            ax.add_patch(Rectangle((x - w, tops[c][k]), 2 * w, v, fc=COLORS[c], lw=0, zorder=5))
            mid = tops[c][k] + v / 2
            value = f"{v:,.0f} km² ({100 * v / total:.1f}%)"
            if k == 1:
                inside = c in UPPER
                ax.text(x, mid if inside else tops[c][k] - 15, f"{v:,.0f}", ha="center",
                        va="center" if inside else "bottom", fontsize=9, zorder=7, color=INK,
                        bbox={"fc": "white", "ec": "none", "pad": 1.4, "alpha": 0.9} if inside else None)
            else:
                ha, dx = ("right", -w - 0.02) if k == 0 else ("left", w + 0.02)
                ax.text(x + dx, mid, f"{LABELS[c]}\n{value}" if c in UPPER else f"{LABELS[c]}: {value}", ha=ha, va="center", fontsize=9.5, color=INK, linespacing=1.2)
    ax.set_xlim(-0.8, 2.8)
    ax.set_ylim(bottom, -420)
    ax.axis("off")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    return fig, drawn


def change_map(px, folder, resolution=60):
    """Two panels (2000-2010 and 2010-2022) with the main transitions, in UTM 23S (EPSG:31983)."""
    idx = {n: i for i, n in enumerate(T.NAMES)}
    colors = [COLORS["farming"], COLORS["natural"], COLORS["urban"], COLORS["forest_plantation"], "#6b6b6b", "#dcdcdc"]
    mun = gpd.read_file(folder / "municipalities_2022.gpkg").to_crs(31983)
    h, w = px["inside"].shape
    b = (px["transform"].c, px["transform"].f + h * px["transform"].e,
         px["transform"].c + w * px["transform"].a, px["transform"].f)
    tr, tw, th = calculate_default_transform(px["crs"], "EPSG:31983", w, h, *b, resolution=resolution)
    extent = np.array([tr.c, tr.c + tw * tr.a, tr.f + th * tr.e, tr.f]) / 1000

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), facecolor="white")
    for ax, (first, last) in zip(axes, T.PERIODS):
        a, z = px["class"][first], px["class"][last]
        nat, agr, urb, silv = (idx[n] for n in ("natural", "farming", "urban", "forest_plantation"))
        # Map codes (first rule that applies): 6 urban at both dates, 0 no change (left blank), 1 natural ->
        # farming, 2 farming -> natural, 3 became urban, 4 became forest plantation, 5 other change.
        code = np.select([(a == urb) & (z == urb), a == z, (a == nat) & (z == agr), (a == agr) & (z == nat), z == urb,
                          z == silv], [6, 0, 1, 2, 3, 4], 5).astype("uint8")
        grid, out = np.zeros((h, w), "uint8"), np.zeros((th, tw), "uint8")
        grid[px["inside"]] = code
        # Reproject from the MapBiomas grid (degrees) to UTM 23S at 60 m for display only (nearest neighbour,
        # so no class is invented); all areas are computed on the original grid.
        reproject(grid, out, src_transform=px["transform"], src_crs=px["crs"], dst_transform=tr,
                  dst_crs="EPSG:31983", resampling=Resampling.nearest)
        ax.imshow(np.ma.masked_equal(out, 0), cmap=ListedColormap(colors), vmin=0.5, vmax=6.5, extent=extent,
                  interpolation="nearest")
        mun.assign(geometry=mun.scale(0.001, 0.001, origin=(0, 0))).boundary.plot(ax=ax, color="#9a9a9a", lw=0.4)
        ax.set_title(f"{first}–{last}", fontsize=12, fontweight="bold", color=INK)
        ax.set_aspect("equal")
        ax.axis("off")
        x, y = extent[1] - 32, extent[2] + 5
        ax.plot([x, x + 20], [y, y], color=INK, lw=2)
        ax.text(x + 10, y + 1.2, "20 km", ha="center", va="bottom", fontsize=9, color=INK)
        x, y = extent[0] + 6, extent[3] - 12
        ax.annotate("", (x, y + 9), (x, y), arrowprops={"arrowstyle": "-|>", "color": INK})
        ax.text(x, y - 0.5, "N", ha="center", va="top", fontsize=11, color=INK)
    fig.legend(handles=[Patch(fc=c, label=l) for c, l in zip(colors, MAP_LABELS)], loc="lower center", ncol=3,
               frameon=False, fontsize=10)
    fig.subplots_adjust(0.01, 0.13, 0.99, 0.94, wspace=0.02)
    return fig
