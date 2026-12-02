"""Parse Molmo2 pointing/tracking output without importing torch.

The regexes are the ones in ../molmo_runner.py (copied from the official Molmo2 model card).
Coordinates in the model output are integers scaled to 0..1000 of the image width/height:
    <points coords="1 1 930 446">filing cabinet.</points>           one image, one point
    <points coords="1 1 074 770 2 274 670">wheels</points>          one image, two points
    <tracks coords="0.0 1 838 494;0.5 1 841 492">red tie</tracks>   video: "<t seconds> <id> <x> <y>"
"""
from __future__ import annotations

import re

COORD_REGEX = re.compile(r"<(?:points|tracks).*? coords=\"([0-9\t:;, .]+)\"/?>")
FRAME_REGEX = re.compile(r"(?:^|\t|:|,|;)([0-9\.]+) ([0-9\. ]+)")
POINTS_REGEX = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")

POINT_PREFIX = '<points coords="1 1 '   # forced answer prefix: only the numbers are decoded
COORDS_CLOSE = '">'                      # the coords attribute is closed: every point is known


def close_truncated(text: str) -> str:
    """Make output cut at the stop string parseable: '<points coords="1 1 930 446' -> '...446">'."""
    i = text.rfind('coords="')
    if i >= 0 and '"' not in text[i + len('coords="'):]:
        return text.rstrip(" ;") + '">'
    return text


def parse_points(text: str, width: float, height: float) -> list[dict]:
    """[{id, point_id, x, y, x_norm, y_norm}] in pixels of a width x height image.

    id is the image index (1) for a still image and the timestamp in seconds for video."""
    out = []
    for coord in COORD_REGEX.finditer(close_truncated(text)):
        for grp in FRAME_REGEX.finditer(coord.group(1)):
            fid = float(grp.group(1))
            for m in POINTS_REGEX.finditer(grp.group(2)):
                xn, yn = float(m.group(2)) / 1000, float(m.group(3)) / 1000
                if 0 <= xn <= 1 and 0 <= yn <= 1:
                    out.append({"id": fid, "point_id": int(m.group(1)), "x": round(xn * width, 1),
                                "y": round(yn * height, 1), "x_norm": round(xn, 4), "y_norm": round(yn, 4)})
    return out


def label_of(text: str) -> str | None:
    """'<points coords="...">filing cabinet.</points>' -> 'filing cabinet.'"""
    m = re.search(r'">([^<]*)</(?:points|tracks)>', text)
    return m.group(1).strip() if m else None
