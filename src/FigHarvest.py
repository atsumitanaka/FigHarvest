# -*- coding: utf-8 -*-
"""
LineFormer Streamlit App
Chart line data extraction using LineFormer.
Automatic axis detection using ChartDete + OCR.
Output compatible with StarryDigitizer and WebPlotDigitizer formats.
"""

from __future__ import annotations

import sys
import os

# Project root is parent of src/
_src_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_src_dir)

# Add ChartDete submodule to path FIRST (highest priority for custom mmdet models)
sys.path.insert(0, os.path.join(_project_root, 'submodules', 'chartdete'))

# Add lineformer submodule to path
sys.path.insert(0, os.path.join(_project_root, 'submodules', 'lineformer'))

# Import mmdet (uses ChartDete's mmdet which includes custom models like
# CascadeRoIHead_LGF). Wrapped in try/except so the app still boots on
# machines without torch+mmcv-full (e.g. starryai: no GPU, Streamlit-only
# deploy). LineFormer / ChartDete / Scatter tabs then short-circuit via
# _load_models() returning (None, None) and warn the user instead of
# crashing on boot. The "📄 Paper → wpd-auto" tab does not need mmdet.
try:
    import mmdet  # noqa: F401
    from mmdet.models.roi_heads.cascade_roi_head_LGF import CascadeRoIHead_LGF  # noqa: F401
    _MMDET_AVAILABLE = True
    _MMDET_ERROR = None
except Exception as _mmdet_e:  # noqa: BLE001
    _MMDET_AVAILABLE = False
    _MMDET_ERROR = str(_mmdet_e)

# Add src to path for local imports
sys.path.insert(0, _src_dir)

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import hashlib
import copy
import json
import io
import base64
import zipfile
import tarfile
from datetime import datetime

try:
    import plotly.graph_objects as go
    from streamlit_plotly_events import plotly_events
    PLOTLY_EVENTS_AVAILABLE = True
except Exception:  # noqa: BLE001
    PLOTLY_EVENTS_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="FigHarvest",
    page_icon="🌾",
    layout="wide"
)


@st.cache_resource
def load_lineformer_model():
    """Load LineFormer model (cached)."""
    import infer

    # Model weights in models/, config in submodules/lineformer/
    CKPT = os.path.join(_project_root, "models", "iter_3000.pth")
    CONFIG = os.path.join(_project_root, "submodules", "lineformer", "lineformer_swin_t_config.py")
    DEVICE = "cpu"

    infer.load_model(CONFIG, CKPT, DEVICE)
    return infer


@st.cache_resource
def load_chartdete_model():
    """Load ChartDete model for axis detection (cached)."""
    import chartdete_infer
    chartdete_infer.load_chartdete_model(device='cpu')
    return chartdete_infer


def detect_axis_calibration(chartdete_module, img):
    """
    Detect chart elements and extract axis calibration using ChartDete + OCR.

    Returns:
        axis_config: dict with calibration data or None
        detections: raw detection results
        ocr_results: OCR results for labels
    """
    # Run ChartDete detection
    detections = chartdete_module.detect_chart_elements(img, score_thr=0.3)

    # Get axis info with OCR
    axis_info = chartdete_module.get_axis_info(detections, img=img, with_ocr=True)

    calibration = axis_info.get('calibration')
    ocr_results = axis_info.get('ocr_results', {})

    if calibration is None:
        return None, detections, ocr_results

    # Convert calibration to axis_config format
    # For x-axis: use xlabel center positions (x pixel, fixed y at label position)
    # For y-axis: use ylabel center positions (fixed x at label position, y pixel)
    axis_config = None

    has_x = 'x1_pixel' in calibration and 'x2_pixel' in calibration
    has_y = 'y1_pixel' in calibration and 'y2_pixel' in calibration

    if has_x and has_y:
        # Get plot_area to determine y position for x-axis calibration points
        plot_area = axis_info.get('plot_area')

        if plot_area:
            # x calibration: use bottom of plot area for y
            x_calib_y = plot_area[3]  # y2 of plot_area (bottom)
            # y calibration: use left of plot area for x
            y_calib_x = plot_area[0]  # x1 of plot_area (left)
        else:
            # Fallback: use image dimensions
            x_calib_y = img.shape[0] * 0.9
            y_calib_x = img.shape[1] * 0.1

        # Note: In calibration from OCR:
        #   y1_pixel/y1_value = top label (higher Y pixel, but could be higher or lower value)
        #   y2_pixel/y2_value = bottom label (lower Y pixel)
        # In StarryDigitizer/WPD format:
        #   y1 = bottom point (lower Y pixel = higher on screen)
        #   y2 = top point (higher Y pixel = lower on screen)
        # So we swap y1 and y2 from OCR calibration

        axis_config = {
            # X axis calibration points (at bottom of chart)
            "x1_px": calibration['x1_pixel'],
            "x1_py": x_calib_y,
            "x1_val": calibration['x1_value'],
            "x2_px": calibration['x2_pixel'],
            "x2_py": x_calib_y,
            "x2_val": calibration['x2_value'],
            # Y axis calibration points (at left of chart)
            # y1 = bottom (higher pixel Y), y2 = top (lower pixel Y)
            "y1_px": y_calib_x,
            "y1_py": calibration['y2_pixel'],  # bottom label
            "y1_val": calibration['y2_value'],
            "y2_px": y_calib_x,
            "y2_py": calibration['y1_pixel'],  # top label
            "y2_val": calibration['y1_value'],
            "xIsLogScale": False,
            "yIsLogScale": False,
        }

    return axis_config, detections, ocr_results


def downsample_points(points, mode, fixed_step, max_points):
    """Downsample points based on mode."""
    if len(points) <= 1:
        return points

    if mode == "none":
        return points
    elif mode == "fixed":
        return points[::fixed_step]
    elif mode == "max_points":
        if len(points) <= max_points:
            return points
        step = max(1, len(points) // max_points)
        return points[::step]

    return points


def sort_data_series(data_series, sort_mode):
    """Sort data series based on the specified mode."""
    if sort_mode == "original" or len(data_series) == 0:
        return data_series

    if sort_mode == "mean_y_desc":
        # Sort by mean Y descending (higher Y value = lower on screen in image coords)
        # For chart interpretation: lower Y pixel = higher value, so desc means high→low value
        return sorted(data_series, key=lambda s: np.mean([pt[1] for pt in s["points"]]))
    elif sort_mode == "mean_y_asc":
        # Sort by mean Y ascending
        return sorted(data_series, key=lambda s: np.mean([pt[1] for pt in s["points"]]), reverse=True)

    return data_series


def extract_lines(infer_module, img, downsample_mode, fixed_step, max_points,
                  mask_extend_px=0):
    """Extract line data from image.

    mask_extend_px: horizontally dilate each line mask by this many pixels
      before extracting the centerline. LineFormer masks often stop a few
      pixels short of a curve's true endpoints, which after axis calibration
      shows up as "the first data point is at X=305 instead of 300". A small
      horizontal dilation (~3–10 px) recovers those edge pixels without
      merging separate lines vertically.
    """
    # return_masks=True lets us bypass the fixed centerline extraction inside
    # LineFormer and apply optional mask dilation before recomputing it.
    _, inst_masks = infer_module.get_dataseries(
        img, to_clean=False, return_masks=True,
    )

    data_series = []
    for line_mask in inst_masks:
        if line_mask is None:
            continue
        if mask_extend_px > 0:
            # Horizontal-only kernel: expands the mask left/right by
            # `mask_extend_px` on each side without bleeding vertically.
            kernel = np.ones((1, 2 * int(mask_extend_px) + 1), np.uint8)
            line_mask = cv2.dilate(line_mask.astype(np.uint8), kernel)
        ys, xs = np.nonzero(line_mask)
        if len(xs) == 0:
            continue
        x_to_ys = {}
        for x, y in zip(xs, ys):
            x_to_ys.setdefault(int(x), []).append(int(y))
        sorted_xs = sorted(x_to_ys.keys())
        all_points = [[x, int(np.median(x_to_ys[x]))] for x in sorted_xs]
        points = downsample_points(
            all_points, downsample_mode, fixed_step, max_points,
        )
        data_series.append({"points": points})

    return data_series, inst_masks


def _pixel_to_data(px, py, axis_config):
    """Convert image pixel coords to data-space (x, y) using the calibration."""
    if not axis_config:
        return px, py
    x1p, x2p = float(axis_config['x1_px']), float(axis_config['x2_px'])
    y1p, y2p = float(axis_config['y1_py']), float(axis_config['y2_py'])
    x1v, x2v = float(axis_config['x1_val']), float(axis_config['x2_val'])
    y1v, y2v = float(axis_config['y1_val']), float(axis_config['y2_val'])
    dx_px = (x2p - x1p) or 1.0
    dy_px = (y2p - y1p) or 1.0
    x = x1v + (float(px) - x1p) * (x2v - x1v) / dx_px
    y = y1v + (float(py) - y1p) * (y2v - y1v) / dy_px
    return x, y


def _data_to_pixel(x, y, axis_config):
    """Inverse of _pixel_to_data — data-space (x, y) → image pixel coords."""
    if not axis_config:
        return float(x), float(y)
    x1p, x2p = float(axis_config['x1_px']), float(axis_config['x2_px'])
    y1p, y2p = float(axis_config['y1_py']), float(axis_config['y2_py'])
    x1v, x2v = float(axis_config['x1_val']), float(axis_config['x2_val'])
    y1v, y2v = float(axis_config['y1_val']), float(axis_config['y2_val'])
    dx_v = (x2v - x1v) or 1.0
    dy_v = (y2v - y1v) or 1.0
    px = x1p + (float(x) - x1v) * (x2p - x1p) / dx_v
    py = y1p + (float(y) - y1v) * (y2p - y1p) / dy_v
    return px, py


def resample_curves_by_x_grid(data_series, axis_config, x_step):
    """Replace each curve's points with values on a fixed X-data-space grid.

    Grid X values are aligned to multiples of `x_step` (e.g. 250, 300, 350 …
    for step=50), clipped to the curve's own X range, and Y values are
    linearly interpolated. Output points are converted back to pixel coords
    so the rest of the pipeline (display, XY table, StarryDigitizer export)
    keeps working unchanged.
    """
    if not axis_config or x_step <= 0:
        return data_series
    out = []
    for s in data_series:
        pts_px = s.get("points") or []
        if len(pts_px) < 2:
            out.append(s)
            continue
        # Curve in data space, sorted by X.
        pts_data = [_pixel_to_data(px, py, axis_config) for px, py in pts_px]
        pts_data.sort(key=lambda p: p[0])
        xs = np.array([p[0] for p in pts_data], dtype=float)
        ys = np.array([p[1] for p in pts_data], dtype=float)
        # Grid: first multiple of x_step ≥ min(xs), last multiple ≤ max(xs).
        # The -1e-9 / +1e-9 guards float noise so 300.0000001 ceils to 300
        # (not 350) and 399.9999999 floors to 400 (not 350).
        x_min_grid = np.ceil(xs.min() / x_step - 1e-9) * x_step
        x_max_grid = np.floor(xs.max() / x_step + 1e-9) * x_step
        if x_max_grid < x_min_grid:
            out.append(s)
            continue
        n = int(round((x_max_grid - x_min_grid) / x_step)) + 1
        xg = np.linspace(x_min_grid, x_max_grid, n)
        yg = np.interp(xg, xs, ys)
        # Store fractional pixel coords so the XY table (which does
        # pixel → data via _pixel_to_data) recovers the exact grid X
        # values instead of 298.9 / 349.7 after integer rounding.
        # draw_points_on_image casts to int on its own for cv2.drawMarker.
        new_points = []
        for xi, yi in zip(xg, yg):
            px, py = _data_to_pixel(float(xi), float(yi), axis_config)
            new_points.append([float(px), float(py)])
        new_s = dict(s)
        new_s["points"] = new_points
        out.append(new_s)
    return out


def draw_points_on_image(img, data_series, axis_config=None,
                         show_calibration=True, show_calibration_values=False,
                         show_line_numbers=False, highlight_idx=None,
                         line_indices=None, total_lines=None):
    """Draw extracted points on the image.

    line_indices: optional list mapping each entry of data_series back to its
      original line number (so filtering to one line keeps its color/number).
    total_lines: original series count, used to pick colors consistently.
    highlight_idx: if set, drawn line is emphasized (larger markers).
    """
    import line_utils

    result_img = img.copy()
    n = total_lines if total_lines is not None else len(data_series)
    palette = list(line_utils.get_distinct_colors(max(1, n)))
    markers = [
        cv2.MARKER_CROSS,
        cv2.MARKER_DIAMOND,
        cv2.MARKER_SQUARE,
        cv2.MARKER_TRIANGLE_UP,
        cv2.MARKER_TRIANGLE_DOWN,
        cv2.MARKER_STAR,
    ]

    for local_idx, series in enumerate(data_series):
        orig_idx = line_indices[local_idx] if line_indices is not None else local_idx
        color = palette[orig_idx % len(palette)]
        marker = markers[orig_idx % len(markers)]
        emph = (highlight_idx is not None and orig_idx == highlight_idx)
        size = 14 if emph else 8
        thick = 3 if emph else 2

        for pt in series["points"]:
            x, y = int(pt[0]), int(pt[1])
            cv2.drawMarker(result_img, (x, y), color, marker,
                           markerSize=size, thickness=thick)

        # Number label near the first point of the line.
        if show_line_numbers and series["points"]:
            fx, fy = int(series["points"][0][0]), int(series["points"][0][1])
            label = str(orig_idx + 1)
            H, W = result_img.shape[:2]
            fscale = max(0.5, min(W, H) / 1400.0)
            (tw, th), _bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                            fscale, 2)
            lx = max(2, min(W - tw - 2, fx + 6))
            ly = max(th + 2, min(H - 2, fy - 6))
            cv2.rectangle(result_img, (lx - 2, ly - th - 2),
                          (lx + tw + 2, ly + 2), (255, 255, 255), -1)
            cv2.rectangle(result_img, (lx - 2, ly - th - 2),
                          (lx + tw + 2, ly + 2), (0, 0, 0), 1)
            cv2.putText(result_img, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, fscale, color, 2, cv2.LINE_AA)

    # Draw axis calibration points if available
    if axis_config is not None and show_calibration:
        H, W = result_img.shape[:2]
        # Scale visual weight with image size but never so thin that dashes
        # disappear at web-display resolution.
        s = max(0.5, min(W, H) / 1200.0)
        calib_color = (255, 0, 255)
        outline_color = (0, 0, 0)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45 * s
        line_thick = max(2, int(round(2 * s)))    # axis dashes: keep visible
        text_thick = max(1, int(round(1.2 * s)))  # text remains lighter
        marker_r_outer = max(7, int(round(9 * s)))
        marker_r_inner = max(5, int(round(7 * s)))
        cross_arm = max(3, int(round(4 * s)))
        label_pad = max(2, int(round(3 * s)))

        def draw_text_with_bg(img, text, pos, color):
            (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, text_thick)
            x, y = pos
            x = max(label_pad, min(W - text_w - label_pad, x))
            y = max(text_h + label_pad, min(H - baseline - label_pad, y))
            cv2.rectangle(img, (x - label_pad, y - text_h - label_pad),
                          (x + text_w + label_pad, y + baseline + label_pad),
                          (255, 255, 255), -1)
            cv2.rectangle(img, (x - label_pad, y - text_h - label_pad),
                          (x + text_w + label_pad, y + baseline + label_pad),
                          outline_color, 1)
            cv2.putText(img, text, (x, y), font, font_scale, color, text_thick, cv2.LINE_AA)

        def draw_calib_point(img, x, y, color, label, side):
            # Marker only — the value labels obscure the printed tick numbers
            # in the corners of typical scientific plots. Turn on
            # show_calibration_values if you need them burned into the image.
            cv2.circle(img, (x, y), marker_r_outer, outline_color, 2)
            cv2.circle(img, (x, y), marker_r_inner, color, -1)
            cv2.line(img, (x - cross_arm, y), (x + cross_arm, y), outline_color, 2)
            cv2.line(img, (x, y - cross_arm), (x, y + cross_arm), outline_color, 2)
            if not show_calibration_values:
                return
            (tw, th), _bl = cv2.getTextSize(label, font, font_scale, text_thick)
            gap = max(6, int(round(8 * s)))
            if side == "left":
                lx = max(label_pad, x - marker_r_outer - gap - tw)
                ly = y + th // 2
            elif side == "right":
                lx = min(W - tw - label_pad, x + marker_r_outer + gap)
                ly = y + th // 2
            elif side == "above":
                lx = x - tw // 2
                ly = max(th + label_pad, y - marker_r_outer - gap)
            else:  # below
                lx = x - tw // 2
                ly = min(H - _bl - label_pad, y + marker_r_outer + gap + th)
            draw_text_with_bg(img, label, (lx, ly), color)

        x1_x, x1_y = int(axis_config['x1_px']), int(axis_config['x1_py'])
        x2_x, x2_y = int(axis_config['x2_px']), int(axis_config['x2_py'])
        y1_x, y1_y = int(axis_config['y1_px']), int(axis_config['y1_py'])
        y2_x, y2_y = int(axis_config['y2_px']), int(axis_config['y2_py'])

        # Dashed calibration axes — kept visible at any scale.
        dash_length = max(8, int(round(10 * s)))
        gap_length = max(4, int(round(5 * s)))
        for (ax1, ay1, ax2, ay2) in [(x1_x, x1_y, x2_x, x2_y),
                                     (y1_x, y1_y, y2_x, y2_y)]:
            dx, dy = ax2 - ax1, ay2 - ay1
            dist = max(1, int(np.sqrt(dx * dx + dy * dy)))
            for i in range(0, dist, dash_length + gap_length):
                sx = int(ax1 + dx * i / dist)
                sy = int(ay1 + dy * i / dist)
                ei = min(i + dash_length, dist)
                ex = int(ax1 + dx * ei / dist)
                ey = int(ay1 + dy * ei / dist)
                cv2.line(result_img, (sx, sy), (ex, ey), calib_color, line_thick)

        # Compact labels (drop the "X1="/"Y1=" prefix — the position tells you which)
        def _fmt(v):
            try:
                fv = float(v)
                return f"{fv:g}"
            except (TypeError, ValueError):
                return str(v)
        draw_calib_point(result_img, x1_x, x1_y, calib_color,
                         _fmt(axis_config['x1_val']), "below")
        draw_calib_point(result_img, x2_x, x2_y, calib_color,
                         _fmt(axis_config['x2_val']), "below")
        draw_calib_point(result_img, y1_x, y1_y, calib_color,
                         _fmt(axis_config['y1_val']), "left")
        draw_calib_point(result_img, y2_x, y2_y, calib_color,
                         _fmt(axis_config['y2_val']), "left")

    return result_img


def convert_to_starry_digitizer_format(data_series, img_shape, axis_config=None):
    """
    Convert LineFormer output to StarryDigitizer project.json format.

    axis_config: dict with x1, x2, y1, y2 pixel coordinates and values
    """
    timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    # Default axis set (user needs to calibrate in StarryDigitizer)
    if axis_config is None:
        # Use image corners as default
        axis_set = {
            "id": 1,
            "name": "XY Axes 1",
            "x1": {
                "name": "x1",
                "value": 0,
                "coord": {"xPx": 0, "yPx": float(img_shape[0])}
            },
            "x2": {
                "name": "x2",
                "value": 100,
                "coord": {"xPx": float(img_shape[1]), "yPx": float(img_shape[0])}
            },
            "y1": {
                "name": "y1",
                "value": 0,
                "coord": {"xPx": 0, "yPx": float(img_shape[0])}
            },
            "y2": {
                "name": "y2",
                "value": 100,
                "coord": {"xPx": 0, "yPx": 0}
            },
            "xIsLogScale": False,
            "yIsLogScale": False,
            "considerGraphTilt": False,
            "pointMode": 0,
            "isVisible": True
        }
    else:
        axis_set = {
            "id": 1,
            "name": "XY Axes 1",
            "x1": {
                "name": "x1",
                "value": axis_config["x1_val"],
                "coord": {"xPx": axis_config["x1_px"], "yPx": axis_config["x1_py"]}
            },
            "x2": {
                "name": "x2",
                "value": axis_config["x2_val"],
                "coord": {"xPx": axis_config["x2_px"], "yPx": axis_config["x2_py"]}
            },
            "y1": {
                "name": "y1",
                "value": axis_config["y1_val"],
                "coord": {"xPx": axis_config["y1_px"], "yPx": axis_config["y1_py"]}
            },
            "y2": {
                "name": "y2",
                "value": axis_config["y2_val"],
                "coord": {"xPx": axis_config["y2_px"], "yPx": axis_config["y2_py"]}
            },
            "xIsLogScale": axis_config.get("xIsLogScale", False),
            "yIsLogScale": axis_config.get("yIsLogScale", False),
            "considerGraphTilt": False,
            "pointMode": 0,
            "isVisible": True
        }

    # Convert datasets
    datasets = []

    # Add empty dataset 1 (StarryDigitizer convention)
    datasets.append({
        "id": 1,
        "name": "dataset 1",
        "axisSetId": 1,
        "points": [],
        "visiblePointIds": [],
        "manuallyAddedPointIds": []
    })

    # Add extracted lines
    for idx, series in enumerate(data_series):
        points = []
        visible_ids = []
        for pt_idx, pt in enumerate(series["points"]):
            pt_id = pt_idx + 1
            points.append({
                "id": pt_id,
                "xPx": float(pt[0]),
                "yPx": float(pt[1])
            })
            visible_ids.append(pt_id)

        datasets.append({
            "id": idx + 2,  # Start from 2 (1 is empty dataset)
            "name": f"Line {idx + 1}",
            "axisSetId": 1,
            "points": points,
            "visiblePointIds": visible_ids,
            "manuallyAddedPointIds": []
        })

    project = {
        "version": "1.11.2",
        "timestamp": timestamp,
        "axisSets": [axis_set],
        "activeAxisSetId": 1,
        "datasets": datasets,
        "activeDatasetId": len(datasets),
        "canvasHandler": {
            "scale": 1.0,
            "manualMode": 0
        }
    }

    return project


def create_starry_digitizer_zip(img, project_json):
    """
    Create a ZIP file containing image.png and project.json
    for StarryDigitizer import.
    """
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Add image.png
        _, img_encoded = cv2.imencode('.png', img)
        zf.writestr('image.png', img_encoded.tobytes())

        # Add project.json
        json_str = json.dumps(project_json, indent=2, ensure_ascii=False)
        zf.writestr('project.json', json_str.encode('utf-8'))

    zip_buffer.seek(0)
    return zip_buffer


def convert_to_wpd_format(data_series, img_shape, axis_config=None):
    """
    Convert LineFormer output to WebPlotDigitizer JSON format.

    This format can be loaded in WebPlotDigitizer after loading the image.
    """
    # Default calibration points (user needs to recalibrate in WPD)
    if axis_config is None:
        calibration_points = [
            {"px": 0.0, "py": float(img_shape[0]), "dx": "0", "dy": "0", "dz": None},
            {"px": float(img_shape[1]), "py": float(img_shape[0]), "dx": "100", "dy": "0", "dz": None},
            {"px": 0.0, "py": float(img_shape[0]), "dx": "0", "dy": "0", "dz": None},
            {"px": 0.0, "py": 0.0, "dx": "0", "dy": "100", "dz": None}
        ]
        is_log_x = False
        is_log_y = False
    else:
        calibration_points = [
            {"px": axis_config["x1_px"], "py": axis_config["x1_py"],
             "dx": str(axis_config["x1_val"]), "dy": str(axis_config["y1_val"]), "dz": None},
            {"px": axis_config["x2_px"], "py": axis_config["x2_py"],
             "dx": str(axis_config["x2_val"]), "dy": str(axis_config["y1_val"]), "dz": None},
            {"px": axis_config["y1_px"], "py": axis_config["y1_py"],
             "dx": str(axis_config["x1_val"]), "dy": str(axis_config["y1_val"]), "dz": None},
            {"px": axis_config["y2_px"], "py": axis_config["y2_py"],
             "dx": str(axis_config["x1_val"]), "dy": str(axis_config["y2_val"]), "dz": None}
        ]
        is_log_x = axis_config.get("xIsLogScale", False)
        is_log_y = axis_config.get("yIsLogScale", False)

    axes_coll = [{
        "name": "XY",
        "type": "XYAxes",
        "isLogX": is_log_x,
        "isLogY": is_log_y,
        "noRotation": False,
        "calibrationPoints": calibration_points
    }]

    # Convert datasets
    dataset_coll = []

    # Add empty default dataset (WPD convention)
    dataset_coll.append({
        "name": "Default Dataset",
        "axesName": "XY",
        "colorRGB": [200, 0, 0, 255],
        "metadataKeys": [],
        "data": [],
        "autoDetectionData": None
    })

    # Add extracted lines
    for idx, series in enumerate(data_series):
        data_points = []
        for pt in series["points"]:
            # WPD format: x, y are pixel coords, value is [realX, realY] (null if not calibrated)
            data_points.append({
                "x": float(pt[0]),
                "y": float(pt[1]),
                "value": None  # Will be calculated by WPD after calibration
            })

        dataset_coll.append({
            "name": f"Dataset {idx + 1}",
            "axesName": "XY",
            "colorRGB": [200, 0, 0, 255],
            "metadataKeys": [],
            "data": data_points,
            "autoDetectionData": None
        })

    wpd_json = {
        "version": [4, 2],
        "axesColl": axes_coll,
        "datasetColl": dataset_coll,
        "measurementColl": []
    }

    return wpd_json


def create_wpd_tar(img, wpd_json, project_name="project"):
    """
    Create a TAR file for WebPlotDigitizer import.

    WPD expects TAR structure:
      projectName/
      projectName/info.json
      projectName/wpd.json
      projectName/image.png
    """
    import time
    tar_buffer = io.BytesIO()
    mtime = time.time()

    with tarfile.open(fileobj=tar_buffer, mode='w') as tf:
        # Add project folder
        folder_info = tarfile.TarInfo(name=f'{project_name}/')
        folder_info.type = tarfile.DIRTYPE
        folder_info.mtime = mtime
        tf.addfile(folder_info)

        # Add info.json
        info_json = {
            "version": [4, 0],
            "json": "wpd.json",
            "images": ["image.png"]
        }
        info_bytes = json.dumps(info_json, ensure_ascii=False).encode('utf-8')
        info_tarinfo = tarfile.TarInfo(name=f'{project_name}/info.json')
        info_tarinfo.size = len(info_bytes)
        info_tarinfo.mtime = mtime
        tf.addfile(info_tarinfo, io.BytesIO(info_bytes))

        # Add wpd.json
        wpd_bytes = json.dumps(wpd_json, ensure_ascii=False).encode('utf-8')
        wpd_tarinfo = tarfile.TarInfo(name=f'{project_name}/wpd.json')
        wpd_tarinfo.size = len(wpd_bytes)
        wpd_tarinfo.mtime = mtime
        tf.addfile(wpd_tarinfo, io.BytesIO(wpd_bytes))

        # Add image.png
        _, img_encoded = cv2.imencode('.png', img)
        img_bytes = img_encoded.tobytes()
        img_tarinfo = tarfile.TarInfo(name=f'{project_name}/image.png')
        img_tarinfo.size = len(img_bytes)
        img_tarinfo.mtime = mtime
        tf.addfile(img_tarinfo, io.BytesIO(img_bytes))

    tar_buffer.seek(0)
    return tar_buffer


def _remote_user_from_header() -> str | None:
    """Return the authenticated username from the X-Remote-User HTTP
    header (set by Nginx from $remote_user after Basic auth), or None
    when the header is absent (local dev / direct access to 127.0.0.1).
    Sanitized to the same slug alphabet used for DB filenames.
    """
    import re as _re_h
    try:
        raw = st.context.headers.get("X-Remote-User") or ""
    except Exception:
        return None
    raw = raw.strip()
    if not raw:
        return None
    slug = _re_h.sub(r"[^A-Za-z0-9_\-]+", "-", raw)[:40].strip("-")
    return slug or None


def _render_user_sidebar():
    """Per-user session name. When Nginx passes an authenticated user
    via X-Remote-User (shared VPS deployment), lock the sidebar to that
    identity so nobody can masquerade as a different curator by typing
    another slug. In local / dev runs with no such header, keep the
    self-declared text input so the curator can still switch between
    their own DB files.
    """
    import re as _re_u
    st.sidebar.header("👤 User")

    _header_user = _remote_user_from_header()

    if _header_user:
        st.sidebar.caption(
            "🔒 Login set by Nginx Basic auth (X-Remote-User). "
            "Can't be changed from here."
        )
        st.sidebar.text_input(
            "Login user", value=_header_user,
            key="_ald_user_input",
            disabled=True,
            help="Authenticated ID. Used for the DB filename and audit log.",
        )
        # Logout: navigate current tab to /logout (an Nginx-served page
        # that tries to invalidate the browser's cached Basic creds).
        # Styled as a sidebar-wide button via st.markdown anchor since
        # st.link_button opens a new tab by default.
        st.sidebar.markdown(
            '<a href="/logout" target="_self" '
            'style="display:block;text-align:center;padding:0.4em 0.8em;'
            'margin-top:0.5em;border:1px solid #ccc;border-radius:0.4em;'
            'background:#fafafa;color:#333;text-decoration:none;'
            'font-size:0.88em;">🚪 Logout</a>',
            unsafe_allow_html=True,
        )
        slug = _header_user
    else:
        st.sidebar.caption(
            "Match this with your wpd-auto Signed-in-as. "
            "Anyone running with the same name shares the same local DB."
        )
        _default = (st.session_state.get("_ald_user")
                    or os.environ.get("ALD_USER")
                    or os.environ.get("USER")
                    or "atsumitanaka")
        name = st.sidebar.text_input(
            "Session user name", value=_default,
            key="_ald_user_input",
            help="Letters / digits / _ / - only. Used as the DB filename.",
        )
        slug = _re_u.sub(r"[^A-Za-z0-9_\-]+", "-", (name or "guest").strip())[:40]
        slug = slug.strip("-") or "guest"
    st.session_state["_ald_user"] = slug
    st.sidebar.caption(
        f"DB: `~/Documents/FigHarvest/{slug}.duckdb`"
    )

    # ── Private GitHub mirror ────────────────────────────────────────
    # Push the per-paper session_cache (KMDS JSON, pulled df, pids,
    # labels, meta) into a private repo so the curator can reopen
    # papers from any machine and keep an audit log via commit history.
    # Repo + PAT live only in this browser session — never written to
    # disk. Rolled back to an opt-in collapsed expander because team
    # consolidation will happen on starryai (NIMS WS) once that
    # migration lands — until then local session_cache is the source
    # of truth and the GitHub mirror is just a personal convenience.
    st.sidebar.divider()
    with st.sidebar.expander(
            "☁️ GitHub backup (optional)", expanded=False):
        st.caption(
            "**Logs will eventually consolidate on starryai (NIMS WS).** "
            "Until then, use this only if you want a personal backup "
            "mirrored to your own private repo."
        )
        _gh_repo = st.text_input(
            "repo (owner/name)",
            value=st.session_state.get("_github_repo", ""),
            key="_github_repo",
            placeholder="atsumitanaka/figharvest-backup",
            help="Private repo recommended. Push only writes under "
                 "`user/<session-user>/<doi>/...`.",
        )
        _gh_pat = st.text_input(
            "Personal Access Token",
            value=st.session_state.get("_github_pat", ""),
            key="_github_pat",
            type="password",
            help="Scope: repo (private repo write). Kept only in this "
                 "session, never written to disk.",
        )
        st.checkbox(
            "Enable auto backup",
            value=st.session_state.get("_github_sync_enabled", False),
            key="_github_sync_enabled",
            help="When on, pushes an incremental backup after KMDS extract, "
                 "Pull, and label edits.",
        )
        _gh_last = st.session_state.get("_github_last_sync") or {}
        if _gh_last:
            _st_last = _gh_last.get("status")
            _icon = "✅" if _st_last == "ok" else ("⚠️" if _st_last == "partial"
                                                    else "❌")
            st.caption(
                f"Last sync: {_icon} `{_gh_last.get('path','')}` "
                f"({_gh_last.get('when','')[:19]})"
            )
        _gh_test = st.button(":material/check_circle: Test connection",
                             key="_github_sync_test",
                             use_container_width=True)
        if _gh_test:
            if not _gh_repo or not _gh_pat:
                st.caption("⚠️ Enter both repo and PAT.")
            else:
                import github_sync as _ghs
                res = _ghs.test_access(_gh_repo.strip(),
                                         _gh_pat.strip())
                if res["status"] == "ok":
                    _priv = res.get("private")
                    _icon = "🔒" if _priv else "⚠️ public"
                    st.caption(
                        f"✅ Connected: `{res.get('full_name')}` "
                        f"({_icon}, default `{res.get('default_branch')}`)"
                    )
                else:
                    st.caption(f"❌ {res['reason']}")


def _current_user() -> str:
    # Prefer the authenticated Nginx header so DB path / audit log can
    # be resolved even before the sidebar has rendered on first run.
    _hdr = _remote_user_from_header()
    if _hdr:
        return _hdr
    return st.session_state.get("_ald_user", "guest")


# Keep DBs under ~/Documents/FigHarvest/ so Finder shows them without
# having to toggle hidden files. Per-user filename inside the folder,
# one DB per self-declared user.
ALD_DB_DIR = os.path.expanduser("~/Documents/FigHarvest")


def _user_db_path() -> str:
    """Per-user DuckDB file at ~/Documents/FigHarvest/<slug>.duckdb.
    The folder is created on first access so no manual setup is needed.
    Shared starryai deployment uses one file per self-declared user
    there; local personal use gets its own file in the same folder."""
    os.makedirs(ALD_DB_DIR, exist_ok=True)
    return os.path.join(ALD_DB_DIR, f"{_current_user()}.duckdb")


# ── PDF-hash keyed session cache ──────────────────────────────────────
# Streamlit's session_state is cleared on every reload / server restart
# so without a cache every Fig label the curator types, every KMDS
# extraction and every pull from wpd-auto is lost on reload. Persist the
# safe-to-serialize chunks to ~/Documents/FigHarvest/session_cache so
# re-uploading the same PDF restores "where we left off". The wpd-auto
# server itself already holds the actual plot corrections keyed by the
# project_ids we save here, so this cache is what reconnects FigHarvest
# to that work.

_SESSION_CACHE_KEYS = (
    "paper_claudeproj_json_text",
    "paper_ai_raw",
    "paper_ai_provider_used",
    "paper_ai_model_used",
    "paper_ai_elapsed",
    "paper_ai_stop_reason",
    "paper_ai_output_tokens",
    "paper_wpda_pids",
    "paper_wpda_lbl_overrides",
    "paper_wpda_fig_tag_map",
    "paper_wpda_multi_sel",
    "paper_wpda_series_overrides",
    "paper_wpda_series_meta",
    "paper_wpda_pdf_name",
)


def _session_cache_dir() -> str:
    # Namespace by the sidebar user so each curator's cached pids
    # (X-WPD-User scoped on NIMS backend) and manual labels can't bleed
    # across accounts even when two people process the same PDF.
    d = os.path.join(ALD_DB_DIR, "session_cache", _current_user())
    os.makedirs(d, exist_ok=True)
    return d


def _pdf_hash(pdf_bytes: bytes) -> str:
    """16-char sha256 prefix — short enough for a filename, long
    enough to avoid collisions between papers in practice."""
    if not pdf_bytes:
        return ""
    import hashlib as _hashlib
    return _hashlib.sha256(pdf_bytes).hexdigest()[:16]


def _session_cache_path(pdf_hash: str) -> str:
    return os.path.join(_session_cache_dir(), f"{pdf_hash}.json")


def _save_session_cache(ss, pdf_bytes: bytes) -> None:
    """Write the FigHarvest-side state for this PDF to disk.

    Silently drops keys that fail JSON encoding (DataFrames are handled
    explicitly below; anything else that would raise is skipped rather
    than crashing the UI mid-flow).
    """
    h = _pdf_hash(pdf_bytes)
    if not h:
        return
    payload = {}
    try:
        import pandas as _pd_sc
    except Exception:
        _pd_sc = None
    for k in _SESSION_CACHE_KEYS:
        if k not in ss:
            continue
        v = ss[k]
        if _pd_sc is not None and isinstance(v, _pd_sc.DataFrame):
            v = v.to_dict(orient="list")
        payload[k] = v
    # Pulled df kept separately so load can reconstruct it as a frame.
    if _pd_sc is not None:
        df = ss.get("paper_wpda_pulled_df")
        if isinstance(df, _pd_sc.DataFrame):
            payload["paper_wpda_pulled_df"] = df.to_dict(orient="list")
    try:
        import json as _json_sc
        with open(_session_cache_path(h), "w", encoding="utf-8") as f:
            _json_sc.dump(payload, f, ensure_ascii=False, default=str)
    except Exception:
        pass

    # Optional: mirror the same state into a private GitHub repo. Only
    # runs when the curator enabled it + supplied repo + PAT in the
    # sidebar. Failure is non-fatal — local cache is always primary.
    _mirror_to_github(ss, pdf_bytes, h, payload)


def _mirror_to_github(ss, pdf_bytes: bytes, pdf_hash: str,
                      cache_payload: dict) -> None:
    """Push per-paper files to the configured private GitHub repo.

    File layout under `<user>/<doi_or_hash>/`:
      kmds.json        — extracted KMDS as pretty JSON
      pulled_data.csv  — wpd-auto pulled dataframe (CSV)
      session.json     — labels, pids, multi_sel, fig_tag_map
      meta.json        — doi, title, pdf_name, pdf_hash, last_updated
    """
    if not ss.get("_github_sync_enabled"):
        return
    repo = (ss.get("_github_repo") or "").strip()
    pat = (ss.get("_github_pat") or "").strip()
    if not repo or not pat:
        return
    try:
        import github_sync as _ghs
    except Exception:
        return

    import datetime as _dt_gh
    import json as _json_gh

    # Dig DOI + title out of the KMDS JSON so the GitHub folder name
    # reads like "10.1016_j.jmst.2026.07.117" instead of a hex hash.
    doi = None
    title = None
    kmds_raw = ss.get("paper_claudeproj_json_text") or ""
    if kmds_raw.strip():
        try:
            kmds = _json_gh.loads(kmds_raw)
            pub = (kmds.get("metadata") or {}).get("publication") or kmds
            doi = (pub.get("DOI") or pub.get("doi")
                   or kmds.get("DOI") or kmds.get("doi"))
            title = (pub.get("title") or kmds.get("title"))
            if isinstance(title, list) and title:
                title = title[0]
        except Exception:
            pass

    files: dict[str, bytes] = {}

    # paper.pdf — only when the license allows redistribution. CC BY
    # and CC0 are safe for private-repo storage; closed-access PDFs
    # live only in local session_state and the curator's own machine.
    # Publisher TOS forbids even "sharing with colleagues" for most
    # closed papers, so skipping them is a hard requirement.
    if doi and pdf_bytes:
        try:
            from license_utils import (_crossref_license,
                                       OA_FREE_STATUSES)
            _lic = _crossref_license(doi.strip())
            if _lic.get("status") in OA_FREE_STATUSES:
                files["paper.pdf"] = pdf_bytes
        except Exception:
            # CrossRef hiccup: fail closed (don't push the PDF).
            pass

    # kmds.json — pretty-printed so diffs are readable in GitHub UI.
    if kmds_raw.strip():
        try:
            pretty = _json_gh.dumps(
                _json_gh.loads(kmds_raw),
                ensure_ascii=False, indent=2, sort_keys=False,
            )
            files["kmds.json"] = pretty.encode("utf-8")
        except Exception:
            # Fall back to raw text if parse fails.
            files["kmds.json"] = kmds_raw.encode("utf-8")

    # pulled_data.csv — CSV so it opens in Excel / GitHub previewer.
    try:
        import pandas as _pd_gh
        df = ss.get("paper_wpda_pulled_df")
        if isinstance(df, _pd_gh.DataFrame) and not df.empty:
            files["pulled_data.csv"] = df.to_csv(
                index=False, lineterminator="\n").encode("utf-8")
    except Exception:
        pass

    # session.json — everything else from cache_payload except kmds
    # and the DataFrame we already serialized specially.
    _sess = {k: v for k, v in cache_payload.items()
             if k not in ("paper_claudeproj_json_text",
                           "paper_ai_raw",
                           "paper_wpda_pulled_df")}
    try:
        files["session.json"] = _json_gh.dumps(
            _sess, ensure_ascii=False, indent=2, default=str,
        ).encode("utf-8")
    except Exception:
        pass

    # meta.json — human-readable paper-level index.
    _lic_status = None
    if doi:
        try:
            from license_utils import _crossref_license
            _lic_status = _crossref_license(doi.strip()).get("status")
        except Exception:
            pass
    meta = {
        "doi": doi,
        "title": title,
        "pdf_name": ss.get("paper_wpda_pdf_name"),
        "pdf_hash": pdf_hash,
        "pdf_included": "paper.pdf" in files,
        "license_status": _lic_status,
        "last_updated": _dt_gh.datetime.utcnow().isoformat() + "Z",
        "user": _current_user(),
    }
    try:
        files["meta.json"] = _json_gh.dumps(
            meta, ensure_ascii=False, indent=2,
        ).encode("utf-8")
    except Exception:
        pass

    if not files:
        return
    try:
        res = _ghs.sync_paper(repo=repo, pat=pat, user=_current_user(),
                              doi=doi, pdf_hash=pdf_hash, files=files)
        ss["_github_last_sync"] = {
            "status": res.get("status"),
            "when": _dt_gh.datetime.utcnow().isoformat() + "Z",
            "path": res.get("path_prefix"),
        }
    except Exception:
        # Never crash the UI because of a mirror failure.
        pass


def _load_session_cache(ss, pdf_bytes: bytes) -> bool:
    """Rehydrate session_state from the on-disk cache for this PDF.

    Returns True when at least one key was restored. JSON turns dict
    int keys into strings so `paper_wpda_lbl_overrides` (keyed by
    detected-figure index) is special-cased back to int keys.
    """
    h = _pdf_hash(pdf_bytes)
    if not h:
        return False
    p = _session_cache_path(h)
    if not os.path.isfile(p):
        return False
    try:
        import json as _json_sc
        with open(p, encoding="utf-8") as f:
            payload = _json_sc.load(f)
    except Exception:
        return False
    restored = False
    for k, v in payload.items():
        if k == "paper_wpda_pulled_df":
            try:
                import pandas as _pd_sc
                ss[k] = _pd_sc.DataFrame.from_dict(v)
                restored = True
            except Exception:
                pass
        elif k == "paper_wpda_lbl_overrides":
            try:
                ss[k] = {
                    (int(kk) if str(kk).lstrip("-").isdigit() else kk): vv
                    for kk, vv in (v or {}).items()
                }
                restored = True
            except Exception:
                pass
        else:
            ss[k] = v
            restored = True
    return restored


def _render_ai_sidebar():
    """Render AI provider / API key / model selector in the sidebar.

    Keys live ONLY in the current browser session (st.session_state) and in
    OS environment variables read at startup. We deliberately do NOT persist
    them to disk, because Streamlit's default server binding exposes the
    same key to every browser that connects — the previous ~/.ald_*_api_key
    files meant one user's key would be auto-loaded for anyone else who
    opened the sidebar. With this change, each browser session enters its
    own key (or inherits it from GEMINI_API_KEY / ANTHROPIC_API_KEY env
    vars set by the server operator) and no state crosses between users.
    """
    _env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    _env_claude = os.environ.get("ANTHROPIC_API_KEY", "").strip()

    st.sidebar.header("🤖 AI auto extract")
    st.sidebar.caption(
        "🔐 Keys stay in this browser session only (not shared across browsers). "
        "On startup the app also reads `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` env vars."
    )
    provider = st.sidebar.radio(
        "Provider", options=["Gemini", "Claude"], index=1,
        horizontal=True, key="sb_ai_provider",
    )

    if provider == "Gemini":
        api_key = st.sidebar.text_input(
            "Gemini API key", type="password",
            placeholder=("AIzaSy..." if not _env_gemini
                          else "(env GEMINI_API_KEY is set)"),
            key="sb_gemini_key",
            help="Blank falls back to env var GEMINI_API_KEY. "
                 "Never saved to disk.",
        )
        if not api_key:
            api_key = _env_gemini
        @st.cache_data(ttl=3600, show_spinner=False)
        def _list_gemini_models(key):
            import requests as _rql
            try:
                r = _rql.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    params={"key": key}, timeout=15,
                )
                r.raise_for_status()
                out = []
                for m in r.json().get("models", []):
                    if "generateContent" in m.get("supportedGenerationMethods", []):
                        out.append(m["name"].replace("models/", ""))
                return sorted(out)
            except Exception:
                return []
        live = _list_gemini_models(api_key) if api_key else []
        live = sorted(live, key=lambda n: (0 if "flash" in n else (1 if "pro" in n else 2), n))
        if not live:
            live = ["gemini-3.8-flash"]
        model = st.sidebar.selectbox(
            "Model", options=live, index=0, key="sb_gemini_model",
        )
    else:  # Claude
        api_key = st.sidebar.text_input(
            "Claude API key", type="password",
            placeholder=("sk-ant-..." if not _env_claude
                          else "(env ANTHROPIC_API_KEY is set)"),
            key="sb_claude_key",
            help="Blank falls back to env var ANTHROPIC_API_KEY. "
                 "Never saved to disk.",
        )
        if not api_key:
            api_key = _env_claude
        model = st.sidebar.selectbox(
            "Model",
            options=["claude-haiku-4-5", "claude-sonnet-4-6", "claude-opus-4-7"],
            index=2, key="sb_claude_model",
        )

    st.session_state["_ai_provider"] = provider
    # Strip so a trailing newline from paste doesn't trip Anthropic's
    # x-api-key validation (returns 401 "invalid x-api-key" — the most
    # common cause of a key that "looks right" but fails).
    st.session_state["_ai_key"] = (api_key or "").strip()
    st.session_state["_ai_model"] = model

    # Visible feedback so the user can tell whether the key is actually
    # wired up (text_input hides the value under password mask, so
    # without this there's no way to tell "did my paste land?").
    if api_key:
        _src = ("session input" if st.session_state.get(
            f"sb_{'claude' if provider == 'Claude' else 'gemini'}_key")
                else "env var")
        st.sidebar.caption(f"🟢 {provider} key: set ({_src})")
    else:
        st.sidebar.caption(f"⚪ {provider} key: not set — extract button disabled")


def _render_sidebar():
    """Render sidebar settings shared across all tabs; return a config dict."""
    _render_user_sidebar()
    st.sidebar.divider()
    _render_ai_sidebar()
    st.sidebar.divider()

    # wpd-auto backend selector. The iframe URL (where the user does the
    # manual review) and the API URL (where Step 2 extract/calibrate +
    # Step 4 pull hit /api/v1/*) are tracked separately, since the
    # frontend-only Harvest local server (localhost:8090) has no backend —
    # splitting them lets you develop UI tweaks locally while still hitting
    # the full NIMS backend for the actual digitize work.
    st.sidebar.header("🔗 wpd-auto backend")
    _NIMS = "http://starryai.nims.go.jp/wpd-auto/"
    _LOCAL_PROXY = "http://localhost:8080/wpd-auto/"
    # Same-origin (sakura VPS) deployment: the figharvest server itself
    # hosts wpd-auto under /wpd-auto/ via nginx; the Streamlit backend
    # reaches the wpd-auto backend directly on loopback. Keeps iframe
    # traffic over HTTPS + Basic auth (same credentials as figharvest)
    # and API traffic off the public network entirely.
    _SAKURA_IFRAME = "/wpd-auto/"
    _SAKURA_API = "http://127.0.0.1:7870/"
    _WPD_MODES = {
        "Sakura VPS (local backend + same-origin iframe)":
            (_SAKURA_IFRAME, _SAKURA_API),
        "NIMS production (live, no auth, anyone can use)":
            (_NIMS, _NIMS),
        "Local proxy (has PR features, needs dev_proxy.py running)":
            (_LOCAL_PROXY, _LOCAL_PROXY),
    }
    _mode = st.sidebar.selectbox(
        "Mode",
        options=list(_WPD_MODES.keys()),
        index=0,
        key="_wpd_auto_mode",
        help="Sakura VPS: wpd-auto is co-hosted on this VPS at /wpd-auto/. "
             "NIMS production: the intranet one at starryai.nims.go.jp "
             "(server-side calls fail from sakura — NIMS-only). "
             "Local proxy: dev_proxy.py on your Mac.",
    )
    _iframe, _api = _WPD_MODES[_mode]
    st.session_state["_wpd_auto_iframe"] = _iframe
    st.session_state["_wpd_auto_api"] = _api
    st.sidebar.caption(
        f"iframe: `{_iframe}`"
    )

    # Legacy Single-image / PDF Gallery tabs used to populate these from
    # a Settings expander in the sidebar. Those tabs are now gone, so
    # we just return sensible defaults — anything that still happens to
    # call `_render_single_image_pipeline` (internal diagnostic paths)
    # gets a working config without the curator seeing any extra UI.
    show_visualization = True
    auto_axis = True
    show_calibration = True
    show_calibration_values = False
    sort_mode = "original"
    downsample_mode = "max_points"
    fixed_step = 10
    max_points = 50

    # Extend-mask / X-grid step are per-image controls, rendered inline in
    # the Curves section (near the Resample button) so their effect on
    # extraction and resampling is visible right next to the action.

    return dict(
        show_visualization=show_visualization,
        auto_axis=auto_axis,
        show_calibration=show_calibration,
        show_calibration_values=show_calibration_values,
        sort_mode=sort_mode,
        downsample_mode=downsample_mode,
        fixed_step=fixed_step,
        max_points=max_points,
    )


def _load_models(config):
    """Load LineFormer (required) + ChartDete (optional); return both.

    Non-fatal — the Paper → wpd-auto / Claude + KMDS workflows don't
    need either model (wpd-auto backend digitizes server-side), so
    failures are swallowed quietly instead of plastering a wall of
    mmcv/torch tracebacks across the sidebar on every rerun. The
    actual error is still available in the server logs for anyone
    debugging the legacy Single-image / PDF Gallery tabs.
    """
    import logging as _logging
    _log = _logging.getLogger("figharvest.models")

    infer_module = None
    try:
        infer_module = load_lineformer_model()
    except Exception as e:
        _log.info("LineFormer unavailable: %s", e)

    chartdete_module = None
    if config["auto_axis"]:
        try:
            chartdete_module = load_chartdete_model()
        except Exception as e:
            _log.info("ChartDete unavailable: %s", e)
            config["auto_axis"] = False
    return infer_module, chartdete_module


def _get_input_image(key_prefix="single"):
    """Render file uploader + paste button; return (bgr ndarray, name) or (None, None)."""
    upload_col, paste_col = st.columns([3, 1])
    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload a chart image (or paste from clipboard →)",
            type=["png", "jpg", "jpeg", "bmp", "tiff"],
            key=f"{key_prefix}_uploader",
        )
    with paste_col:
        st.write("")
        try:
            from streamlit_paste_button import paste_image_button
            paste_result = paste_image_button(
                label="📋 Paste (Cmd+V)",
                key=f"{key_prefix}_paste",
                errors="ignore",
            )
        except Exception as _paste_err:  # noqa: BLE001
            paste_result = None
            st.caption(f"Paste unavailable: {_paste_err}")

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return img, uploaded_file.name
    if paste_result is not None and paste_result.image_data is not None:
        pil_img = paste_result.image_data
        img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        return img, f"clipboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    return None, None


def _render_visual_editor(img, edited_series, axis_config, selected_idx,
                          ss_key, img_key, palette):
    """Interactive point editor built on streamlit-drawable-canvas.

    Fabric.js canvas over the chart image supports clicks on empty space
    (unlike plotly_events which only fires on data points) AND lets users
    drag existing points to move them.
    """
    try:
        from streamlit_drawable_canvas import st_canvas
        from PIL import Image as PILImage
    except Exception as e:  # noqa: BLE001
        st.info(f"Visual editor needs streamlit-drawable-canvas: {e}")
        return

    H, W = img.shape[:2]
    pts_saved = edited_series[selected_idx]["points"]
    pending_key = f"vis_pending_{img_key}_{selected_idx}"
    ver_key = f"vis_ver_{img_key}_{selected_idx}"
    stack_key = f"vis_undo_stack_{img_key}_{selected_idx}"

    # Pending edits live in session_state as an authoritative list, so mode
    # switches (which re-mount the canvas) preserve them. `pts` is what the
    # canvas / view mode actually displays: pending if any, else last-saved.
    pending_state = st.session_state.get(pending_key)
    pts = ([list(p) for p in pending_state] if pending_state is not None
           else [list(p) for p in pts_saved])
    has_pending = (pending_state is not None
                   and [list(p) for p in pending_state] !=
                       [list(p) for p in pts_saved])

    # BGR palette -> RGB tuple -> css.
    r, g, b = palette[selected_idx % len(palette)][::-1]
    line_css = f"rgb({r},{g},{b})"

    st.markdown(
        f"**Visual editor** — Line **{selected_idx + 1}** "
        f"({len(pts)} pts). Choose a mode and click / drag on the chart."
    )
    mode_col, radius_col, undo_col = st.columns([3, 1, 1])
    with mode_col:
        mode = st.radio(
            "Mode",
            ["👁 View only",
             "➕ Add point (click empty space)",
             "🖐 Move points (drag existing)",
             "❌ Delete nearest (click near a point)"],
            horizontal=True, key=f"vismode_{img_key}_{selected_idx}",
        )
    with radius_col:
        r_pt = st.slider("Point radius", 3, 20, 8,
                         key=f"visr_{img_key}_{selected_idx}")
    with undo_col:
        st.write("")
        if st.button("↩︎ Undo",
                     key=f"vis_undo_{img_key}_{selected_idx}",
                     disabled=not st.session_state.get(stack_key)):
            if st.session_state.get(stack_key):
                prev = st.session_state[stack_key].pop()
                st.session_state[ss_key][selected_idx]["points"] = prev
                st.session_state.pop(pending_key, None)
                st.session_state[ver_key] = st.session_state.get(ver_key, 0) + 1
                st.rerun()

    # Fit canvas to viewport width while preserving image aspect.
    canvas_h = 520
    canvas_w = int(round(canvas_h * W / H))
    scale = canvas_h / H  # canvas pixels per image pixel

    def to_canvas(px, py):
        return px * scale, py * scale

    def to_image(cx, cy):
        return cx / scale, cy / scale

    is_view = mode.startswith("👁")
    is_move = mode.startswith("🖐")
    is_add = mode.startswith("➕")
    is_delete = mode.startswith("❌")

    def _render_save_discard():
        """Save commits pending → ss_key; Discard drops pending and re-mounts.

        Re-reads session_state so the button state / badge reflect any
        pending mutations that happened *after* the outer scope captured
        `pending_state` — i.e. within this same rerun.
        """
        ps = st.session_state.get(pending_key)
        hp = (ps is not None
              and [list(p) for p in ps] != [list(p) for p in pts_saved])

        if hp:
            delta = len(ps) - len(pts_saved)
            if delta > 0:
                st.info(f"⏳ Pending: **+{delta}** point(s).")
            elif delta < 0:
                st.info(f"⏳ Pending: **{delta}** point(s).")
            else:
                st.info("⏳ Pending: point positions changed.")

        sc, dc, _ = st.columns([1, 1, 3])
        with sc:
            if st.button("💾 Save",
                         key=f"vis_save_{img_key}_{selected_idx}",
                         disabled=not hp,
                         type="primary"):
                st.session_state.setdefault(stack_key, [])
                st.session_state[stack_key].append(copy.deepcopy(pts_saved))
                if len(st.session_state[stack_key]) > 20:
                    st.session_state[stack_key] = \
                        st.session_state[stack_key][-20:]
                st.session_state[ss_key][selected_idx]["points"] = ps
                st.session_state.pop(pending_key, None)
                rev_key = f"rev_{img_key}"
                st.session_state[rev_key] = (
                    st.session_state.get(rev_key, 0) + 1
                )
                st.session_state[ver_key] = (
                    st.session_state.get(ver_key, 0) + 1
                )
                st.rerun()
        with dc:
            if st.button("↩︎ Discard",
                         key=f"vis_discard_{img_key}_{selected_idx}",
                         disabled=not hp):
                st.session_state.pop(pending_key, None)
                st.session_state[ver_key] = (
                    st.session_state.get(ver_key, 0) + 1
                )
                st.rerun()

    # ---- View mode: render a static image with points drawn on it. No
    # canvas at all so nothing can be accidentally dragged. ----
    if is_view:
        static = img.copy()
        color_bgr = tuple(int(c) for c in palette[selected_idx % len(palette)])
        for (px, py) in pts:
            cv2.circle(static, (int(px), int(py)), r_pt, color_bgr, -1)
            cv2.circle(static, (int(px), int(py)), r_pt, (0, 0, 0), 1)
        st.image(cv2.cvtColor(static, cv2.COLOR_BGR2RGB),
                 use_container_width=True)
        _render_save_discard()
        return

    # Pre-populate the canvas with the current points as fabric.js circles.
    # Movement is only enabled in Move mode; Add/Delete keep the initial
    # objects fully locked so a stray drag can't reshape the line.
    can_drag = is_move
    initial_objects = []
    for i, (px, py) in enumerate(pts):
        cx, cy = to_canvas(px, py)
        initial_objects.append({
            "type": "circle",
            "originX": "center", "originY": "center",
            "left": cx, "top": cy,
            "radius": r_pt,
            "fill": line_css,
            "stroke": "#000000",
            "strokeWidth": 1,
            "selectable": can_drag,
            "evented": can_drag,
            "hoverCursor": "move" if can_drag else "default",
            "hasControls": False,
            "hasBorders": can_drag,
            "lockRotation": True,
            "lockScalingX": True, "lockScalingY": True,
            "lockMovementX": not can_drag,
            "lockMovementY": not can_drag,
        })

    if is_add or is_delete:
        drawing_mode = "point"
    else:  # move
        drawing_mode = "transform"

    # Resize the background to exact canvas dims — same fix as the axis
    # picker: a natural-size PIL image is cropped, not scaled, and the
    # data-URL load race sometimes leaves the canvas blank.
    # Cache the resized PIL in session_state, keyed by (img hash, canvas dims),
    # so its Python object identity is stable across reruns. Building a fresh
    # PIL every render was making streamlit-drawable-canvas re-decode the
    # data URL on every st.rerun() after a Delete click, and the race left
    # the fabric.js canvas with markers but no background image.
    bg_cache_key = f"vis_bg_{img_key}_{canvas_w}x{canvas_h}"
    if bg_cache_key not in st.session_state:
        _tmp = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "RGB")
        st.session_state[bg_cache_key] = _tmp.resize(
            (canvas_w, canvas_h), PILImage.LANCZOS)
    pil_bg = st.session_state[bg_cache_key]
    # update_streamlit=True everywhere: with False the canvas keeps its
    # dragged state client-side but never reports it to Streamlit, so
    # Save moves saw the stale initial positions and reported "no change".
    # The flicker that motivated False before was caused by our own
    # unconditional st.rerun() — with the auto-save-without-rerun path
    # below, drags now stick without a full re-mount.
    # ver bumps on any canvas-detected change and on Save/Discard, so the
    # canvas re-mounts with the fresh initial_drawing (pending or saved) and
    # fabric.js drops its stale click-cursor circles. Add/Delete share the
    # same drawing_mode ("point"), so switching between them keeps the same
    # canvas key — that lets the *client-side* pending clicks accumulate
    # visually. Only the Move ↔ non-Move transition needs a re-mount because
    # drawing_mode changes; pending is preserved via initial_drawing.
    ver = st.session_state.get(ver_key, 0)
    # Per-mode tag forces a re-mount on Add↔Delete↔Move switches so cursors
    # from the previous mode don't leak into the next mode's compute.
    mode_tag = mode[:2]
    canvas_key = f"vis_canvas_{img_key}_{selected_idx}_{mode_tag}_v{ver}"

    # Remember which point list the canvas was mounted with. Within one
    # mount (no key change), the canvas retains its objects and appends new
    # cursors on each click, so pending must be recomputed against the
    # *base* — not against the (already-updated) session_state pending, or
    # the offset math treats prior clicks as new ones and cascades.
    base_key = f"vis_base_{img_key}_{selected_idx}"
    last_key_key = f"vis_last_key_{img_key}_{selected_idx}"
    if st.session_state.get(last_key_key) != canvas_key:
        st.session_state[base_key] = [list(p) for p in pts]
        st.session_state[last_key_key] = canvas_key
    canvas_base = st.session_state.get(base_key, [list(p) for p in pts])
    # Delete cursors get a red fill so users can tell them apart from Add
    # markers — otherwise both modes drop identical dots in the curve color.
    if is_delete:
        cursor_fill = "rgba(220,0,0,0.55)"
        cursor_stroke = "rgba(140,0,0,1)"
    else:
        cursor_fill = line_css
        cursor_stroke = line_css
    result = st_canvas(
        fill_color=cursor_fill,
        stroke_color=cursor_stroke,
        stroke_width=1,
        background_image=pil_bg,
        update_streamlit=True,
        height=canvas_h,
        width=canvas_w,
        drawing_mode=drawing_mode,
        initial_drawing={"version": "4.4.0", "objects": initial_objects},
        display_toolbar=False,
        point_display_radius=r_pt,
        key=canvas_key,
    )

    if is_add:
        st.caption("➕ Click empty space to add points. "
                   "Press **💾 Save** when done.")
    elif is_delete:
        st.caption("❌ Click near a point to mark it for removal — a red "
                   "dot appears where you clicked. Press **💾 Save** to "
                   "commit the deletions.")
    elif is_move:
        st.caption("🖐 Drag any point to reposition it. "
                   "Press **💾 Save** when done.")
    st.caption("Mode switches keep pending edits. Curve switch discards them.")

    if not result or not result.json_data:
        _render_save_discard()
        return
    objects = result.json_data.get("objects", []) or []

    # Extract circle centres in image coords.
    canvas_pts = []
    for obj in objects:
        t = obj.get("type")
        left = float(obj.get("left", 0))
        top = float(obj.get("top", 0))
        radius = float(obj.get("radius", r_pt))
        origin_x = obj.get("originX", "left")
        origin_y = obj.get("originY", "top")
        # Fabric "point" produces a circle with originX/Y = "center".
        if origin_x != "center":
            cx = left + radius
        else:
            cx = left
        if origin_y != "center":
            cy = top + radius
        else:
            cy = top
        if t in ("circle",):
            px, py = to_image(cx, cy)
            canvas_pts.append([px, py])

    # Recompute pending from (canvas_base + all accumulated cursors) — never
    # from `pts` (which reflects prior pending and would double-count). This
    # keeps within-mode clicks correct without re-mounting the canvas.
    new_pending = None
    if is_add:
        if len(canvas_pts) > len(canvas_base):
            new_ones = canvas_pts[len(canvas_base):]
            merged = list(canvas_base) + [
                [int(round(p[0])), int(round(p[1]))] for p in new_ones
            ]
            merged.sort(key=lambda p: p[0])
            new_pending = merged
    elif is_delete:
        if len(canvas_pts) > len(canvas_base) and canvas_base:
            new_ones = canvas_pts[len(canvas_base):]
            surviving = [list(p) for p in canvas_base]
            for click in new_ones:
                if not surviving:
                    break
                arr = np.array(surviving, dtype=float)
                d2 = (arr[:, 0] - click[0]) ** 2 + (arr[:, 1] - click[1]) ** 2
                idx_del = int(np.argmin(d2))
                del surviving[idx_del]
            new_pending = [[int(round(p[0])), int(round(p[1]))]
                           for p in surviving]
    elif is_move:
        if len(canvas_pts) == len(canvas_base):
            moved = [[int(round(p[0])), int(round(p[1]))] for p in canvas_pts]
            moved.sort(key=lambda p: p[0])
            if moved != [list(x) for x in canvas_base]:
                new_pending = moved

    if new_pending is not None and new_pending != [list(p) for p in pts_saved]:
        # Silent update — no ver bump, no explicit st.rerun(). The canvas
        # event already triggered a rerun, so on this same rerun the Save
        # button and pending badge (which re-read session_state) reflect
        # the new count without a canvas re-mount.
        st.session_state[pending_key] = new_pending
    elif (new_pending is not None
          and new_pending == [list(p) for p in pts_saved]
          and pending_state is not None):
        # User canceled all pending edits (e.g. added then deleted the same
        # point). Drop pending so has_pending goes false.
        st.session_state.pop(pending_key, None)

    _render_save_discard()


def _render_axis_picker(img, axis_config, ax_key, img_key, detections,
                        ocr_results, W_img=None, H_img=None,
                        rev_key=None, rev=0, chartdete_module=None):
    """Visual calibration picker: drag the four X1/X2/Y1/Y2 markers on the
    input image to their true tick positions, then click Save.

    Keeps X1/X2 y-values coupled (both live on the X-axis line at the bottom of
    the plot) and Y1/Y2 x-values coupled (both live on the Y-axis line at the
    left), matching how detect_axis_calibration builds the config.
    """
    try:
        from streamlit_drawable_canvas import st_canvas
        from PIL import Image as PILImage
    except Exception as e:  # noqa: BLE001
        st.info(f"Visual axis picker needs streamlit-drawable-canvas: {e}")
        return

    H, W = img.shape[:2]
    # Canvas + controls sit side-by-side (LEFT: chart / RIGHT: value inputs).
    # 50/50 split matches the "Input Image | Extraction Result" row above,
    # so the "Drag markers" heading and the "Data values" heading (and the
    # Extraction Result panel) all share the same vertical dividing line.
    canvas_h = 380
    canvas_w = int(round(canvas_h * W / H))
    scale = canvas_h / H

    def to_canvas(px, py):
        return px * scale, py * scale

    def to_image(cx, cy):
        return cx / scale, cy / scale

    canvas_col, ctrl_col = st.columns(2)

    # Order in initial_objects is preserved by fabric.js — we rely on that to
    # map indices back to X1, X2, Y1, Y2.
    calib_points = [
        ("X1", axis_config["x1_px"], axis_config["x1_py"], "#e74c3c"),
        ("X2", axis_config["x2_px"], axis_config["x2_py"], "#e74c3c"),
        ("Y1", axis_config["y1_px"], axis_config["y1_py"], "#3498db"),
        ("Y2", axis_config["y2_px"], axis_config["y2_py"], "#3498db"),
    ]
    initial_objects = []
    for label, px, py, color in calib_points:
        cx, cy = to_canvas(float(px), float(py))
        initial_objects.append({
            "type": "circle",
            "originX": "center", "originY": "center",
            "left": cx, "top": cy,
            "radius": 12,
            "fill": color,
            "stroke": "#000000", "strokeWidth": 2,
            "selectable": True,
            "hasControls": False,
            "hasBorders": True,
            "lockRotation": True, "lockScalingX": True, "lockScalingY": True,
        })

    # Pre-resize the background to exactly the canvas dimensions AND cache
    # it in session_state so its Python object identity is stable across
    # reruns. Building a fresh PIL each render was forcing streamlit-drawable-
    # canvas to re-decode the data URL every time; combined with a rerun (e.g.
    # a Delete click), the frontend sometimes ended up with markers but no
    # background image — a race between fabric.js mount and image decode.
    bg_cache_key = f"axpick_bg_{img_key}_{canvas_w}x{canvas_h}"
    if bg_cache_key not in st.session_state:
        _tmp = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "RGB")
        st.session_state[bg_cache_key] = _tmp.resize(
            (canvas_w, canvas_h), PILImage.LANCZOS)
    pil_bg = st.session_state[bg_cache_key]

    canvas_key = f"axis_pick_{img_key}"
    with canvas_col:
        st.markdown("### 🎯 Drag calibration markers on chart")
        st.caption(
            "Drag each dot to the tick it represents, then enter the "
            "corresponding value on the right and press **Save**."
        )
        try:
            result = st_canvas(
                fill_color="#e74c3c",
                stroke_color="#000000",
                stroke_width=2,
                background_image=pil_bg,
                update_streamlit=True,
                height=canvas_h, width=canvas_w,
                drawing_mode="transform",
                initial_drawing={"version": "4.4.0", "objects": initial_objects},
                display_toolbar=False,
                key=canvas_key,
            )
        except Exception as e:  # noqa: BLE001
            st.error(f"Canvas failed to render: {e}")
            result = None

        st.caption(
            "🔴 Red = X-axis (drag to left tick, then right tick). "
            "🔵 Blue = Y-axis (drag to bottom tick, then top tick)."
        )

    with ctrl_col:
        st.markdown("**Data values at each marker:**")
        # 2x2 grid: X row on top (X1 | X2), Y row on bottom (Y1 | Y2).
        vr1_c1, vr1_c2 = st.columns(2)
        with vr1_c1:
            v_x1 = st.number_input(
                "🔴 X1 value (left tick)",
                value=float(axis_config["x1_val"]),
                key=f"axpick_x1v_{img_key}", format="%.6g",
            )
        with vr1_c2:
            v_x2 = st.number_input(
                "🔴 X2 value (right tick)",
                value=float(axis_config["x2_val"]),
                key=f"axpick_x2v_{img_key}", format="%.6g",
            )
        vr2_c1, vr2_c2 = st.columns(2)
        with vr2_c1:
            v_y1 = st.number_input(
                "🔵 Y1 value (bottom tick)",
                value=float(axis_config["y1_val"]),
                key=f"axpick_y1v_{img_key}", format="%.6g",
            )
        with vr2_c2:
            v_y2 = st.number_input(
                "🔵 Y2 value (top tick)",
                value=float(axis_config["y2_val"]),
                key=f"axpick_y2v_{img_key}", format="%.6g",
            )

        # Live position readout (compact) — collapsed by default because
        # values above are usually enough.
        if result and result.json_data:
            objs = result.json_data.get("objects", []) or []
            if len(objs) >= 4:
                cur_positions = []
                for i in range(4):
                    obj = objs[i]
                    left = float(obj.get("left", 0))
                    top = float(obj.get("top", 0))
                    ox = obj.get("originX", "left")
                    oy = obj.get("originY", "top")
                    radius = float(obj.get("radius", 0))
                    cx = left if ox == "center" else (left + radius)
                    cy = top if oy == "center" else (top + radius)
                    ix, iy = to_image(cx, cy)
                    data_x, data_y = _pixel_to_data(ix, iy, axis_config)
                    cur_positions.append((ix, iy, data_x, data_y))
                _label = ["🔴 X1", "🔴 X2", "🔵 Y1", "🔵 Y2"]
                with st.expander("Current marker positions", expanded=False):
                    for i, (ix, iy, dx, dy) in enumerate(cur_positions):
                        st.caption(
                            f"{_label[i]}: px `({ix:.0f}, {iy:.0f})` → "
                            f"X≈`{dx:.3g}`, Y≈`{dy:.3g}`"
                        )

        if st.button("💾 Save positions + values",
                     key=f"axpick_save_{img_key}", type="primary",
                     use_container_width=True):
            if result and result.json_data:
                objs = result.json_data.get("objects", []) or []
                # Extract centres in image coords.
                new_px = []
                for obj in objs:
                    left = float(obj.get("left", 0))
                    top = float(obj.get("top", 0))
                    ox = obj.get("originX", "left")
                    oy = obj.get("originY", "top")
                    radius = float(obj.get("radius", 0))
                    cx = left if ox == "center" else (left + radius)
                    cy = top if oy == "center" else (top + radius)
                    ix, iy = to_image(cx, cy)
                    new_px.append((ix, iy))
                if len(new_px) >= 4:
                    x1_px, x1_py = new_px[0]
                    x2_px, x2_py = new_px[1]
                    y1_px, y1_py = new_px[2]
                    y2_px, y2_py = new_px[3]
                    new_axis = dict(axis_config)
                    new_axis.update({
                        # X calibration line runs along the bottom — its
                        # y-values should share the y position of Y1
                        # (the bottom-left corner).
                        "x1_px": x1_px, "x2_px": x2_px,
                        "x1_py": y1_py, "x2_py": y1_py,
                        # Y calibration line runs along the left — both
                        # endpoints share the x of X1 (bottom-left).
                        "y1_px": x1_px, "y2_px": x1_px,
                        "y1_py": y1_py, "y2_py": y2_py,
                        # Values from the four typed fields — no more
                        # "dragged to 250 but still labeled 200" mismatch.
                        "x1_val": v_x1, "x2_val": v_x2,
                        "y1_val": v_y1, "y2_val": v_y2,
                    })
                    st.session_state[ax_key] = (new_axis, detections, ocr_results)
                    st.session_state["_show_values_after_apply"] = True
                    # Bump rev so downstream widgets refresh.
                    for k in list(st.session_state):
                        if k.startswith(f"rev_{img_key}"):
                            st.session_state[k] += 1
                    st.rerun()

        # ---- Numeric pixel edit (formerly a separate expander below) ----
        # Consolidated here so the whole calibration section lives in one
        # 2-column block. Value inputs above (axpick_* keys) are the
        # single source of truth for data-space values; this block only
        # adds pixel positions + log-scale + a typed-pixel Apply button.
        if W_img is not None and H_img is not None and rev_key is not None:
            st.markdown("---")
            st.markdown("**🔢 Numeric pixel edit**")
            st.caption(
                "Type exact pixel positions or toggle log scale, then "
                "press **Apply**. Values above are reused as-is."
            )
            pr1_c1, pr1_c2 = st.columns(2)
            with pr1_c1:
                nx1p = st.number_input(
                    "X1 pixel (from left)", min_value=0, max_value=W_img,
                    value=int(round(float(axis_config["x1_px"]))),
                    key=f"ax_x1p_{img_key}",
                )
            with pr1_c2:
                nx2p = st.number_input(
                    "X2 pixel (from left)", min_value=0, max_value=W_img,
                    value=int(round(float(axis_config["x2_px"]))),
                    key=f"ax_x2p_{img_key}",
                )
            pr2_c1, pr2_c2 = st.columns(2)
            with pr2_c1:
                ny1p = st.number_input(
                    "Y1 pixel (from top)", min_value=0, max_value=H_img,
                    value=int(round(float(axis_config["y1_py"]))),
                    key=f"ax_y1p_{img_key}",
                )
            with pr2_c2:
                ny2p = st.number_input(
                    "Y2 pixel (from top)", min_value=0, max_value=H_img,
                    value=int(round(float(axis_config["y2_py"]))),
                    key=f"ax_y2p_{img_key}",
                )
            log_c1, log_c2 = st.columns(2)
            with log_c1:
                nxlog = st.checkbox(
                    "X is log scale",
                    value=bool(axis_config.get("xIsLogScale", False)),
                    key=f"ax_xlog_{img_key}",
                )
            with log_c2:
                nylog = st.checkbox(
                    "Y is log scale",
                    value=bool(axis_config.get("yIsLogScale", False)),
                    key=f"ax_ylog_{img_key}",
                )

            st.caption(
                f"Pending — X: `{v_x1:g}` @ px `{nx1p}` → "
                f"`{v_x2:g}` @ px `{nx2p}` · "
                f"Y: `{v_y1:g}` @ py `{ny1p}` → "
                f"`{v_y2:g}` @ py `{ny2p}` · "
                f"log X={'on' if nxlog else 'off'}, "
                f"Y={'on' if nylog else 'off'}"
            )

            apply_c, redetect_c = st.columns(2)
            with apply_c:
                if st.button("💾 Apply", key=f"ax_apply_{img_key}",
                             use_container_width=True):
                    new_axis = dict(axis_config)
                    new_axis.update({
                        "x1_val": v_x1, "x2_val": v_x2,
                        "y1_val": v_y1, "y2_val": v_y2,
                        "x1_px": float(nx1p), "x2_px": float(nx2p),
                        "x1_py": float(ny1p), "x2_py": float(ny1p),
                        "y1_px": float(nx1p), "y2_px": float(nx1p),
                        "y1_py": float(ny1p), "y2_py": float(ny2p),
                        "xIsLogScale": bool(nxlog),
                        "yIsLogScale": bool(nylog),
                    })
                    st.session_state[ax_key] = (
                        new_axis, detections, ocr_results)
                    st.session_state["_show_values_after_apply"] = True
                    st.session_state[rev_key] = rev + 1
                    st.rerun()
            with redetect_c:
                if st.button("↩︎ Re-detect", key=f"ax_redetect_{img_key}",
                             disabled=chartdete_module is None,
                             use_container_width=True):
                    st.session_state.pop(ax_key, None)
                    st.rerun()

            if ocr_results:
                ocr_text = []
                if 'xlabels' in ocr_results:
                    x_vals = [f"{l['value']}" for l in ocr_results['xlabels']
                              if l['value'] is not None]
                    ocr_text.append(f"X: [{', '.join(x_vals)}]")
                if 'ylabels' in ocr_results:
                    y_vals = [f"{l['value']}" for l in ocr_results['ylabels']
                              if l['value'] is not None]
                    ocr_text.append(f"Y: [{', '.join(y_vals)}]")
                st.caption("OCR ticks — " + ' | '.join(ocr_text))


def _render_single_image_pipeline(img, name, infer_module, chartdete_module, config):
    """Existing single-image workflow, refactored to accept a preloaded image."""
    show_visualization = config["show_visualization"]
    auto_axis = config["auto_axis"]
    sort_mode = config["sort_mode"]
    downsample_mode = config["downsample_mode"]
    fixed_step = config["fixed_step"]
    max_points = config["max_points"]

    status_placeholder = st.empty()
    if name.startswith("clipboard_"):
        status_placeholder.success(f"Pasted from clipboard ({img.shape[1]}x{img.shape[0]})")

    if True:

        # Initialize axis detection variables
        axis_config = None
        detections = None
        ocr_results = None

        # Display columns - show input image immediately
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Input Image")
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Size: {img.shape[1]} x {img.shape[0]} pixels")

        with col2:
            # Create placeholders for dynamic updates
            st.subheader("Extraction Result")
            viz_placeholder = st.empty()
            summary_placeholder = st.empty()
            caption_placeholder = st.empty()

        st.divider()

        # Placeholder for axis calibration results (outside columns)
        axis_placeholder = st.empty()

        # ---- Session-state per image: preserve extraction + user edits ----
        img_bytes_key = hashlib.md5(img.tobytes()).hexdigest()[:12]
        ss_key = f"series_{img_bytes_key}"
        ax_key = f"axis_{img_bytes_key}"
        rev_key = f"rev_{img_bytes_key}"
        # Per-image extraction / resampling params. Rendered as widgets
        # down in the Curves section, but read here so extraction (which
        # runs before Curves) uses the latest value from the previous rerun.
        mask_ext_key = f"mask_ext_{img_bytes_key}"
        grid_step_key = f"x_grid_{img_bytes_key}"
        mask_extend_px = int(st.session_state.get(mask_ext_key, 0))
        x_step_val = float(st.session_state.get(grid_step_key, 0.0) or 0.0)
        # Raw extraction cache keyed by (image, extraction params). This is the
        # important fix — LineFormer inference used to fire on every rerun,
        # even when nothing had changed, so every canvas click / Apply / mode
        # switch re-ran a 5-15 s pipeline and the Extraction Result appeared to
        # "blink" as the spinner and result alternated.
        raw_key = (f"raw_{img_bytes_key}_{downsample_mode}_"
                   f"{fixed_step}_{max_points}_{sort_mode}_"
                   f"ext{mask_extend_px}")

        if raw_key not in st.session_state:
            # First time we've seen this image (or a params change) — run the
            # pipeline once and cache the sorted series.
            with status_placeholder.container():
                with st.spinner("⏳ Extracting lines (LineFormer)…"):
                    data_series, _raw_lines = extract_lines(
                        infer_module, img, downsample_mode, fixed_step,
                        max_points, mask_extend_px=mask_extend_px,
                    )
                    data_series = sort_data_series(data_series, sort_mode)
            st.session_state[raw_key] = data_series
        data_series = st.session_state[raw_key]

        # A monotonically increasing revision the visual editor / axis editor
        # bump whenever they write to session_state — so widgets whose data is
        # driven from outside (data_editor especially, which caches per-key
        # user edits) can be forced to re-instantiate with fresh data.
        if ss_key not in st.session_state:
            st.session_state[ss_key] = copy.deepcopy(data_series)
        if rev_key not in st.session_state:
            st.session_state[rev_key] = 0
        edited_series = st.session_state[ss_key]
        rev = st.session_state[rev_key]

        # NOTE: no initial viz render here — we wait until after axis detection
        # so viz_placeholder is written exactly once per rerun, with the final
        # axis_config baked in. The double-render was overwriting Applied
        # calibration edits back to the auto-detected (or None) state.

        # Show line summary
        total_points = sum(len(s['points']) for s in edited_series)
        line_pts = [len(s['points']) for s in edited_series]
        summary_placeholder.success(f"**{len(edited_series)} lines** detected ({total_points} points total)")
        caption_placeholder.caption(f"Points per line: {', '.join(map(str, line_pts))}")

        # Step 2: Run axis detection (slower, OCR-heavy) - with spinner
        if auto_axis and chartdete_module is not None:
            if ax_key not in st.session_state:
                with status_placeholder.container():
                    with st.spinner("🔍 Detecting axis labels (ChartDete + OCR)..."):
                        axis_config, detections, ocr_results = detect_axis_calibration(
                            chartdete_module, img
                        )
                st.session_state[ax_key] = (axis_config, detections, ocr_results)
            axis_config, detections, ocr_results = st.session_state[ax_key]
            status_placeholder.empty()
        else:
            status_placeholder.empty()

        # ---- Axis calibration: editable ----
        H_img, W_img = img.shape[:2]
        # Seed a manual calibration if auto-detection failed / was disabled.
        if axis_config is None and ax_key not in st.session_state:
            axis_config = {
                "x1_px": W_img * 0.10, "x1_py": H_img * 0.90, "x1_val": 0.0,
                "x2_px": W_img * 0.90, "x2_py": H_img * 0.90, "x2_val": 1.0,
                "y1_px": W_img * 0.10, "y1_py": H_img * 0.90, "y1_val": 0.0,
                "y2_px": W_img * 0.10, "y2_py": H_img * 0.10, "y2_val": 1.0,
                "xIsLogScale": False, "yIsLogScale": False,
            }
            st.session_state[ax_key] = (axis_config, None, None)

        if axis_config is not None:
            with axis_placeholder.container():
                # All calibration UI (drag markers, value inputs, pixel edit,
                # apply/re-detect, OCR reference) is now consolidated inside
                # _render_axis_picker's 2-column layout.
                _render_axis_picker(
                    img, axis_config, ax_key,
                    img_bytes_key, detections, ocr_results,
                    W_img=W_img, H_img=H_img, rev_key=rev_key, rev=rev,
                    chartdete_module=chartdete_module,
                )
        elif auto_axis:
            axis_placeholder.warning(
                "Could not auto-detect axis calibration. Enable manual "
                "calibration below or turn OFF **Auto-detect axis** in the "
                "sidebar to enter it by hand.")

        # ---- ✦ Claude assistance ----
        # Pull the Claude key from the sidebar (sidebar _ai_key is the
        # active provider's key) with env fallback. The old dedicated
        # Claude + KMDS tab input was removed as part of the UI cleanup;
        # the sidebar 🤖 AI 自動抽出 section is now the single source.
        api_key = (st.session_state.get("_ai_key", "")
                   or os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        with st.expander("✦ Claude assistance (axis names, legend labels)",
                         expanded=False):
            if not api_key:
                st.caption("Set the Claude key in the sidebar "
                           "(🤖 AI auto extract → Claude) or the "
                           "ANTHROPIC_API_KEY env var to unlock these buttons.")
            axis_props_key = f"axis_props_{img_bytes_key}"
            legend_key = f"legend_names_{img_bytes_key}"
            c1, c2 = st.columns(2)
            with c1:
                if st.button("✦ Read axis names + units",
                             disabled=not api_key,
                             key=f"vlm_axes_{img_bytes_key}"):
                    with st.spinner("Claude reading axis properties…"):
                        try:
                            from vlm_verifier import VLMVerifier
                            v = VLMVerifier(api_key=api_key)
                            props = v.read_axis_properties(img)
                            st.session_state[axis_props_key] = props
                        except Exception as e:
                            st.error(f"Claude axis read failed: {e}")
                if axis_props_key in st.session_state:
                    st.write(st.session_state[axis_props_key])
            with c2:
                if st.button("✦ Label curves from legend",
                             disabled=not api_key,
                             key=f"vlm_legend_{img_bytes_key}"):
                    with st.spinner("Claude matching curves to legend entries…"):
                        try:
                            from vlm_verifier import VLMVerifier
                            v = VLMVerifier(api_key=api_key)
                            names = v.label_lines_by_legend(img, edited_series)
                            st.session_state[legend_key] = names
                        except Exception as e:
                            st.error(f"Claude legend labeling failed: {e}")
                if legend_key in st.session_state:
                    for i, nm in enumerate(st.session_state[legend_key]):
                        st.write(f"Line {i+1}: **{nm}**")

        # ---- (Curves section was here — moved below Edit Points so the
        # primary editing surface (SD embed) comes first. Keep rendering
        # the Curves content later; the top viz_placeholder is still
        # populated by draw_points_on_image inside that block.)
        legend_names = st.session_state.get(f"legend_names_{img_bytes_key}", [])
        options = ["all"] + list(range(len(edited_series)))

        def _curve_label(opt):
            if opt == "all":
                return "All curves"
            i = opt
            nm = (legend_names[i] if i < len(legend_names) and legend_names[i]
                  else None)
            base = f"Line {i+1}" + (f" — {nm}" if nm else "")
            return f"{base}  ({len(edited_series[i]['points'])} pts)"

        # ---- Build project data (needed by SD embed + exports) ----
        # Must run BEFORE Edit Points below. The user's manual tweaks in
        # the Curves section further down flow back here via session_state
        # on the next rerun.
        project_json = convert_to_starry_digitizer_format(
            edited_series, img.shape, axis_config
        )
        wpd_json = convert_to_wpd_format(
            edited_series, img.shape, axis_config
        )
        zip_buffer = create_starry_digitizer_zip(img, project_json)
        base_name = os.path.splitext(name)[0]
        tar_buffer = create_wpd_tar(img, wpd_json, project_name=base_name)
        timestamp_str = datetime.now().strftime('%Y%m%d-%H%M%S')
        zip_filename = f"sd-{timestamp_str}.zip"
        tar_filename = f"wpd-{timestamp_str}.tar"

        # Pre-compute the highlighted result image (viz_placeholder is still
        # at the top — Curves selection updates it even though the Curves
        # section itself now renders below Edit Points).
        show_vals = (config.get("show_calibration_values", False)
                     or st.session_state.get("_show_values_after_apply", False))
        if show_visualization:
            result_img = draw_points_on_image(
                img, edited_series, axis_config,
                show_calibration=config.get("show_calibration", True),
                show_calibration_values=show_vals,
                show_line_numbers=True,
                highlight_idx=None,
                line_indices=list(range(len(edited_series))),
                total_lines=len(edited_series),
            )
            viz_placeholder.image(
                cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )

        st.divider()

        # ---- Embedded StarryDigitizer with auto-loaded project ----
        # Primary editing surface.
        st.subheader("Edit points")
        import streamlit.components.v1 as components
        import base64
        zip_b64 = base64.b64encode(zip_buffer.getvalue()).decode('ascii')
        # Fork with postMessage bridge:
        # https://github.com/atsumitanaka/starry-digitizer
        embed_html = f"""
<style>
  #sd-frame {{ width:100%; height:680px; border:0; }}
  #sd-status {{ font: 12px/1.3 sans-serif; color:#555; margin:2px 0 6px;
    padding: 4px 8px; background:#f5f5f5; border-radius:4px; }}
</style>
<div id="sd-status">⏳ Loading StarryDigitizer…</div>
<iframe id="sd-frame"
        src="https://starry-digitizer.vercel.app/"
        allow="clipboard-read; clipboard-write"></iframe>
<script>
(function() {{
  const ZIP_B64 = "{zip_b64}";
  const frame = document.getElementById('sd-frame');
  const status = document.getElementById('sd-status');

  let loaded = false;
  let attempts = 0;

  function sendProject(trigger) {{
    if (loaded) return;
    attempts += 1;
    status.textContent = `📤 Sending project (attempt ${{attempts}}, via ${{trigger}})…`;
    try {{
      frame.contentWindow.postMessage(
        {{ type: 'load-project', zipBase64: ZIP_B64 }},
        '*'
      );
    }} catch (e) {{
      status.textContent = '❌ postMessage failed: ' + e.message;
    }}
  }}

  window.addEventListener('message', (event) => {{
    if (!event.data || typeof event.data !== 'object') return;
    if (event.data.type === 'starrydigitizer-ready') {{
      sendProject('ready');
    }} else if (event.data.type === 'starrydigitizer-loaded') {{
      loaded = true;
      status.textContent = '✅ Project loaded — edit in the panel below.';
    }} else if (event.data.type === 'starrydigitizer-error') {{
      status.textContent = '❌ ' + (event.data.message || 'Load failed');
    }}
  }});

  // Multiple triggers so at least one lands:
  // 1) iframe.onload — fires when the SD document finishes loading
  frame.addEventListener('load', () => {{
    setTimeout(() => sendProject('onload'), 1200);
  }});
  // 2) Blind retries in case ready / onload were missed entirely
  setTimeout(() => sendProject('retry-3s'), 3000);
  setTimeout(() => sendProject('retry-7s'), 7000);
  setTimeout(() => {{
    if (!loaded) status.textContent =
      '⚠️ No load confirmation after 10s. Try refreshing or drag the ZIP manually.';
  }}, 10000);
}})();
</script>
"""
        components.html(embed_html, height=740)

        # ---- Alternative editor: wpd-auto on starryai (NIMS intranet) ----
        # wpd-auto sends X-Frame-Options:DENY, so a local Chrome extension
        # at ~/Documents/strip-xfo-starryai/ strips that header for this
        # host (install once via chrome://extensions → Load unpacked).
        # Without the extension the iframe stays blank; the TAR download
        # + new-tab link below still work.
        st.markdown("**Alternative editor — wpd-auto (NIMS):**")
        st.download_button(
            label="📊 Download WPD TAR",
            data=tar_buffer.getvalue(),
            file_name=tar_filename,
            mime="application/x-tar",
            help="Load this in wpd-auto: File → Load Project → drag the TAR.",
            key=f"wpd_tar_dl_edit_{img_bytes_key}",
            use_container_width=True,
        )
        _wpd_src = _wpd_auto_base()
        _wpd_bust = st.session_state.get("_wpd_iframe_bust", 0)
        if st.button("🔄 Reload wpd-auto iframe",
                     key="wpd_iframe_reload_1"):
            st.session_state["_wpd_iframe_bust"] = _wpd_bust + 1
            st.rerun()
        _wpd_src_busted = (f"{_wpd_src}?_={_wpd_bust}"
                           if _wpd_bust else _wpd_src)
        components.html(
            f"""
<style>
  #wpda-frame {{ width:100%; height:720px; border:1px solid #ddd; border-radius:4px; }}
  #wpda-fallback {{ font: 12px/1.3 sans-serif; color:#555; margin:4px 0;
    padding: 4px 8px; background:#fff8dc; border-radius:4px; }}
</style>
<div id="wpda-fallback">
  Blank frame? Install the local Chrome extension at
  <code>~/Documents/strip-xfo-starryai/</code>
  (chrome://extensions → Developer mode → Load unpacked),
  then reload. Or use the new-tab link below.
</div>
<iframe id="wpda-frame"
        src="{_wpd_src_busted}"
        allow="clipboard-read; clipboard-write"></iframe>
""",
            height=780,
        )
        st.link_button(
            "🔗 Open wpd-auto in a new tab",
            _wpd_src,
            help="Fallback if the embedded frame above is blocked.",
            use_container_width=True,
        )
        st.caption(
            "Workflow: Download TAR → File → Load Project in the frame above "
            "(or in the new tab) → drag the TAR. "
            f"Current wpd-auto backend: `{_wpd_src}`"
        )

        st.divider()

        # ---- CSV quick export (kept close to the editor for convenience) ----
        csv_lines = ["line,x,y"]
        for li, s in enumerate(edited_series, 1):
            for p in s["points"]:
                if axis_config is not None:
                    x, y = _pixel_to_data(p[0], p[1], axis_config)
                else:
                    x, y = float(p[0]), float(p[1])
                csv_lines.append(f"{li},{x:.6g},{y:.6g}")
        csv_bytes = "\n".join(csv_lines).encode("utf-8")
        st.download_button(
            label=f"⬇️ Combined CSV (all {len(edited_series)} lines, "
                  f"{'data' if axis_config else 'pixel'} coords)",
            data=csv_bytes,
            file_name=f"{base_name}_curves.csv",
            mime="text/csv",
            key=f"csv_dl_{img_bytes_key}",
        )

        st.divider()

        # ---- Verify / tweak (formerly the "Curves" section) ----
        # Controls row: X-grid step, Extend-mask, Resample, Reset — all
        # live right next to the Resample button so the related settings
        # and the action are discovered together.
        can_resample = x_step_val > 0 and axis_config is not None
        ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1, 1, 1.4, 1])
        with ctrl_c1:
            st.number_input(
                "X grid step (data-space, 0=off)",
                min_value=0.0, step=1.0, format="%.6g",
                value=x_step_val,
                key=grid_step_key,
                help="Resample X values to multiples of this step after "
                     "axis calibration. 0 disables.",
            )
        with ctrl_c2:
            st.slider(
                "Extend mask (px)",
                min_value=0, max_value=20, value=mask_extend_px,
                key=mask_ext_key,
                help="Horizontally dilate each LineFormer mask by N "
                     "pixels before extraction. Recovers edge points "
                     "that the model dropped. 3-5 is a good start.",
            )
        with ctrl_c3:
            if st.button(
                    f"🔁 Resample to X grid"
                    + (f" (step={x_step_val:g})" if x_step_val > 0 else ""),
                    key=f"resample_x_{img_bytes_key}",
                    disabled=not can_resample,
                    help=("Replace each curve's points with values on "
                          "X = k · step (interpolated Y). Needs a step > 0 "
                          "and a valid axis calibration."),
                    use_container_width=True):
                st.session_state[ss_key] = resample_curves_by_x_grid(
                    edited_series, axis_config, x_step_val)
                st.session_state[rev_key] = rev + 1
                st.rerun()
        with ctrl_c4:
            if st.button("↩︎ Reset all lines",
                         key=f"reset_all_{img_bytes_key}",
                         use_container_width=True,
                         help="Restore every line to the raw auto-detected "
                              "extraction."):
                st.session_state[ss_key] = copy.deepcopy(data_series)
                for k in list(st.session_state):
                    if k.startswith(f"delline_arm_{img_bytes_key}"):
                        st.session_state.pop(k, None)
                st.rerun()

        sel = st.selectbox(
            "Isolate / edit a single line (optional)",
            options, index=0,
            format_func=_curve_label,
            key=f"curve_sel_{img_bytes_key}",
            help="Pick a single line to isolate it in the top chart and "
                 "edit its X/Y points below.",
        )

        if sel != "all":
            idx = int(sel)
            # Repaint top viz with just the selected line highlighted.
            if show_visualization:
                hl_img = draw_points_on_image(
                    img, [edited_series[idx]], axis_config,
                    show_calibration=config.get("show_calibration", True),
                    show_calibration_values=show_vals,
                    show_line_numbers=True,
                    highlight_idx=idx,
                    line_indices=[idx],
                    total_lines=len(edited_series),
                )
                viz_placeholder.image(
                    cv2.cvtColor(hl_img, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )

            pts_px = edited_series[idx]["points"]
            if axis_config is not None:
                rows = [_pixel_to_data(p[0], p[1], axis_config) for p in pts_px]
                cols_ = ("X", "Y")
                cal_note = "data-space (calibrated)"
            else:
                rows = [(float(p[0]), float(p[1])) for p in pts_px]
                cols_ = ("X_px", "Y_px")
                cal_note = "pixel coords (no calibration)"
            df = pd.DataFrame(rows, columns=cols_)

            table_col, actions_col = st.columns([3, 2])
            with table_col:
                st.caption(
                    f"Line {idx+1} — {len(rows)} pts · {cal_note}. "
                    "Edit cells, add rows at the bottom, or check + Delete "
                    "to remove."
                )
                edited_df = st.data_editor(
                    df, num_rows="dynamic", use_container_width=True,
                    key=(f"editor_{img_bytes_key}_{idx}_r"
                         f"{st.session_state.get(rev_key, rev)}"),
                    column_config={c: st.column_config.NumberColumn(
                        c, format="%.6g") for c in cols_},
                )
                new_pts = []
                for row in edited_df.itertuples(index=False):
                    try:
                        x, y = float(row[0]), float(row[1])
                    except (TypeError, ValueError):
                        continue
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    if axis_config is not None:
                        px, py = _data_to_pixel(x, y, axis_config)
                    else:
                        px, py = x, y
                    new_pts.append([float(px), float(py)])

                if len(new_pts) != len(pts_px):
                    st.info(
                        f"Pending: {len(new_pts)} points (was {len(pts_px)}). "
                        "Press **Apply edits**."
                    )

            with actions_col:
                st.markdown("**Actions**")
                if st.button("💾 Apply edits",
                             key=f"apply_{img_bytes_key}_{idx}",
                             type="primary",
                             use_container_width=True):
                    st.session_state[ss_key][idx]["points"] = new_pts
                    st.rerun()
                if st.button("↩︎ Reset this line",
                             key=f"reset_{img_bytes_key}_{idx}",
                             help="Restore this line's auto-detected points.",
                             use_container_width=True):
                    st.session_state[ss_key][idx]["points"] = copy.deepcopy(
                        data_series[idx]["points"])
                    st.rerun()

                arm_key = f"delline_arm_{img_bytes_key}_{idx}"
                if st.session_state.get(arm_key):
                    if st.button(f"⚠️ Confirm delete Line {idx+1}",
                                 key=f"del_confirm_{img_bytes_key}_{idx}",
                                 use_container_width=True):
                        del st.session_state[ss_key][idx]
                        st.session_state.pop(arm_key, None)
                        sel_key = f"curve_sel_{img_bytes_key}"
                        st.session_state.pop(sel_key, None)
                        st.session_state[rev_key] = rev + 1
                        st.rerun()
                    if st.button("Cancel",
                                 key=f"del_cancel_{img_bytes_key}_{idx}",
                                 use_container_width=True):
                        st.session_state.pop(arm_key, None)
                        st.rerun()
                else:
                    if st.button(f"🗑 Delete entire Line {idx+1}",
                                 key=f"del_line_{img_bytes_key}_{idx}",
                                 help="Remove this line from the extraction.",
                                 use_container_width=True):
                        st.session_state[arm_key] = True
                        st.rerun()

        st.divider()

        # ---- Everything else lives inside a single collapsed section so it
        # stays out of the way. ----
        with st.expander("📁 Other exports & previews", expanded=False):
            col_dl1, col_dl2, col_dl3 = st.columns(3)

            with col_dl1:
                st.download_button(
                    label="📦 StarryDigitizer (.zip)",
                    data=zip_buffer.getvalue(),
                    file_name=zip_filename,
                    mime="application/zip",
                    help="Backup of the current extraction — the same "
                         "ZIP that is auto-loaded into the embedded "
                         "editor above.",
                )

            with col_dl2:
                st.download_button(
                    label="📊 WebPlotDigitizer (.tar)",
                    data=tar_buffer.getvalue(),
                    file_name=tar_filename,
                    mime="application/x-tar",
                    help="TAR with project folder structure"
                )

            with col_dl3:
                if show_visualization:
                    _, buffer = cv2.imencode('.png', result_img)
                    st.download_button(
                        label="🖼️ Visualization (.png)",
                        data=buffer.tobytes(),
                        file_name=f"{base_name}_result.png",
                        mime="image/png"
                    )

            st.caption(
                "WebPlotDigitizer alternative: Download TAR → Open "
                "[WPD](https://apps.automeris.io/wpd4/) → File → Load "
                "Project (.tar)"
            )

            # Nested expanders aren't allowed in Streamlit — use tabs
            # so the two JSON previews still coexist inside this section.
            prev_sd_tab, prev_wpd_tab = st.tabs([
                "project.json (StarryDigitizer)",
                "wpd.json (WebPlotDigitizer)",
            ])
            with prev_sd_tab:
                json_str = json.dumps(project_json, indent=2,
                                      ensure_ascii=False)
                if len(json_str) > 5000:
                    st.code(json_str[:5000] + "\n... (truncated)",
                            language="json")
                else:
                    st.code(json_str, language="json")
            with prev_wpd_tab:
                wpd_preview = json.dumps(wpd_json, indent=2,
                                         ensure_ascii=False)
                if len(wpd_preview) > 5000:
                    st.code(wpd_preview[:5000] + "\n... (truncated)",
                            language="json")
                else:
                    st.code(wpd_preview, language="json")


def single_image_tab(infer_module, chartdete_module, config):
    """Tab 1: single chart image → line extraction (the original workflow)."""
    if infer_module is None:
        st.warning("⚠️ LineFormer weights are missing. Place iter_3000.pth "
                   "under `models/` (see README). For most workflows the "
                   "wpd-auto pipeline (Paper → wpd-auto tab) is enough.")
        return
    st.markdown("Upload a chart image (or paste from the clipboard) to extract line data.")
    img, name = _get_input_image(key_prefix="single")
    if img is not None:
        _render_single_image_pipeline(img, name, infer_module, chartdete_module, config)


def pdf_gallery_tab(infer_module, chartdete_module, config):
    """Tab 2: upload a PDF, gallery-select figures, digitize per figure."""
    if infer_module is None:
        st.warning("⚠️ LineFormer weights are missing. Place iter_3000.pth "
                   "under `models/` (see README). For most workflows the "
                   "wpd-auto pipeline (Paper → wpd-auto tab) is enough.")
        return
    st.markdown("Upload a paper PDF — every chart figure is detected and shown as a gallery.")
    try:
        import pdf_figures  # noqa: F401
    except Exception as e:
        st.error(f"PDF support unavailable: {e}")
        return

    pdf_file = st.file_uploader("Upload PDF", type=["pdf"], key="pdf_uploader")
    if pdf_file is None:
        st.info("Waiting for a PDF…")
        return

    if ("pdf_bytes" not in st.session_state
            or st.session_state.get("pdf_name") != pdf_file.name):
        st.session_state["pdf_bytes"] = pdf_file.getvalue()
        st.session_state["pdf_name"] = pdf_file.name
        st.session_state.pop("pdf_figures_cache", None)

    if "pdf_figures_cache" not in st.session_state:
        with st.spinner("Extracting figures from PDF…"):
            import tempfile, pdf_figures as pf
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(st.session_state["pdf_bytes"])
                pdf_path = tmp.name
            try:
                figs = list(pf.extract_figures(pdf_path))
                st.session_state["pdf_figures_cache"] = figs
            except Exception as e:
                st.error(f"Failed to extract figures: {e}")
                return

    figs = st.session_state["pdf_figures_cache"]
    if not figs:
        st.warning("No chart figures were detected in this PDF.")
        return

    st.success(f"Detected {len(figs)} figure(s).")
    cols = st.columns(4)
    for i, (fig_bgr, meta) in enumerate(figs):
        with cols[i % 4]:
            st.image(cv2.cvtColor(fig_bgr, cv2.COLOR_BGR2RGB),
                     caption=f"#{i+1} p.{meta.get('page','?')}",
                     use_container_width=True)
            if st.button(f"Digitize #{i+1}", key=f"pdf_fig_btn_{i}"):
                st.session_state["pdf_selected_idx"] = i

    sel = st.session_state.get("pdf_selected_idx")
    if sel is not None and 0 <= sel < len(figs):
        st.divider()
        st.subheader(f"Figure #{sel+1}")
        fig_bgr, fig_meta = figs[sel]
        base = f"{os.path.splitext(st.session_state['pdf_name'])[0]}_fig{sel+1}.png"
        _render_single_image_pipeline(fig_bgr, base, infer_module, chartdete_module, config)


def paper_to_wpda_tab(config):
    """Paper PDF → figure gallery → optional ROI → wpd-auto handoff.

    No LineFormer / no ChartDete: the figure image (or a cropped ROI) is
    handed to wpd-auto (starryai) where the user does axis calibration and
    point picking. One tab replaces the Single-Image + PDF-Gallery pair for
    the wpd-auto-centric workflow.
    """
    _wpd_base = _wpd_auto_base()
    st.markdown(
        "Drop a paper PDF → pick from the auto-extracted figures → "
        "send as-is or crop by mouse drag → "
        f"off to [wpd-auto]({_wpd_base})."
    )

    try:
        import pdf_figures as _pf  # noqa: F401
    except Exception as e:
        st.error(f"PDF support unavailable: {e}")
        return

    ss = st.session_state
    k_bytes, k_name = "paper_wpda_pdf_bytes", "paper_wpda_pdf_name"
    k_figs, k_sel = "paper_wpda_figs", "paper_wpda_sel"
    k_mode = "paper_wpda_mode_extract"
    pdf_file = st.file_uploader(
        "Paper PDF", type=["pdf"], key="paper_wpda_pdf",
        help="If you already uploaded it on the Claude + KMDS tab, that one is used automatically.",
    )
    if pdf_file is not None:
        if ss.get(k_name) != pdf_file.name:
            _new_bytes = pdf_file.getvalue()
            ss[k_bytes] = _new_bytes
            ss[k_name] = pdf_file.name
            ss.pop(k_figs, None)
            ss.pop(k_sel, None)
            # Rehydrate whatever we had for this PDF in a previous
            # session (labels, KMDS JSON, pids, pulled df, …) so the
            # curator doesn't retype anything.
            if _load_session_cache(ss, _new_bytes):
                st.success(
                    "🔄 Restored previous working state "
                    "(KMDS extraction / labels / wpd-auto pids / pulled df)"
                )
    if not ss.get(k_bytes):
        st.info("Drop a PDF here.")
        return
    # Invalidate figure cache when PDF changes.
    if ss.get("_paper_wpda_prev_name") != ss.get(k_name):
        ss["_paper_wpda_prev_name"] = ss.get(k_name)
        ss.pop(k_figs, None)
        ss.pop(k_sel, None)

    extract_mode = st.radio(
        "Figure extraction mode",
        options=["Embedded image", "Full page", "DocLayout",
                 "MinerU (sub-panel split, recommended)"],
        horizontal=True, key=k_mode, index=3,
        help="MinerU: same PP-DocLayoutV2 as sd3, splits composite figures into sub-panels "
             "(local, free, runs in a separate venv)",
    )
    if ss.get("_paper_wpda_last_mode") != extract_mode:
        ss["_paper_wpda_last_mode"] = extract_mode
        ss.pop(k_figs, None)
        ss.pop(k_sel, None)

    if k_figs not in ss:
        import tempfile
        with st.spinner(f"Extracting figures… (mode={extract_mode})"):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(ss[k_bytes])
                pdf_path = tmp.name
            try:
                if extract_mode == "Embedded image":
                    import pdf_figures as pf
                    ss[k_figs] = list(pf.extract_figures(pdf_path))
                elif extract_mode.startswith("DocLayout"):
                    import pdf_figures as pf
                    if not pf.doclayout_available():
                        st.error("DocLayout-YOLO is not installed.")
                        return
                    ss[k_figs] = list(pf.extract_figures_via_doclayout(
                        pdf_path, dpi=200, conf=0.20,
                        classes=("figure",),
                    ))
                elif extract_mode.startswith("MinerU"):
                    import pdf_figures as pf
                    if not pf.mineru_subprocess_available():
                        st.error("MinerU runner isn't set up. "
                                 "Create src/mineru_runner/.venv first.")
                        return
                    ss[k_figs] = list(pf.extract_figures_via_mineru_subprocess(
                        pdf_path, dpi=200, conf=0.45, verbose=True,
                    ))
                else:  # Full page
                    import fitz as _fitz
                    zoom = 180 / 72.0
                    mat = _fitz.Matrix(zoom, zoom)
                    page_figs = []
                    doc = _fitz.open(pdf_path)
                    for pi, page in enumerate(doc, 1):
                        pix = page.get_pixmap(matrix=mat, alpha=False)
                        arr = np.frombuffer(pix.samples, dtype=np.uint8
                                            ).reshape(pix.height, pix.width, pix.n)
                        if pix.n == 3:
                            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                        elif pix.n == 4:
                            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                        page_figs.append((arr, {"page": pi, "mode": "page"}))
                    doc.close()
                    ss[k_figs] = page_figs
            except Exception as e:
                st.error(f"Figure extraction failed: {e}")
                return

    figs = ss[k_figs]
    if not figs:
        st.warning("Couldn't extract any figures from this PDF.")
        return

    st.success(f"Detected {len(figs)} figures. Click to select / deselect.")

    # Try to tag each detected figure with its paper-side figure number
    # (from KMDS extraction) so the UI label and the downstream wpd-auto
    # work name both read "Fig. 4" instead of just "#3". Falls through
    # silently when KMDS has not been extracted yet.
    _kmds_for_tag = {}
    try:
        _krt = ss.get("paper_claudeproj_json_text", "") or ""
        if _krt.strip():
            import json as _jrt
            _kmds_for_tag = _jrt.loads(_krt)
    except Exception:
        _kmds_for_tag = {}
    fig_tag_map = _detected_to_kmds_fig_map(figs, _kmds_for_tag)
    ss["paper_wpda_fig_tag_map"] = fig_tag_map

    captions = []
    for i, (_, m) in enumerate(figs):
        tag = fig_tag_map[i] if i < len(fig_tag_map) else None
        lbl = (tag or {}).get("label") if tag else None
        if lbl:
            captions.append(f"{lbl} · p.{m.get('page','?')} · det#{i+1}")
        else:
            captions.append(f"#{i+1} · p.{m.get('page','?')}")
    k_multi = "paper_wpda_multi_sel"
    if k_multi not in ss:
        ss[k_multi] = []

    import base64 as _b64g
    CELL_H = 160  # fixed image area height — keeps all cells aligned

    n_cols = min(6, len(figs))
    img_cols = st.columns(n_cols)
    for i, (fig_bgr, meta) in enumerate(figs):
        with img_cols[i % n_cols]:
            h, w = fig_bgr.shape[:2]
            tw = 240
            if w > tw:
                scale = tw / w
                thumb = cv2.resize(fig_bgr, (tw, int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            else:
                thumb = fig_bgr
            ok, buf = cv2.imencode(".png", thumb)
            if not ok:
                continue
            b64 = _b64g.b64encode(buf.tobytes()).decode("ascii")
            is_sel = i in ss[k_multi]
            border = ("3px solid #ff4b4b" if is_sel
                      else "1px solid #e0e0e0")
            bg = "#fff5f5" if is_sel else "#fff"
            # Fixed-height box with image centered via flex
            st.markdown(
                f'<div style="border:{border}; background:{bg}; '
                f'padding:4px; border-radius:6px; margin-bottom:4px; '
                f'height:{CELL_H + 20}px; display:flex; '
                f'flex-direction:column; align-items:center; '
                f'justify-content:space-between; box-sizing:border-box;">'
                f'<div style="width:100%; height:{CELL_H}px; display:flex; '
                f'align-items:center; justify-content:center; overflow:hidden;">'
                f'<img src="data:image/png;base64,{b64}" '
                f'style="max-width:100%; max-height:100%; object-fit:contain; '
                f'display:block;" />'
                f'</div>'
                f'<div style="font-size:11px; color:#555; text-align:center; '
                f'margin-top:2px;">{captions[i]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            # Editable panel label — pre-filled from the KMDS auto-tag
            # (`Fig. 4a` etc.) but curator can overwrite. KMDS extraction
            # often misses non-data panels (schematics, band structures),
            # so the auto-tag may be wrong or empty; this input is the
            # single source of truth for the downstream wpd-auto work name
            # and the pulled df_all["fig"] column.
            _default_lbl = ""
            tag = fig_tag_map[i] if i < len(fig_tag_map) else None
            if tag and tag.get("label"):
                _default_lbl = str(tag["label"])
            _lbl_key = f"paper_wpda_lbl_{i}"
            _lbl_store_key = "paper_wpda_lbl_overrides"
            _lbl_store = ss.setdefault(_lbl_store_key, {})
            # Honor curator edit when present, else re-sync with auto-tag
            # so a new KMDS extraction updates untouched labels.
            if _lbl_key not in ss:
                ss[_lbl_key] = _lbl_store.get(i, _default_lbl)
            _user_lbl = st.text_input(
                f"label #{i+1}", key=_lbl_key, label_visibility="collapsed",
                placeholder="Fig. 4a",
            )
            if _user_lbl != _lbl_store.get(i, _default_lbl):
                _lbl_store[i] = _user_lbl
                _save_session_cache(ss, ss.get(k_bytes, b""))

            btn_label = "✓ Selected" if is_sel else "Select"
            btn_type = "primary" if is_sel else "secondary"
            if st.button(btn_label, key=f"paper_wpda_sel_{i}",
                         use_container_width=True, type=btn_type):
                if is_sel:
                    ss[k_multi].remove(i)
                else:
                    ss[k_multi].append(i)
                st.rerun()

    multi_sel = ss[k_multi]

    select_all_col, clear_col, _spacer = st.columns([1, 1, 4])
    with select_all_col:
        if st.button("Select all", use_container_width=True,
                     key="paper_wpda_sel_all"):
            ss[k_multi] = list(range(len(figs)))
            st.rerun()
    with clear_col:
        if st.button("Clear selection", use_container_width=True,
                     key="paper_wpda_sel_clear"):
            ss[k_multi] = []
            st.rerun()

    st.divider()
    # ── Step 2: Auto digitize + create works in wpd-auto ──
    st.subheader("2. Auto digitize → register in wpd-auto")
    # Prefill from the sidebar session user so the wpd-auto X-WPD-User
    # header and the local DB file both use the same identity. The user
    # can still override it here (e.g. to post to wpd-auto under a
    # different name without switching DBs).
    user_col, btn_col = st.columns([1, 3])
    with user_col:
        batch_user = st.text_input(
            "wpd-auto user",
            value=_current_user(),
            key="paper_wpda_batch_user",
            help="Recommended: keep this in sync with the sidebar 👤 User. "
                 "Changing just this field posts to wpd-auto under a different "
                 "name while the local DB still uses the original user.",
        )
    with btn_col:
        st.write("")
        run_btn = st.button(
            f"🤖 Auto digitize {len(multi_sel)} figures → create in wpd-auto",
            disabled=not multi_sel, type="primary",
            use_container_width=True, key="paper_wpda_auto_batch",
            help="Extract + calibrate each figure → create a wpd-auto work "
                 "with calibration and points. Review / edit in the iframe below, "
                 "then pull all as CSV at the end.",
        )
    extract_method = st.radio(
        "Extraction engine",
        options=["markernet", "linenet", "lineformer", "barnet"],
        format_func=lambda m: {
            "markernet":  "MarkerNet (scatter / point markers)",
            "linenet":    "LineNet (line plots, 24h)",
            "lineformer": "LineFormer (line plots, 09–17)",
            "barnet":     "BarNet (vertical bar charts)",
        }[m],
        horizontal=True, index=0, key="paper_wpda_extract_method",
        help="The 4 auto digitize engines available in wpd-auto 0.3.0. "
             "Pick based on the figure type.",
    )
    with st.expander("Advanced settings (per-engine thresholds)"):
        th_col, grp_col = st.columns(2)
        with th_col:
            mn_threshold = st.slider(
                "Peak / Line threshold",
                min_value=0.05, max_value=0.9, value=0.25, step=0.05,
                key="paper_wpda_mn_threshold",
                help="Peak threshold for MarkerNet / BarNet, line-score threshold "
                     "for LineFormer / LineNet. Lower = more sensitive, more false positives.",
            )
        with grp_col:
            mn_group = st.slider(
                "Series grouping distance (markernet only)",
                min_value=0.1, max_value=1.0, value=0.5, step=0.05,
                key="paper_wpda_mn_group",
                help="MarkerNet only. Tolerance used to group points into the same series.",
            )
        sample_interval = st.slider(
            "Line sample step px (linenet / lineformer only)",
            min_value=1, max_value=50, value=10, step=1,
            key="paper_wpda_sample_interval",
            help="Sampling interval in pixels along the curve for LineNet / LineFormer.",
        )

    if run_btn and multi_sel:
        import requests as _rqa, uuid as _uuid, hashlib as _hash, json as _jwa
        api_base = _wpd_auto_api_base()
        col_base = f"{api_base}/collect"
        h_user = {"X-WPD-User": batch_user or "atsumitanaka"}
        # Fetch the live wpd-auto version/build/commit from /healthz so the
        # telemetry sent with each project record is attributed to the
        # actually-deployed frontend (otherwise the backend sees stale
        # app_build / app_commit from an older client). Falls back to the
        # last-known production values if the fetch fails.
        app_version = "0.3.0"
        app_build = 82
        app_commit = "379acbd0c0c276bf44ffeb4ae3a240116ab6be67"
        try:
            _hz = _rqa.get(_wpd_auto_api_root() + "healthz",
                            timeout=5).json()
            _app = _hz.get("app") or {}
            app_version = _app.get("version", app_version)
            app_build = _app.get("build", app_build)
            app_commit = _app.get("commit", app_commit)
            st.caption(
                f"wpd-auto running version: {app_version} · build {app_build} "
                f"· {app_commit[:8]}"
            )
        except Exception as _e:
            st.caption(
                f"Failed to fetch wpd-auto /healthz → using defaults "
                f"({app_version} · build {app_build}): {type(_e).__name__}"
            )
        palette = [[200,0,0,255],[0,150,0,255],[0,100,200,255],[200,100,0,255],
                   [150,0,200,255],[0,150,150,255],[180,180,0,255],[100,50,150,255]]
        prog = st.progress(0.0, text=f"Processing (0/{len(multi_sel)})")
        pids = []
        errs = []
        # Shape → legend label map, built from the first figure(s) that have a
        # visible legend. Later figures without legend inherit these labels.
        shape_label_map = {}

        # Load KMDS sample_markers once, grouped per fig (positional index).
        import json as _jkm
        import ald_db as _ald_r
        _kmds_reg = {}
        _kr_reg = ss.get("paper_claudeproj_json_text", "") or ""
        if _kr_reg.strip():
            try:
                _kmds_reg = _jkm.loads(_kr_reg)
            except Exception:
                _kmds_reg = {}
        _figs_reg = _ald_r._find_figures(_kmds_reg) if _kmds_reg else []
        _name_map_reg = {}
        if _kmds_reg:
            _pub_reg = _kmds_reg.get("metadata", {}).get("publication",
                                                         _kmds_reg)
            for sm in _pub_reg.get("samples") or []:
                if isinstance(sm, dict):
                    _sid = str(sm.get("sample local id")
                               or sm.get("sample_local_id") or "")
                    if _sid:
                        _name_map_reg[_sid] = sm.get("name") or _sid

        def _collect_markers_from_graphs(graphs):
            """Merge sample_markers across a list of graphs; first-non-empty wins."""
            acc = {}
            for g in graphs or []:
                if not isinstance(g, dict):
                    continue
                for m in g.get("sample_markers") or []:
                    if not isinstance(m, dict):
                        continue
                    sid = str(m.get("sample local id") or "")
                    if not sid:
                        continue
                    cur = acc.setdefault(sid, {})
                    for k_src, k_dst in (("color", "color_hex"),
                                         ("shape", "shape"),
                                         ("line_style", "line_style")):
                        if not cur.get(k_dst) and m.get(k_src):
                            cur[k_dst] = m.get(k_src)
            return acc

        # Paper-wide marker pool: union across ALL figures. Used as fallback
        # when a specific sub-panel has no legend of its own (common when a
        # composite figure's shared legend lives in only one sub-panel).
        _paper_marker_pool = {}
        for _f in _figs_reg or []:
            if isinstance(_f, dict):
                for sid, meta in _collect_markers_from_graphs(
                        _f.get("graphs") or []).items():
                    cur = _paper_marker_pool.setdefault(sid, {})
                    for k in ("color_hex", "shape", "line_style"):
                        if not cur.get(k) and meta.get(k):
                            cur[k] = meta.get(k)

        def _markers_for_fig(fig_1based: int):
            """Return list of {sid, name, color_hex, shape, line_style}.
            Fig-specific markers first; falls back to the paper-wide pool
            when this fig has none of its own (shared-legend composite)."""
            idx = int(fig_1based) - 1
            acc = {}
            if 0 <= idx < len(_figs_reg) and isinstance(_figs_reg[idx], dict):
                acc = _collect_markers_from_graphs(
                    _figs_reg[idx].get("graphs") or [])
            if not acc:
                acc = _paper_marker_pool
            return [{"sid": sid,
                     "name": _name_map_reg.get(sid, sid),
                     "color_hex": meta.get("color_hex"),
                     "shape": meta.get("shape"),
                     "line_style": meta.get("line_style")}
                    for sid, meta in acc.items()]

        def _all_sample_names_for_fig(fig_1based: int):
            """Return KMDS sample names plotted in this fig, in legend order.

            Pulls from each graph's `samples[]` (which lists every series,
            not just the ones with a resolved marker) so the greedy name-
            fill below has the full list to work with — not just the
            subset `sample_markers[]` could identify by shape+color.
            Falls back to the paper-wide samples[] when per-fig is empty.
            """
            idx = int(fig_1based) - 1
            order = []
            seen = set()

            def _push(sid):
                nm = _name_map_reg.get(str(sid), str(sid))
                if nm and nm not in seen:
                    seen.add(nm)
                    order.append(nm)

            if 0 <= idx < len(_figs_reg) and isinstance(_figs_reg[idx], dict):
                for g in _figs_reg[idx].get("graphs") or []:
                    if not isinstance(g, dict):
                        continue
                    for s in g.get("samples") or []:
                        sid = (s.get("sample local id")
                                or s.get("sample_local_id")
                                or s) if isinstance(s, dict) else s
                        if sid:
                            _push(sid)
            if not order:
                # Paper-wide fallback: every sample in the publication.
                for sid in _name_map_reg.keys():
                    _push(sid)
            return order

        def _hex_to_rgb_r(h):
            if not h:
                return None
            s = str(h).strip().lstrip("#")
            if len(s) != 6:
                return None
            try:
                return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
            except ValueError:
                return None

        _SHAPE_ALIASES = {
            "triangle": ("triangle_up", "triangle_down",
                         "triangle_left", "triangle_right",
                         "open_triangle_up", "open_triangle_down"),
            "circle": ("circle", "open_circle", "dot"),
            "square": ("square", "open_square"),
            "diamond": ("diamond", "open_diamond"),
            "star": ("star",),
            "cross": ("cross", "x"),
            "plus": ("plus",),
        }

        def _shape_matches(wpd_shape: str, kmds_shape: str) -> bool:
            if not wpd_shape or not kmds_shape:
                return False
            w = wpd_shape.lower()
            k = kmds_shape.lower()
            if w == k:
                return True
            return k in _SHAPE_ALIASES.get(w, ())

        def _best_kmds_match(wpd_shape, wpd_rgb, markers,
                             color_thresh: float = 90.0):
            """Pick the KMDS sample closest to the extracted series. Prefers
            shape+color match; falls back to color-only within threshold."""
            if not markers:
                return None
            scored = []
            for m in markers:
                k_rgb = _hex_to_rgb_r(m.get("color_hex"))
                d_color = None
                if wpd_rgb and k_rgb:
                    d_color = ((wpd_rgb[0]-k_rgb[0])**2
                               + (wpd_rgb[1]-k_rgb[1])**2
                               + (wpd_rgb[2]-k_rgb[2])**2) ** 0.5
                shape_ok = _shape_matches(wpd_shape, m.get("shape") or "")
                scored.append((m, d_color, shape_ok))
            # Prefer shape-matched with best color
            shape_hits = [(m, d) for (m, d, ok) in scored
                          if ok and d is not None and d <= color_thresh]
            if shape_hits:
                shape_hits.sort(key=lambda t: t[1])
                return shape_hits[0][0]
            # Fallback: color-only within threshold
            color_hits = [(m, d) for (m, d, _ok) in scored
                          if d is not None and d <= color_thresh]
            if color_hits:
                color_hits.sort(key=lambda t: t[1])
                return color_hits[0][0]
            return None

        for i, fig_idx in enumerate(multi_sel, 1):
            fig_bgr, meta = figs[fig_idx]
            ok, buf = cv2.imencode(".png", fig_bgr)
            if not ok:
                errs.append((fig_idx, "encode fail"))
                continue
            blob = buf.tobytes()
            try:
                prog.progress((i - 0.7) / len(multi_sel),
                              text=f"Figure {i}/{len(multi_sel)}: calibrate")
                rc = _rqa.post(f"{api_base}/calibrate",
                               headers={**h_user, "Content-Type":"image/png"},
                               data=blob, timeout=120)
                cal = rc.json() if rc.status_code == 200 else None
                prog.progress((i - 0.4) / len(multi_sel),
                              text=f"Figure {i}/{len(multi_sel)}: extract")
                # Build per-method query string. The three Line/Bar engines
                # ignore series_threshold; markernet ignores interval. Legend-
                # naming is on by default server-side for the engines that
                # support it.
                if extract_method == "markernet":
                    _qs = (f"method=markernet&threshold={mn_threshold}"
                           f"&series_threshold={mn_group}&legend=1")
                elif extract_method == "linenet":
                    _qs = (f"method=linenet&threshold={mn_threshold}"
                           f"&interval={sample_interval}&legend=1")
                elif extract_method == "lineformer":
                    _qs = (f"method=lineformer&threshold={mn_threshold}"
                           f"&interval={sample_interval}")
                else:  # barnet
                    _qs = f"method=barnet&threshold={mn_threshold}"
                re_ = _rqa.post(
                    f"{api_base}/extract?{_qs}",
                    headers={**h_user, "Content-Type":"image/png"},
                    data=blob, timeout=180,
                )
                if re_.status_code != 200:
                    errs.append((fig_idx, f"extract HTTP {re_.status_code}"))
                    continue
                ex = re_.json()
                # Pull axes from calibrate
                ax_x = ax_y = None
                frames = (cal or {}).get("frames") if cal else []
                if frames:
                    axes = frames[0].get("axes", {})
                    ax_x = axes.get("x") if axes.get("x",{}).get("status")=="ok" else None
                    ax_y = axes.get("y") if axes.get("y",{}).get("status")=="ok" else None

                # Build axesColl from ticks
                axesColl = []
                if ax_x and ax_y and ax_x.get("ticks") and ax_y.get("ticks"):
                    xt = ax_x["ticks"]; yt = ax_y["ticks"]
                    if len(xt) >= 2 and len(yt) >= 2:
                        xs = [xt[0], xt[-1]]; ys = [yt[0], yt[-1]]
                        axesColl = [{
                            "name":"XY","type":"XYAxes",
                            "isLogX":False,"isLogY":False,"noRotation":False,
                            "calibrationPoints":[
                                {"px":xs[0]["x"],"py":xs[0]["y"],
                                 "dx":str(xs[0]["value"]),"dy":"0","dz":None},
                                {"px":xs[1]["x"],"py":xs[1]["y"],
                                 "dx":str(xs[1]["value"]),"dy":"0","dz":None},
                                {"px":ys[0]["x"],"py":ys[0]["y"],
                                 "dx":"0","dy":str(ys[0]["value"]),"dz":None},
                                {"px":ys[1]["x"],"py":ys[1]["y"],
                                 "dx":"0","dy":str(ys[1]["value"]),"dz":None},
                            ],
                        }]

                # --- Color sampling: returns (bucket_key, rgb_or_None) ---
                import numpy as _np
                def _sample_series_color(points):
                    if not points:
                        return "none", None
                    H, W = fig_bgr.shape[:2]
                    samples = []
                    step = max(1, len(points) // 25)
                    for px, py in points[::step]:
                        xi = int(round(px)); yi = int(round(py))
                        if 0 <= xi < W and 0 <= yi < H:
                            samples.append(fig_bgr[yi, xi].astype(int))
                    if not samples:
                        return "none", None
                    med = _np.median(_np.array(samples), axis=0).astype(int)
                    b, g, r = int(med[0]), int(med[1]), int(med[2])
                    if min(r, g, b) > 220:
                        return "any", None
                    bucket = f"#{r//32}{g//32}{b//32}"
                    return bucket, (r, g, b)

                series_meta = []
                for s in ex.get("series", []):
                    shape = (s.get("label") or "").strip().lower()
                    color_key, rgb = _sample_series_color(s.get("points", []))
                    series_meta.append((shape, color_key, rgb, s))

                # Record legend labels keyed by (shape, color) so triangle-red
                # and triangle-green keep separate identities.
                LEG_CONF_MIN = 0.5
                for shape, color_key, _rgb, s in series_meta:
                    lab = (s.get("legend_label") or "").strip()
                    conf = s.get("legend_confidence") or 0.0
                    if shape and lab and conf >= LEG_CONF_MIN:
                        shape_label_map.setdefault((shape, color_key), lab)

                # KMDS sample_markers for THIS fig (positional: fig_1based)
                _fig_markers = _markers_for_fig(fig_idx + 1)
                _n_markers = sum(1 for m in _fig_markers if m.get("color_hex"))
                st.caption(
                    f"  fig #{fig_idx + 1}: KMDS sample_markers "
                    f"{_n_markers}/{len(_fig_markers)} entries "
                    f"(with color / total; if 0 then color matching won't work)"
                )

                # Build datasetColl from extracted points
                datasetColl = []
                for si, (shape, color_key, rgb, s) in enumerate(series_meta):
                    pts = s.get("points", [])
                    data_pts = []
                    for px, py in pts:
                        if ax_x and ax_y:
                            try:
                                xv = (px - ax_x["intercept"]) / ax_x["slope"]
                                yv = (py - ax_y["intercept"]) / ax_y["slope"]
                            except Exception:
                                xv, yv = px, py
                        else:
                            xv, yv = px, py
                        data_pts.append({"x":px, "y":py, "value":[xv, yv]})
                    # Resolve series name:
                    #   1. own legend_label (confident)
                    #   2. (shape, color) match from global map
                    #   3. (shape, any) match (color info failed)
                    #   4. KMDS sample_markers match by shape+color ← NEW
                    #   5. fall back to raw shape name
                    own_lab = (s.get("legend_label") or "").strip()
                    conf = s.get("legend_confidence") or 0.0
                    kmds_hit = _best_kmds_match(shape, rgb, _fig_markers)
                    if own_lab and conf >= LEG_CONF_MIN:
                        series_name = own_lab
                    elif (shape, color_key) in shape_label_map:
                        series_name = shape_label_map[(shape, color_key)]
                    elif (shape, "any") in shape_label_map:
                        series_name = shape_label_map[(shape, "any")]
                    elif kmds_hit:
                        series_name = kmds_hit["name"]
                    else:
                        # Try partial: any color key for this shape
                        candidates = [v for (sh, _ck), v
                                      in shape_label_map.items()
                                      if sh == shape]
                        if len(candidates) == 1:
                            series_name = candidates[0]
                        else:
                            series_name = (s.get("label") or f"series {si+1}")
                            if color_key and color_key not in ("none","any"):
                                series_name = f"{series_name} {color_key}"
                    # Use the actual sampled series colour so wpd-auto's
                    # Datasets list swatch matches the chart marker colour.
                    if rgb:
                        color_rgb = [rgb[0], rgb[1], rgb[2], 255]
                    else:
                        color_rgb = palette[si % len(palette)]
                    datasetColl.append({
                        "name": series_name,
                        # Always point at "XY" so that if auto-calibration
                        # failed and the user later calibrates by hand in
                        # wpd-auto, the dataset becomes live immediately
                        # (otherwise the Dataset panel shows "Axes: None"
                        # and View Data stays empty).
                        "axesName": "XY",
                        "colorRGB": color_rgb,
                        "metadataKeys": [],
                        "data": data_pts,
                        "autoDetectionData": None,
                    })

                # Greedy KMDS-name reassignment: after shape+color matching,
                # datasets still carrying a generic shape name ("triangle",
                # "circle #644", "series 3") are reassigned to any KMDS
                # sample name that no dataset has claimed yet. KMDS
                # extraction often populates samples[] fully (x=0 / x=0.5 …)
                # but sample_markers[] only sparsely — this closes that gap
                # so the wpd-auto Datasets list reads like the paper.
                def _is_generic_name(nm: str) -> bool:
                    """Shape-only ('triangle'), shape+color ('circle #644'),
                    or 'series N' — all the fallback branches of the naming
                    cascade above."""
                    if not nm:
                        return True
                    n = nm.strip().lower()
                    import re as _re_gn
                    if n in _SHAPE_ALIASES or n in {"dot", "x", "cross",
                                                      "plus"}:
                        return True
                    if _re_gn.match(r"^(open_)?(triangle|square|circle"
                                     r"|diamond|star|cross|plus|dot|x)"
                                     r"(_\w+)?\s*(#[0-9a-f]+)?$", n):
                        return True
                    if _re_gn.match(r"^series\s*\d+$", n):
                        return True
                    return False

                _all_kmds_names = _all_sample_names_for_fig(fig_idx + 1)
                _claimed = {d["name"] for d in datasetColl
                            if not _is_generic_name(d["name"])}
                _unclaimed = [n for n in _all_kmds_names
                              if n and n not in _claimed]
                for d in datasetColl:
                    if _is_generic_name(d["name"]) and _unclaimed:
                        d["name"] = _unclaimed.pop(0)

                # Merge datasets that resolved to the same name (markernet
                # sometimes returns duplicate series — open+filled markers, or
                # sub-panel bleed). Keep first-seen order and colour.
                merged = {}
                merge_order = []
                for ds in datasetColl:
                    nm = ds["name"]
                    if nm in merged:
                        # Sort then de-dupe nearby points to avoid pile-up
                        existing = merged[nm]["data"]
                        existing.extend(ds["data"])
                    else:
                        merged[nm] = ds
                        merge_order.append(nm)
                # Within each merged dataset, dedupe near-identical points
                for nm in merge_order:
                    pts = merged[nm]["data"]
                    pts.sort(key=lambda p: (p.get("x", 0), p.get("y", 0)))
                    kept = []
                    for p in pts:
                        if not kept:
                            kept.append(p); continue
                        last = kept[-1]
                        if (abs(p["x"] - last["x"]) < 1.5 and
                                abs(p["y"] - last["y"]) < 1.5):
                            continue  # drop near-duplicate pixel point
                        kept.append(p)
                    merged[nm]["data"] = kept
                datasetColl = [merged[nm] for nm in merge_order]

                # Upload image + create project with data
                sha = _hash.sha256(blob).hexdigest()
                cid = str(_uuid.uuid4()); sid = str(_uuid.uuid4())
                pid = str(_uuid.uuid4())
                # Prefer the curator-edited label ("Fig. 4a" etc.) when
                # present, else the KMDS auto-tag, else positional index.
                # Labels like "Fig. 4a" become "fig4a" in the work name.
                _lbl_store = ss.get("paper_wpda_lbl_overrides") or {}
                _user_lbl = (_lbl_store.get(fig_idx) or "").strip()
                _fig_tag_map = ss.get("paper_wpda_fig_tag_map") or []
                _tag_entry = (_fig_tag_map[fig_idx]
                              if fig_idx < len(_fig_tag_map) else None)
                _tag_num = (_tag_entry or {}).get("numeric") if _tag_entry else None
                _tag_panel = (_tag_entry or {}).get("panel") if _tag_entry else None
                import re as _re_lbl
                # Parse user override — "Fig.4a" / "fig 4a" / "S2b" /
                # "Fig. S12c" → (int_or_prefixed_str_for_number, letter).
                # Falls through silently when input is empty or unparseable.
                if _user_lbl:
                    _ulbm = _re_lbl.search(
                        r"(S?)0*(\d+)\s*([a-z]?)",
                        _user_lbl, flags=_re_lbl.IGNORECASE,
                    )
                    if _ulbm:
                        _prefix = _ulbm.group(1).upper()
                        _digits = _ulbm.group(2)
                        _letter = (_ulbm.group(3) or "").lower()
                        # paper_fig stays int when no "S" prefix (back-compat
                        # with int-keyed axis_props lookup); supplementary
                        # figures become e.g. "S2" string.
                        try:
                            _tag_num = (int(_digits) if not _prefix
                                        else f"{_prefix}{_digits}")
                        except ValueError:
                            pass
                        if _letter:
                            _tag_panel = _letter
                _resolved_lbl = _user_lbl or (_tag_entry or {}).get("label")
                if _resolved_lbl:
                    _fig_part = _re_lbl.sub(r"[^A-Za-z0-9]+", "",
                                             str(_resolved_lbl)).lower()
                    if not _fig_part:
                        _fig_part = f"fig{fig_idx+1}"
                elif _tag_num is not None:
                    _fig_part = (f"fig{_tag_num}{_tag_panel}"
                                 if _tag_panel else f"fig{_tag_num}")
                else:
                    _fig_part = f"fig{fig_idx+1}"
                name = (f"{ss.get(k_name,'paper').replace('.pdf','')}"
                        f"_{_fig_part}_p{meta.get('page','?')}.png")
                r_img = _rqa.put(
                    f"{col_base}/images/{sha}?client_id={cid}&session_id={sid}",
                    headers={**h_user, "Content-Type":"image/png"},
                    data=blob, timeout=60,
                )
                if r_img.status_code != 200:
                    errs.append((fig_idx, f"image HTTP {r_img.status_code}"))
                    continue
                body = {
                    "client_id":cid, "session_id":sid,
                    "app_commit":app_commit, "app_version":app_version,
                    "app_build":app_build, "t":0, "seq":i, "project_id":pid,
                    "wpd_json": _jwa.dumps({
                        "version":[4,2], "axesColl":axesColl,
                        "datasetColl":datasetColl, "measurementColl":[],
                    }),
                    "data":{
                        "reason":"ald-auto-batch",
                        "files":[{"index":0,"name":name,"type":"image/png",
                                  "size":len(blob),"sha256":sha}],
                        "view":{"file_index":0},
                        "viewport":{"w":1200,"h":900},
                        "datasets":[], "drafts":[], "candidates":[], "starrydata":[],
                    },
                }
                r_proj = _rqa.post(f"{col_base}/project",
                    headers={**h_user, "Content-Type":"application/json"},
                    data=_jwa.dumps(body), timeout=30)
                if r_proj.status_code != 200:
                    errs.append((fig_idx, f"project HTTP {r_proj.status_code}"))
                    continue
                pids.append({"fig": fig_idx, "page": meta.get("page"),
                             "project_id": pid,
                             "paper_fig": _tag_num,
                             "fig_label": _resolved_lbl,
                             "fig_panel": _tag_panel,
                             "series_count": len(datasetColl),
                             "point_count": sum(len(d["data"]) for d in datasetColl),
                             "calibrated": bool(axesColl)})
            except Exception as e:
                errs.append((fig_idx, f"{type(e).__name__}: {e}"))
            prog.progress(i / len(multi_sel),
                          text=f"Done ({i}/{len(multi_sel)})")

        ss["paper_wpda_pids"] = pids
        _save_session_cache(ss, ss.get(k_bytes, b""))
        try:
            import ald_db as _ald_log
            _ald_log.log_action(
                _user_db_path(), user=_current_user(),
                action="wpd_auto_create",
                pdf_name=ss.get(k_name),
                pdf_hash=_pdf_hash(ss.get(k_bytes, b"")),
                details={"created": len(pids),
                          "failed": len(errs),
                          "method": extract_method},
            )
        except Exception:
            pass
        prog.progress(1.0, text="All done")
        if pids:
            st.success(
                f"✅ Created {len(pids)} works in wpd-auto "
                f"(calibration ok: {sum(1 for p in pids if p['calibrated'])}). "
                "Open each one under **My work** in the iframe below to review / edit."
            )
        if errs:
            with st.expander(f"⚠️ {len(errs)} failed"):
                for i, msg in errs:
                    st.caption(f"#{i+1}: {msg}")

    st.divider()
    # ── Step 3: wpd-auto iframe for review/manual fix ──
    st.subheader("3. Review and manually fix in wpd-auto")
    import streamlit.components.v1 as components
    _wpd_src3 = _wpd_auto_base()
    _wpd_bust3 = st.session_state.get("_wpd_iframe_bust", 0)
    if st.button("🔄 Reload wpd-auto iframe",
                 key="wpd_iframe_reload_3",
                 help="Force the wpd-auto side of the iframe to reload "
                      "(adds a query to src to bypass browser cache)."):
        st.session_state["_wpd_iframe_bust"] = _wpd_bust3 + 1
        st.rerun()
    _wpd_src3_busted = (f"{_wpd_src3}?_={_wpd_bust3}"
                        if _wpd_bust3 else _wpd_src3)
    components.html(
        f"""
<style>
  #wpda-frame {{ width:100%; height:820px; border:1px solid #ddd;
    border-radius:4px; }}
</style>
<iframe id="wpda-frame"
        src="{_wpd_src3_busted}"
        allow="clipboard-read; clipboard-write"></iframe>
""",
        height=840,
    )
    st.caption(f"iframe src: `{_wpd_src3_busted}` (switch in the sidebar)")

    st.divider()
    # ── Unit info from the current KMDS, shown BEFORE pulling data so the
    # user can confirm which physical unit each axis is in. The actual SI
    # conversion happens after Step 4 using axis['SI conversion'] formulas.
    _kr_pre = ss.get("paper_claudeproj_json_text", "") or ""
    if _kr_pre.strip():
        try:
            import json as _ju_pre
            _kmds_pre = _ju_pre.loads(_kr_pre)
            _render_unit_sources_table(
                _kmds_pre, title_suffix=" (check all units in the paper at once)")
        except Exception as e:
            st.caption(f"unit_sources display failed: {type(e).__name__}: {e}")
    else:
        st.caption(
            "ℹ️ Extract KMDS on the Claude+KMDS tab first, then the axis "
            "labels / captions / body-text units for each graph show up here."
        )

    st.divider()
    # ── Step 4: Pull all results & export ──
    st.subheader("4. Pull all results")
    pids_list = ss.get("paper_wpda_pids", [])
    if not pids_list:
        st.info("Register works in wpd-auto via Step 2 first.")
    else:
        fig_labels = ", ".join(
            (p.get("fig_label") or f"fig#{p['fig']+1}")
            for p in pids_list[:10])
        more = "..." if len(pids_list) > 10 else ""
        st.caption(f"Registered: {len(pids_list)} works ({fig_labels}{more})")
        if st.button(
            f"🔄 Pull XY data from {len(pids_list)} works",
            type="primary", use_container_width=True,
            key="paper_wpda_pull_all",
        ):
            import requests as _rqp, json as _jp, pandas as _pdp
            api_base = _wpd_auto_api_base()
            h_user = {"X-WPD-User": batch_user or "atsumitanaka"}

            # --- Build KMDS sample_name → sample_id lookup (if KMDS exists) ---
            kmds_name_to_id = {}
            kmds_raw = ss.get("paper_claudeproj_json_text", "") or ""
            kmds_debug = []

            def _norm_name(s):
                """Normalize a sample name for matching: lowercase + strip all
                whitespace so 'x = 0' and 'x=0' match."""
                return "".join(str(s or "").lower().split())

            def _find_samples(node, out, depth=0):
                """Recursively find 'samples' arrays anywhere in the JSON."""
                if depth > 8 or node is None:
                    return
                if isinstance(node, dict):
                    for k, v in node.items():
                        if isinstance(k, str) and k.lower() == "samples" \
                                and isinstance(v, list):
                            out.extend(v)
                        _find_samples(v, out, depth + 1)
                elif isinstance(node, list):
                    for v in node:
                        _find_samples(v, out, depth + 1)

            if not kmds_raw.strip():
                kmds_debug.append(
                    "KMDS JSON not extracted yet (run 🚀 Start extraction on the Claude+KMDS tab to enable sample_id linking)"
                )
            else:
                try:
                    kmds_data = _jp.loads(kmds_raw)
                    samples_all = []
                    _find_samples(kmds_data, samples_all)
                    for sm in samples_all:
                        if not isinstance(sm, dict):
                            continue
                        nm = str(sm.get("name") or "").strip()
                        sid = (sm.get("sample local id")
                               or sm.get("sample_local_id")
                               or sm.get("id"))
                        if nm and sid:
                            # Keyed by normalized name; first-wins on collision
                            kmds_name_to_id.setdefault(_norm_name(nm),
                                                       (str(sid), nm))
                    if not samples_all:
                        kmds_debug.append(
                            f"No samples[] found in KMDS "
                            f"(top keys: {list(kmds_data.keys())[:10]})"
                        )
                    elif not kmds_name_to_id:
                        example = samples_all[0] if samples_all else {}
                        kmds_debug.append(
                            "samples exist but name+id couldn't be read. Example keys: "
                            + ", ".join(sorted(example.keys())[:12])
                        )
                    else:
                        preview = [(orig, sid) for (sid, orig)
                                   in list(kmds_name_to_id.values())[:6]]
                        kmds_debug.append(
                            f"KMDS match candidates ({len(kmds_name_to_id)}): "
                            + ", ".join(f"{n}→{i}" for n, i in preview)
                            + (" ..." if len(kmds_name_to_id) > 6 else "")
                        )
                except Exception as e:
                    kmds_debug.append(f"KMDS JSON parse failed: {e}")
            for msg in kmds_debug:
                st.caption("ℹ️ " + msg)

            prog2 = st.progress(0.0, text="Pulling…")
            rows = []
            series_meta = {}  # {fig_1based: {label: {"color_hex": "#rrggbb"}}}
            def _rgb_to_hex(rgb_tuple):
                try:
                    r, g, b = (int(round(float(c))) for c in rgb_tuple[:3])
                    r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))
                    return f"#{r:02x}{g:02x}{b:02x}"
                except Exception:
                    return None
            for i, p in enumerate(pids_list, 1):
                try:
                    r = _rqp.get(
                        f"{api_base}/collect/works/{p['project_id']}",
                        headers=h_user, timeout=30,
                    )
                    if r.status_code != 200:
                        continue
                    wpd_str = r.json().get("wpd_json", "")
                    if not wpd_str:
                        continue
                    proj = _jp.loads(wpd_str)
                    # Panel-aware grouping: use the full label
                    # ("Fig. 4a") as the group key so 4a and 4b stay
                    # separate per-fig views. fig_num keeps just the
                    # number (int for "4", str for "S2") for the
                    # Section 4.5 axis_props lookup. Positional
                    # fallback when nothing resolved.
                    fig_num = (p.get("paper_fig")
                               if p.get("paper_fig") is not None
                               else p["fig"] + 1)
                    fig_label_str = (p.get("fig_label")
                                     or (f"Fig. {fig_num}" if fig_num else ""))
                    fig_1 = fig_label_str or f"#{p['fig']+1}"
                    for ds in proj.get("datasetColl", []):
                        label = ds.get("name", "unnamed")
                        match = kmds_name_to_id.get(_norm_name(label))
                        sid = match[0] if match else ""
                        # Unify the displayed series name with the KMDS
                        # canonical sample name when the fuzzy match hit,
                        # so DB rows, SD2 paste CSVs and the per-fig view
                        # all read the paper's own naming instead of
                        # wpd-auto's possibly-edited label.
                        canon_name = match[1] if match else label
                        # Extract color from wpd-auto (several possible fields)
                        color_hex = None
                        for src in (ds.get("colorRGB"),
                                    (ds.get("autoDetectionData") or {}).get("fgColor"),
                                    (ds.get("autoDetectionData") or {}).get("color"),
                                    ds.get("color")):
                            if src:
                                color_hex = _rgb_to_hex(src)
                                if color_hex:
                                    break
                        series_meta.setdefault(fig_1, {})[canon_name] = {
                            "color_hex": color_hex,
                        }
                        for pt in ds.get("data", []):
                            v = pt.get("value") or []
                            if len(v) >= 2:
                                rows.append({
                                    "fig": fig_1,
                                    "fig_num": fig_num,
                                    "fig_label": fig_label_str,
                                    "page": p.get("page"),
                                    "sample_id": sid,
                                    "sample_name": canon_name,
                                    "x": float(v[0]), "y": float(v[1]),
                                })
                except Exception:
                    pass
                prog2.progress(i / len(pids_list),
                               text=f"{i}/{len(pids_list)}")
            ss["paper_wpda_series_meta"] = series_meta
            prog2.progress(1.0, text="Done")
            if rows:
                df_all = _pdp.DataFrame(rows)
                # Coerce x/y to numeric so sort_values uses natural order
                # (lexical sort put "10" before "2" on string-typed columns).
                df_all["x"] = _pdp.to_numeric(df_all["x"], errors="coerce")
                df_all["y"] = _pdp.to_numeric(df_all["y"], errors="coerce")
                df_all = (df_all.dropna(subset=["x", "y"])
                                .sort_values(["fig", "sample_name", "x"])
                                .reset_index(drop=True))
                ss["paper_wpda_pulled_df"] = df_all
                _save_session_cache(ss, ss.get(k_bytes, b""))
                try:
                    import ald_db as _ald_log
                    _ald_log.log_action(
                        _user_db_path(), user=_current_user(),
                        action="wpd_auto_pull",
                        pdf_name=ss.get(k_name),
                        pdf_hash=_pdf_hash(ss.get(k_bytes, b"")),
                        details={"points": int(len(df_all)),
                                  "series": int(df_all['sample_name'].nunique()),
                                  "figs": int(df_all['fig'].nunique())},
                    )
                except Exception:
                    pass
                unlinked = (df_all["sample_id"] == "").sum()
                st.success(
                    f"✅ Pulled {len(df_all)} points / "
                    f"{df_all['sample_name'].nunique()} series / "
                    f"{df_all['fig'].nunique()} figures "
                    f"(KMDS link: {len(df_all)-unlinked}/{len(df_all)} points)"
                )
            else:
                st.warning("No points were pulled. Check that they were saved in wpd-auto.")

        # Show pulled data if present — per-fig view (table left, chart right)
        if "paper_wpda_pulled_df" in ss:
            df_all = ss["paper_wpda_pulled_df"]
            st.download_button(
                "⬇️ Download CSV (all rows, long format)",
                data=df_all.to_csv(index=False).encode("utf-8"),
                file_name="wpda_batch_pulled.csv",
                mime="text/csv",
                key="paper_wpda_pulled_dl",
                use_container_width=True,
            )
            st.markdown("**Per-figure view:**")
            fig_ids = sorted(df_all["fig"].dropna().unique().tolist())
            sel_fig_pulled = st.selectbox(
                "Pick a fig",
                options=fig_ids,
                key="paper_wpda_pulled_fig_pick",
            )
            sub_df = df_all[df_all["fig"] == sel_fig_pulled].reset_index(drop=True)
            # Slugify the fig label for file names / widget keys since
            # "Fig. 4a" contains spaces and a dot that break filenames
            # and confuse Streamlit's unique-key tracking.
            import re as _re_fslug
            _fig_slug = _re_fslug.sub(r"[^A-Za-z0-9]+", "",
                                        str(sel_fig_pulled)) or "fig"
            tbl_col, chart_col = st.columns([1, 2])
            with tbl_col:
                st.caption(
                    f"{sel_fig_pulled}: "
                    f"{sub_df['sample_name'].nunique()} series / "
                    f"{len(sub_df)} points"
                )
                st.dataframe(
                    sub_df[["sample_id", "sample_name", "x", "y"]],
                    use_container_width=True, hide_index=True, height=440,
                )
                st.download_button(
                    f"⬇ CSV for {sel_fig_pulled}",
                    data=sub_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"wpda_{_fig_slug}.csv",
                    mime="text/csv",
                    key=f"paper_wpda_pulled_dl_{_fig_slug}",
                    use_container_width=True,
                )

                # ── SD2 貼り付け用: 系列ごとの raw x,y CSV ──
                # SD2 の data 登録画面は 2 列 (x,y カンマ区切り) のテキストを
                # 受け付ける。論文グラフ上の単位をそのまま SD2 側で入力する
                # 運用なので、ここでは単位変換せず wpd-auto から取れた生値を
                # そのまま出す。
                st.markdown("---")
                st.caption("📋 For pasting into SD2 (raw x,y)")
                samples = sorted(sub_df["sample_name"].dropna().unique().tolist())
                if samples:
                    sel_sample = st.selectbox(
                        "Pick a series",
                        options=samples,
                        key=f"paper_wpda_pulled_sample_pick_{_fig_slug}",
                    )
                    import re as _re_dl
                    xy_df = (sub_df[sub_df["sample_name"] == sel_sample]
                             [["x", "y"]].sort_values("x"))
                    xy_csv = xy_df.to_csv(index=False, header=True,
                                           lineterminator="\n")
                    _safe = _re_dl.sub(r"[^A-Za-z0-9_.-]+", "_",
                                        str(sel_sample))
                    st.download_button(
                        f"⬇ x,y CSV for {sel_sample}",
                        data=xy_csv.encode("utf-8"),
                        file_name=f"{_fig_slug}_{_safe}.csv",
                        mime="text/csv",
                        key=(f"paper_wpda_pulled_xy_dl_"
                             f"{_fig_slug}_{_safe}"),
                        use_container_width=True,
                    )
                    st.text_area(
                        "Copy-paste",
                        value=xy_csv,
                        height=180,
                        key=(f"paper_wpda_pulled_xy_txt_"
                             f"{_fig_slug}_{_safe}"),
                        help="Paste straight into SD2's data input. "
                             "Keep units as printed in the paper figure and enter them on the SD2 side.",
                    )
                    st.download_button(
                        f"⬇ All series for {sel_fig_pulled} ZIP (x,y per sample)",
                        data=_build_xy_zip_for_fig(sub_df),
                        file_name=f"{_fig_slug}_xy_bundle.zip",
                        mime="application/zip",
                        key=f"paper_wpda_pulled_xyzip_dl_{_fig_slug}",
                        use_container_width=True,
                    )
            with chart_col:
                try:
                    import plotly.express as _px
                    figp = _px.line(sub_df, x="x", y="y",
                                    color="sample_name",
                                    markers=True)
                    figp.update_layout(
                        margin=dict(l=0, r=0, t=10, b=0),
                        legend=dict(orientation="h", y=-0.2),
                        height=460,
                    )
                    st.plotly_chart(figp, use_container_width=True)
                except Exception:
                    st.line_chart(
                        sub_df.pivot_table(index="x",
                                           columns="sample_name",
                                           values="y"),
                        use_container_width=True, height=460,
                    )

            # ── 4.1 シリーズに KMDS サンプルを割り当て ──
            # wpd-auto の label (OCR 由来) が信用できないとき、キャプション /
            # KMDS 由来の sample 情報から正しい sample_local_id を人間が選び、
            # df_all の sample_id を上書き。選択は session に保存して再 pull
            # しても覚えている。
            st.divider()
            st.subheader("4.1 Assign KMDS samples to series")
            st.caption(
                "Manually assign when wpd-auto's label (from OCR) is wrong. "
                "Use this when the legend is outside the panel and wasn't detected, "
                "or when OCR produced garbled text."
            )
            import json as _ja41
            _kmds_a = {}
            _kra = ss.get("paper_claudeproj_json_text", "") or ""
            if _kra.strip():
                try:
                    _kmds_a = _ja41.loads(_kra)
                except Exception:
                    _kmds_a = {}

            # Build helpers
            import ald_db as _ald_a
            _figs_a = _ald_a._find_figures(_kmds_a)

            # Resolve top-level sample names
            _pub_a = _kmds_a.get("metadata", {}).get("publication",
                                                      _kmds_a) if _kmds_a else {}
            _name_map_a = {}
            for sm in _pub_a.get("samples") or []:
                if isinstance(sm, dict):
                    sid = str(sm.get("sample local id")
                              or sm.get("sample_local_id")
                              or sm.get("id") or "")
                    _name_map_a[sid] = sm.get("name") or sid

            def _collect_markers_41(graphs):
                acc = {}
                for g in graphs or []:
                    if not isinstance(g, dict):
                        continue
                    for m in g.get("sample_markers") or []:
                        if not isinstance(m, dict):
                            continue
                        sid = str(m.get("sample local id") or "")
                        if not sid:
                            continue
                        cur = acc.setdefault(sid, {})
                        for k_src, k_dst in (("color", "color"),
                                             ("shape", "shape"),
                                             ("line_style", "line_style")):
                            if not cur.get(k_dst) and m.get(k_src):
                                cur[k_dst] = m.get(k_src)
                return acc

            # Paper-wide marker pool for fallback (shared-legend composites)
            _paper_pool_41 = {}
            for _f in _figs_a or []:
                if isinstance(_f, dict):
                    for sid, meta in _collect_markers_41(
                            _f.get("graphs") or []).items():
                        cur = _paper_pool_41.setdefault(sid, {})
                        for k in ("color", "shape", "line_style"):
                            if not cur.get(k) and meta.get(k):
                                cur[k] = meta.get(k)

            def _samples_for_fig(fig_1based):
                """Return list of {"sid":..., "name":..., "color":..., ...}
                Fig-specific samples+markers first; falls back to paper-wide
                marker pool (sid set from the fig's graph.samples[]).

                Accepts int (1-based positional), or string label like
                "Fig. 4a" / "S2" — any digits in the string are parsed as
                the figure number; the panel letter is ignored here
                because KMDS figures are keyed per-figure, not per-panel.
                """
                import re as _re_sf
                if isinstance(fig_1based, str):
                    _m = _re_sf.search(r"(\d+)", fig_1based)
                    if not _m:
                        return []
                    idx = int(_m.group(1)) - 1
                else:
                    try:
                        idx = int(fig_1based) - 1
                    except (TypeError, ValueError):
                        return []
                if 0 <= idx < len(_figs_a) and isinstance(_figs_a[idx], dict):
                    fig = _figs_a[idx]
                    sids = set()
                    for g in fig.get("graphs") or []:
                        if not isinstance(g, dict):
                            continue
                        for s in g.get("samples") or []:
                            if isinstance(s, dict):
                                sids.add(str(s.get("sample local id")
                                             or s.get("sample_local_id") or s))
                            else:
                                sids.add(str(s))
                    markers = _collect_markers_41(fig.get("graphs") or [])
                    if not markers:
                        markers = _paper_pool_41
                    # If sids empty too (incomplete KMDS), use marker pool sids
                    if not sids:
                        sids = set(markers.keys()) or set(_name_map_a.keys())
                    out = []
                    for sid in sorted(sids):
                        mk = markers.get(sid, {})
                        out.append({
                            "sid": sid,
                            "name": _name_map_a.get(sid, sid),
                            "color": mk.get("color"),
                            "shape": mk.get("shape"),
                            "line_style": mk.get("line_style"),
                        })
                    return out
                # Fallback: all samples in KMDS, use paper-wide marker pool
                out = []
                for sid, nm in _name_map_a.items():
                    mk = _paper_pool_41.get(sid, {})
                    out.append({"sid": sid, "name": nm,
                                "color": mk.get("color"),
                                "shape": mk.get("shape"),
                                "line_style": mk.get("line_style")})
                return out

            def _norm(s: str) -> str:
                return "".join(c.lower() for c in str(s or "") if c.isalnum())

            def _hex_to_rgb(h):
                if not h:
                    return None
                s = str(h).strip().lstrip("#")
                if len(s) != 6:
                    return None
                try:
                    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
                except ValueError:
                    return None

            def _color_dist(a_hex, b_hex):
                a, b = _hex_to_rgb(a_hex), _hex_to_rgb(b_hex)
                if a is None or b is None:
                    return None
                return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5

            def _best_color_match(target_hex, samples):
                """Return (sid, dist) of the KMDS sample whose marker color
                is closest to target_hex, or (None, None) if nothing available."""
                best_sid, best_d = None, None
                for s in samples:
                    d = _color_dist(target_hex, s.get("color"))
                    if d is None:
                        continue
                    if best_d is None or d < best_d:
                        best_d, best_sid = d, s["sid"]
                return best_sid, best_d

            series_meta = ss.get("paper_wpda_series_meta", {})

            # Session store: {fig: {wpd_label: sid or ""}}
            overrides = ss.setdefault("paper_wpda_series_overrides", {})

            # UI: one expander per fig
            for fno in fig_ids:
                fig_slice = df_all[df_all["fig"] == fno]
                labels = sorted(fig_slice["sample_name"].unique().tolist())
                samples = _samples_for_fig(fno)
                opt_pairs = [("", "— Unassigned (becomes orphan) —")] \
                    + [(s["sid"], f'{s["sid"]}: {s["name"]}') for s in samples]
                opt_vals = [v for v, _ in opt_pairs]

                with st.expander(
                    f"fig #{fno} — {len(labels)} series / "
                    f"{len(samples)} KMDS samples",
                    expanded=False,
                ):
                    if not samples:
                        st.caption(
                            "No samples info for this fig in KMDS. "
                            "Extract on the Claude+KMDS tab and try again."
                        )
                        continue
                    # fno is now a label string ("Fig. 4a") not an int,
                    # so key overrides/meta dicts by fno directly — all
                    # the downstream df_all["fig"] == fno comparisons
                    # work on the same type.
                    fig_overrides = overrides.setdefault(fno, {})
                    fig_meta = series_meta.get(fno, {})
                    # Show KMDS sample marker reference first
                    kmds_markers = [s for s in samples if s.get("color")]
                    if kmds_markers:
                        sw_cols = st.columns(len(kmds_markers))
                        for col, s in zip(sw_cols, kmds_markers):
                            with col:
                                st.markdown(
                                    f"<div style='display:flex;align-items:center;gap:6px'>"
                                    f"<span style='display:inline-block;width:16px;"
                                    f"height:16px;border:1px solid #888;"
                                    f"border-radius:2px;background:{s['color']}'></span>"
                                    f"<code>{s['sid']}</code> {s['name']}"
                                    f" <small>{s.get('shape') or ''}</small>"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                    else:
                        st.caption(
                            "⚠ No `sample_markers` in KMDS → automatic color matching unavailable. "
                            "Best guess from name matching; pick the rest manually."
                        )
                    for lbl in labels:
                        current_sid = fig_slice[
                            fig_slice["sample_name"] == lbl]["sample_id"].iloc[0]
                        wpd_color = (fig_meta.get(lbl) or {}).get("color_hex")
                        default = fig_overrides.get(lbl, current_sid or "")
                        auto_reason = None
                        if default not in opt_vals:
                            # Priority 1: color match (wpd-auto color vs KMDS marker color)
                            if wpd_color:
                                best_sid, best_d = _best_color_match(
                                    wpd_color, samples)
                                if best_sid and best_d is not None and best_d < 80:
                                    default = best_sid
                                    auto_reason = f"color match (RGB distance {best_d:.1f})"
                            # Priority 2: name substring match
                            if default not in opt_vals or not default:
                                norm_lbl = _norm(lbl)
                                for s in samples:
                                    nm = _norm(s["name"])
                                    if nm and (nm in norm_lbl or norm_lbl in nm):
                                        default = s["sid"]
                                        auto_reason = "name match"
                                        break
                            if default not in opt_vals:
                                default = ""
                        try:
                            idx = opt_vals.index(default)
                        except ValueError:
                            idx = 0
                        n_pts = int((fig_slice["sample_name"] == lbl).sum())

                        swatch = (
                            f"<span style='display:inline-block;width:14px;"
                            f"height:14px;border:1px solid #888;border-radius:2px;"
                            f"background:{wpd_color};vertical-align:middle;'></span>"
                        ) if wpd_color else ""
                        hint = f" — {auto_reason}" if auto_reason else ""
                        st.markdown(
                            f"🏷 {swatch} `{lbl}` ({n_pts} points, wpd color: "
                            f"<code>{wpd_color or '?'}</code>){hint}",
                            unsafe_allow_html=True,
                        )
                        picked = st.selectbox(
                            "→ KMDS sample",
                            options=opt_vals,
                            index=idx,
                            format_func=lambda v, pairs=dict(opt_pairs): pairs[v],
                            key=f"paper_wpda_assign_{fno}_{lbl}",
                            label_visibility="collapsed",
                        )
                        fig_overrides[lbl] = picked

            # Apply button
            if st.button(
                "🔄 Apply assignments to df_all",
                key="paper_wpda_apply_overrides",
                use_container_width=True,
                type="primary",
            ):
                df_updated = df_all.copy()
                touched = 0
                for fno, mp in overrides.items():
                    for lbl, sid in mp.items():
                        mask = ((df_updated["fig"] == fno)
                                & (df_updated["sample_name"] == lbl))
                        if mask.any():
                            df_updated.loc[mask, "sample_id"] = sid
                            touched += int(mask.sum())
                ss["paper_wpda_pulled_df"] = df_updated
                st.success(
                    f"✅ Overrode sample_id on {touched} points. "
                    "The display above will refresh too."
                )
                st.rerun()

            # ── DB ingest: write paper + samples + measurements to local DB ──
            st.divider()
            st.subheader("📥 Save to local DB")
            kmds_present = bool(ss.get("paper_claudeproj_json_text", "").strip())
            if not kmds_present:
                st.caption("⚠️ Without extracted JSON from the Claude+KMDS tab, "
                           "paper/samples info won't be written (curves alone go in "
                           "as orphan samples).")
            replace_ex = st.checkbox(
                "🧹 Delete this paper's existing measurements before ingest (recommended)",
                key="paper_wpda_ingest_replace_ex", value=True,
                help="Removes old measurements / curve_points for the same paper "
                     "before ingest, so orphans don't remain even if KMDS or "
                     "series_label changes shift sample_local_id. "
                     "Rows already hand-edited (edited_by_user=TRUE) are protected.",
            )
            mark_fixed = st.checkbox(
                "✅ Hand-fixed in wpd-auto → mark as fix-complete (protect from re-extract)",
                key="paper_wpda_ingest_mark_fixed", value=True,
                help="Turn this on when ingesting after you've adjusted axes, "
                     "added/removed points, or fixed positions in wpd-auto. "
                     "All ingested measurements get edited_by_user=TRUE, so "
                     "later re-runs for this paper won't overwrite them. "
                     "(Only turn OFF for a fresh, unedited ingest.)",
            )
            force_ow = st.checkbox(
                "🔓 Overwrite even hand-fixed measurements",
                key="paper_wpda_ingest_force_ow", value=False,
                help="Measurements edited in the data browser are protected on "
                     "re-ingest by default. Turn this on to ignore the protection "
                     "and overwrite with the new ingest result. In delete-all mode, "
                     "hand-fixed rows also become deletion targets.",
            )
            if st.button(
                "📥 Ingest this paper's data into the DB",
                key="paper_wpda_ingest_db", type="primary",
                use_container_width=True,
            ):
                try:
                    import ald_db
                    import json as _jdb
                    conn = ald_db.connect(_user_db_path())
                    kmds = {}
                    kr = ss.get("paper_claudeproj_json_text", "") or ""
                    if kr.strip():
                        try:
                            kmds = _jdb.loads(kr)
                        except Exception:
                            pass

                    # Encode each detected figure as PNG and key by 1-based
                    # fig number so df_all["fig"] (1-based) matches.
                    fig_images = {}
                    for i, (fig_bgr, _meta) in enumerate(
                            ss.get("paper_wpda_figs", []) or []):
                        try:
                            ok, buf = cv2.imencode(".png", fig_bgr)
                            if ok:
                                fig_images[i + 1] = buf.tobytes()
                        except Exception:
                            pass

                    result = ald_db.ingest(
                        conn, kmds, df_all,
                        fig_images=fig_images,
                        force_overwrite=force_ow,
                        replace_existing=replace_ex,
                        mark_edited=mark_fixed,
                    )
                    conn.close()
                    try:
                        ald_db.log_action(
                            _user_db_path(), user=_current_user(),
                            action="db_ingest",
                            doi=result.get("doi"),
                            pdf_name=ss.get("paper_wpda_pdf_name"),
                            pdf_hash=_pdf_hash(
                                ss.get("paper_wpda_pdf_bytes", b"")),
                            details={
                                "samples": result.get("this_samples"),
                                "measurements": result.get("this_measurements"),
                                "points": result.get("this_points"),
                                "wiped_measurements": result.get(
                                    "wiped_measurements"),
                                "replace_existing": bool(replace_ex),
                                "force_overwrite": bool(force_ow),
                                "mark_edited": bool(mark_fixed),
                            },
                        )
                    except Exception:
                        pass
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        if result.get("wiped_measurements"):
                            st.info(
                                f"🧹 Deleted existing {result['wiped_measurements']} "
                                f"measurements / {result['wiped_points']} "
                                "points before ingest"
                                + (f" (🔒 Protected {result['wipe_preserved_locked']} "
                                   "hand-fixed rows)"
                                   if result['wipe_preserved_locked'] else "")
                            )
                        st.success(
                            f"✅ DOI: {result['doi']} / "
                            f"samples: +{result['this_samples']} / "
                            f"measurements: +{result['this_measurements']} / "
                            f"points: +{result['this_points']}"
                        )
                        if result.get("skipped_locked"):
                            st.warning(
                                f"🔒 Protected {result['skipped_locked']} "
                                f"hand-fixed measurements "
                                "(check the box above to force overwrite)"
                            )
                        st.caption(
                            f"Totals: papers {result['total_papers']:,} / "
                            f"samples {result['total_samples']:,} / "
                            f"points {result['total_points']:,}"
                        )
                except Exception as e:
                    st.error(f"DB ingest failed: {type(e).__name__}: {e}")

            # ── Step 4.5: canonical unit conversion (SD2-compatible) ──
            # Starrydata2 は性質ごとに固定の canonical 単位で保存している
            # (Seebeck=µV/K, 比容量=mAh/g, 電流密度=mA/cm², …)。SI 基本単位
            # (V/K, C/kg, A/m²) で統一するとズレるので、KMDS の axis.quantity
            # から canonical 単位を引いて Pint で計算変換する。canonical が
            # 見つからない / Pint がパースできない / `arb. u.` 等は fallback
            # として SI 基本単位 (_to_si) に落とし、最終的には生値維持。
            st.divider()
            st.subheader("4.5 Convert to Starrydata canonical units")
            import json as _jsi
            _kmds_si = {}
            _krsi = ss.get("paper_claudeproj_json_text", "") or ""
            if _krsi.strip():
                try:
                    _kmds_si = _jsi.loads(_krsi)
                except Exception:
                    _kmds_si = {}
            axis_props = _axis_props_from_kmds(_kmds_si) if _kmds_si else {}

            import pandas as _pdsi
            df_si = df_all.copy()
            df_si["x"] = _pdsi.to_numeric(df_si["x"], errors="coerce")
            df_si["y"] = _pdsi.to_numeric(df_si["y"], errors="coerce")
            df_si["x_si"] = df_si["x"]
            df_si["y_si"] = df_si["y"]
            df_si["unit_x_raw"] = None
            df_si["unit_y_raw"] = None
            df_si["unit_x_si"] = None
            df_si["unit_y_si"] = None

            conv_rows = []
            conv_errors = []
            missing_fig_keys = []
            # Prefer fig_num (int 4 / str "S2") for axis_props lookup when
            # the pulled frame carries it — fig itself is now the panel
            # label ("Fig. 4a") which doesn't match the KMDS positional
            # keys. Fall back to parsing fig when fig_num is missing.
            _group_col = "fig_num" if "fig_num" in df_si.columns else "fig"
            for fno in sorted(
                    (v for v in df_si[_group_col].unique() if v is not None),
                    key=lambda v: (0 if isinstance(v, int) else 1, str(v)),
            ):
                try:
                    _fno_i = int(fno)
                except (TypeError, ValueError):
                    import re as _re_f45
                    _m = _re_f45.search(r"(\d+)", str(fno))
                    _fno_i = int(_m.group(1)) if _m else None
                rec = (axis_props.get(_fno_i)
                       or axis_props.get(str(_fno_i))
                       or axis_props.get(str(fno))
                       or axis_props.get(f"Fig. {_fno_i}")
                       or axis_props.get(f"Fig {_fno_i}")
                       or axis_props.get(f"fig{_fno_i}")
                       or {})
                if not rec:
                    missing_fig_keys.append(_fno_i)
                x_rec = rec.get("x") or {"unit": None, "quantity": None}
                y_rec = rec.get("y") or {"unit": None, "quantity": None}
                ux_raw = x_rec.get("unit")
                uy_raw = y_rec.get("unit")
                qx = x_rec.get("quantity")
                qy = y_rec.get("quantity")
                # KMDS canonical target (empty → fallback to SI base)
                ux_target = _kmds_canonical_unit(qx)
                uy_target = _kmds_canonical_unit(qy)
                mask = df_si[_group_col] == fno

                # X axis
                if ux_raw is not None:
                    _vals_x = df_si.loc[mask, "x"].tolist()
                    _out_x, _si_x, _err_x = [], None, None
                    for v in _vals_x:
                        vs, us, err = _to_canonical(v, ux_raw, ux_target)
                        _out_x.append(vs)
                        if _si_x is None and us is not None:
                            _si_x = us
                        if _err_x is None and err is not None:
                            _err_x = err
                    df_si.loc[mask, "x_si"] = _out_x
                    df_si.loc[mask, "unit_x_raw"] = ux_raw
                    df_si.loc[mask, "unit_x_si"] = _si_x
                    if _err_x:
                        conv_errors.append(
                            f"fig #{fno} x ({ux_raw!r} → "
                            f"{ux_target or 'SI base'!r}): {_err_x}"
                        )
                # Y axis
                if uy_raw is not None:
                    _vals_y = df_si.loc[mask, "y"].tolist()
                    _out_y, _si_y, _err_y = [], None, None
                    for v in _vals_y:
                        vs, us, err = _to_canonical(v, uy_raw, uy_target)
                        _out_y.append(vs)
                        if _si_y is None and us is not None:
                            _si_y = us
                        if _err_y is None and err is not None:
                            _err_y = err
                    df_si.loc[mask, "y_si"] = _out_y
                    df_si.loc[mask, "unit_y_raw"] = uy_raw
                    df_si.loc[mask, "unit_y_si"] = _si_y
                    if _err_y:
                        conv_errors.append(
                            f"fig #{fno} y ({uy_raw!r} → "
                            f"{uy_target or 'SI base'!r}): {_err_y}"
                        )

                conv_rows.append({
                    "fig": fno,
                    "quantity x": qx or "",
                    "unit x (raw)": ux_raw or "",
                    "unit x (canonical)": ux_target or "(SI base)",
                    "unit x (converted)":
                        df_si.loc[mask, "unit_x_si"].dropna().iloc[0]
                        if mask.any() and df_si.loc[mask, "unit_x_si"]
                        .notna().any() else "",
                    "quantity y": qy or "",
                    "unit y (raw)": uy_raw or "",
                    "unit y (canonical)": uy_target or "(SI base)",
                    "unit y (converted)":
                        df_si.loc[mask, "unit_y_si"].dropna().iloc[0]
                        if mask.any() and df_si.loc[mask, "unit_y_si"]
                        .notna().any() else "",
                })

            if conv_rows:
                st.caption(
                    "Looks up the Starrydata canonical unit from KMDS `axis.quantity` "
                    "and converts via Pint `.to(target)` "
                    "(e.g. V/K → µV/K multiplies by 1e6). "
                    "Properties without a canonical fall back to SI base units "
                    "(`to_base_units()`)."
                )
                if missing_fig_keys:
                    _kmds_fig_ids = []
                    try:
                        import ald_db as _ald_m
                        for _f in _ald_m._find_figures(_kmds_si or {}):
                            if isinstance(_f, dict):
                                _fid = (_f.get("figure local id")
                                        or _f.get("figure_local_id"))
                                if _fid:
                                    _kmds_fig_ids.append(str(_fid))
                    except Exception:
                        pass
                    st.warning(
                        f"⚠️ Fig numbers {missing_fig_keys} pulled from "
                        f"wpd-auto couldn't be linked to KMDS axes[], so "
                        f"canonical conversion was skipped "
                        f"(this is what causes rows with unit/quantity = None). "
                        f"Figure local ids found in KMDS: {_kmds_fig_ids or '(none)'}. "
                        f"Check that KMDS `publication.figures[].graphs[].axes[]` "
                        f"has axis / quantity / unit filled in, and that the "
                        f"figure local id matches the wpd-auto tab name."
                    )
                st.dataframe(_pdsi.DataFrame(conv_rows),
                             use_container_width=True, hide_index=True,
                             height=min(260, 40 + 35 * len(conv_rows)))
            else:
                st.info(
                    "No unit info in KMDS axes[], so conversion was skipped. "
                    "df_si is left identical to df_all "
                    "(Section 5's overlay has a unit-mismatch risk)."
                )

            if conv_errors:
                with st.expander(f"⚠️ {len(conv_errors)} conversion errors"):
                    for msg in conv_errors:
                        st.caption(msg)

            ss["paper_wpda_pulled_df_si"] = df_si

            # Preview (first 15 rows)
            st.caption("df_si after SI conversion (first 15 rows)")
            st.dataframe(
                df_si[["fig", "sample_name",
                       "x", "unit_x_raw", "x_si", "unit_x_si",
                       "y", "unit_y_raw", "y_si", "unit_y_si"]].head(15),
                use_container_width=True, hide_index=True, height=260,
            )
            st.download_button(
                "⬇ SI-converted CSV",
                data=df_si.to_csv(index=False).encode("utf-8"),
                file_name="wpda_all_si.csv",
                mime="text/csv",
                key="paper_wpda_dl_si_csv",
                use_container_width=True,
            )

            # ── Step 5: Overlay on Starrydata corpus ──
            st.divider()
            st.subheader("5. Starrydata overlay (literature comparison)")
            st.caption(
                "Plot the Starrydata public datasets (GitHub release) behind "
                "your extracted data to see where you sit relative to the "
                "whole corpus. Pick multiple projects to overlay them together."
            )
            ALL_PROJECTS = [
                "ThermoelectricMaterials",
                "OrganicThermoelectricMaterials",
                "BatteryMaterials",
                "HighThermalConductivityMaterials",
                "DielectricMaterials",
                "CondensedMatter",
                "GeneralDB",
            ]
            sd_projs = st.multiselect(
                "Starrydata projects (multi-select)",
                options=ALL_PROJECTS,
                default=ss.get("paper_wpda_sd_projs",
                               ["ThermoelectricMaterials",
                                "HighThermalConductivityMaterials"]),
                key="paper_wpda_sd_projs",
            )
            missing = [p for p in sd_projs if f"_sd_curves_{p}" not in ss]
            cached = [p for p in sd_projs if f"_sd_curves_{p}" in ss]
            if cached:
                st.caption("✅ Cached: " + ", ".join(cached))
            sd_fetch = st.button(
                (f"📥 Download {len(missing)} missing"
                 if missing else "✓ All downloaded"),
                key="paper_wpda_sd_fetch",
                use_container_width=True,
                disabled=not missing,
            )
            if sd_fetch and missing:
                import requests as _rqs, gzip as _gz, io as _io
                import pandas as _pds
                for proj in missing:
                    url = (f"https://github.com/starrydata/starrydata_datasets/"
                           f"releases/latest/download/{proj}_curves.csv.gz")
                    with st.spinner(f"Fetching {proj}_curves.csv.gz…"):
                        try:
                            r = _rqs.get(url, timeout=180)
                            r.raise_for_status()
                            df_tmp = _pds.read_csv(_io.BytesIO(
                                _gz.decompress(r.content)))
                            ss[f"_sd_curves_{proj}"] = df_tmp
                            st.success(f"✅ {proj}: {len(df_tmp):,} curves")
                        except Exception as e:
                            st.error(f"{proj} fetch failed: {e}")

            loaded = [p for p in sd_projs if f"_sd_curves_{p}" in ss]
            if loaded:
                import pandas as _pds
                import numpy as _npx
                import ast as _ast
                df_parts = []
                for proj in loaded:
                    dfp = ss[f"_sd_curves_{proj}"].copy()
                    dfp["_project"] = proj
                    df_parts.append(dfp)
                df_sd = _pds.concat(df_parts, ignore_index=True)
                st.caption(
                    f"Combined: {len(loaded)} projects / "
                    f"{len(df_sd):,} curves"
                )
                # Property-pair selector: driven by the USER'S own data
                # (resolved from KMDS per fig) so that the overlay axes
                # always match the background axes. Falls back to the
                # Starrydata corpus pairs if KMDS resolution yields none.
                import ald_db as _ald
                import json as _jsd
                _kmds_section5 = {}
                _kr_s5 = ss.get("paper_claudeproj_json_text", "") or ""
                if _kr_s5.strip():
                    try:
                        _kmds_section5 = _jsd.loads(_kr_s5)
                    except Exception:
                        _kmds_section5 = {}
                _kmds_figures = _ald._find_figures(_kmds_section5)

                def _pair_for_fig(fig_1based: int):
                    px, ux, py, uy, _, _ = _ald._resolve_axes(
                        _kmds_figures, int(fig_1based), "", "")
                    return (px, ux, py, uy)

                fig_pairs = {}  # fig_num -> (prop_x, unit_x, prop_y, unit_y)
                for f in sorted(df_all["fig"].unique()):
                    pr = _pair_for_fig(int(f))
                    if pr[0] and pr[2]:
                        fig_pairs[int(f)] = pr

                my_pairs = sorted(set(fig_pairs.values()))
                if my_pairs:
                    pair_opts = [
                        f"{px} ({ux or '—'}) vs {py} ({uy or '—'})  "
                        f"— your fig: "
                        + ", ".join(f"#{k}" for k, v in fig_pairs.items()
                                    if v == (px, ux, py, uy))
                        for (px, ux, py, uy) in my_pairs
                    ]
                    pick_my = st.selectbox(
                        "Property pair to compare (from your KMDS)",
                        options=list(range(len(pair_opts))),
                        format_func=lambda i: pair_opts[i],
                        key="paper_wpda_sd_pair_mine",
                    )
                    sel_px, sel_ux, sel_py, sel_uy = my_pairs[pick_my]
                    # Pseudo-row so the rest of the section can keep using
                    # sel.prop_x / sel.unit_x / etc.
                    import types
                    sel = types.SimpleNamespace(
                        prop_x=sel_px, unit_x=sel_ux,
                        prop_y=sel_py, unit_y=sel_uy,
                    )
                else:
                    st.warning(
                        "Couldn't resolve prop_x / prop_y from KMDS "
                        "(no KMDS or missing axes info). Falling back to "
                        "manual selection from all Starrydata pairs — "
                        "the axes and overlay quantities may not match."
                    )
                    prop_pairs = (df_sd[["prop_x", "prop_y", "unit_x", "unit_y"]]
                                  .drop_duplicates()
                                  .sort_values(["prop_x", "prop_y"])
                                  .reset_index(drop=True))
                    pair_opts = [
                        f"{r.prop_x} ({r.unit_x}) vs {r.prop_y} ({r.unit_y})"
                        for r in prop_pairs.itertuples()
                    ]
                    pick = st.selectbox(
                        "Property pair to compare (Starrydata side)",
                        options=list(range(len(pair_opts))),
                        format_func=lambda i: pair_opts[i],
                        key="paper_wpda_sd_pair",
                    )
                    sel = prop_pairs.iloc[pick]

                sub = df_sd[
                    (df_sd["prop_x"] == sel.prop_x)
                    & (df_sd["prop_y"] == sel.prop_y)
                ]
                proj_breakdown = (sub.groupby("_project").size()
                                    .sort_values(ascending=False))
                st.caption(
                    f"Existing curves: {len(sub):,} "
                    f"({sub['DOI'].nunique():,} papers) / breakdown: "
                    + ", ".join(f"{p}:{n}" for p, n in proj_breakdown.items())
                )
                # Parse all existing curves into long-format (sampled)
                max_curves = st.slider(
                    "Max curves to plot (higher = slower)",
                    min_value=500, max_value=20000, value=5000, step=500,
                    key="paper_wpda_sd_max_curves",
                )
                if len(sub) > max_curves:
                    sub = sub.sample(max_curves, random_state=0)
                    st.caption(f"⚠️ Too many; randomly downsampled to {max_curves:,}")
                def _parse_arr(v):
                    try:
                        return _npx.array(_ast.literal_eval(v), dtype=float)
                    except (ValueError, SyntaxError, TypeError):
                        return None
                bg_rows = []
                for _, row in sub.iterrows():
                    xs = _parse_arr(row["x"])
                    ys = _parse_arr(row["y"])
                    if xs is None or ys is None:
                        continue
                    if len(xs) != len(ys) or len(xs) == 0:
                        continue
                    for xv, yv in zip(xs, ys):
                        bg_rows.append((row.get("composition", ""),
                                        float(xv), float(yv),
                                        str(row.get("DOI", ""))[:20]))
                bg_df = _pds.DataFrame(bg_rows,
                                       columns=["composition", "x", "y", "doi"])

                # Current session overlay: keep only the figs whose KMDS-
                # resolved pair matches the selected one (so we never plot
                # XRD on a thermoelectric axis). Group by (fig, sample_name)
                # so same-labeled series in different figs don't connect
                # into one zigzag line.
                # Use the SI-converted dataframe built in Step 4.5 so the
                # overlay matches Starrydata's SI axes.
                df_for_overlay = ss.get("paper_wpda_pulled_df_si", df_all)
                matching_figs = [f for f, pr in fig_pairs.items()
                                 if pr == (sel.prop_x, sel.unit_x,
                                           sel.prop_y, sel.unit_y)] \
                                 if fig_pairs else list(
                                     df_for_overlay["fig"].unique())
                overlay = df_for_overlay[
                    df_for_overlay["fig"].isin(matching_figs)
                ].copy()
                # Prefer SI columns when present, fall back to raw values.
                if "x_si" in overlay.columns:
                    overlay["x"] = overlay["x_si"].where(
                        overlay["x_si"].notna(), overlay["x"])
                if "y_si" in overlay.columns:
                    overlay["y"] = overlay["y_si"].where(
                        overlay["y_si"].notna(), overlay["y"])

                try:
                    import plotly.graph_objects as _go
                    fig_cmp = _go.Figure()
                    # Thin grey trace of background (all points, single trace)
                    fig_cmp.add_trace(_go.Scattergl(
                        x=bg_df["x"], y=bg_df["y"],
                        mode="markers",
                        marker=dict(size=3, color="rgba(100,100,100,0.25)"),
                        name=f"Starrydata ({len(bg_df):,} points)",
                        hovertext=bg_df["composition"]
                                    + "<br>" + bg_df["doi"],
                        hoverinfo="x+y+text",
                    ))
                    if overlay.empty:
                        st.info(
                            "No fig in this session matches that property pair. "
                            "Pick a different one."
                        )
                    # Overlay: one trace per (fig, sample_name)
                    for (fno, sn), sub2 in overlay.groupby(
                            ["fig", "sample_name"]):
                        fig_cmp.add_trace(_go.Scatter(
                            x=sub2["x"], y=sub2["y"],
                            mode="markers+lines",
                            marker=dict(size=8, line=dict(width=1, color="#000")),
                            name=f"This session fig#{fno}: {sn}",
                        ))
                    fig_cmp.update_layout(
                        xaxis_title=f"{sel.prop_x} ({sel.unit_x})",
                        yaxis_title=f"{sel.prop_y} ({sel.unit_y})",
                        legend=dict(orientation="h", y=-0.2),
                        margin=dict(l=0, r=0, t=10, b=0),
                        height=550,
                    )
                    st.plotly_chart(fig_cmp, use_container_width=True)
                except Exception as e:
                    st.error(f"Plot failed: {e}")

                # Log-axis options
                log_col1, log_col2 = st.columns(2)
                with log_col1:
                    st.caption("For log axes, use plotly's top-right zoom options")
                with log_col2:
                    # Nearest-neighbor stats in current data region
                    if not overlay.empty and not bg_df.empty:
                        xr = (overlay["x"].min(), overlay["x"].max())
                        yr = (overlay["y"].min(), overlay["y"].max())
                        nearby = bg_df[
                            (bg_df["x"] >= xr[0]) & (bg_df["x"] <= xr[1])
                            & (bg_df["y"] >= yr[0]) & (bg_df["y"] <= yr[1])
                        ]
                        n_papers = nearby["doi"].nunique()
                        st.caption(
                            f"Existing points within your data range: {len(nearby):,} "
                            f"(from {n_papers} papers)"
                        )


_PINT_REGISTRY = None

# SD2 (physics_pint.py) treats CGS electromagnetic units via fixed
# factors to SI (A/m and T), whereas Pint's built-ins reduce them to
# CGS-Gaussian base units (kg^0.5 / m^0.5 / s) via to_base_units().
# Intercept these units BEFORE Pint sees them.
_MANUAL_CGS_EM = {
    "Oe":      (79.5774715, "ampere / meter"),
    "oersted": (79.5774715, "ampere / meter"),
    "kOe":     (79577.4715, "ampere / meter"),
    "G":       (1e-4,       "tesla"),
    "gauss":   (1e-4,       "tesla"),
    "kG":      (0.1,        "tesla"),
}

# Non-physical "units" that we treat as dimensionless (passthrough).
_DIMLESS_LITERALS = {
    "", "-", "—", "–", "a.u.", "a. u.", "arb. u.", "arb.u.", "arb u",
    "arb.", "arb", "arbitrary units", "arbitrary unit", "au",
}


def _get_pint_registry():
    """Lazily build a UnitRegistry with custom `emu`. Oe/G overrides are
    handled by _MANUAL_CGS_EM pre-check since Pint's registry doesn't
    accept in-place unit redefinition."""
    global _PINT_REGISTRY
    if _PINT_REGISTRY is not None:
        return _PINT_REGISTRY
    import pint as _pint
    reg = _pint.UnitRegistry()
    try:
        reg.define("emu = 1e-3 * ampere * meter**2 = _emu")
    except Exception:
        pass
    _PINT_REGISTRY = reg
    return reg


def _normalize_kmds_unit(unit: str | None) -> str | None:
    """Translate KMDS TeX notation ('mu V K^{-1}') into Pint-parseable
    form ('uV * K**-1'). Returns None if input is None, 'dimensionless'
    for blank / `-` / arb. u., 'percent' for `%`."""
    if unit is None:
        return None
    import re as _re_u
    s = str(unit).strip()
    if s.lower() in _DIMLESS_LITERALS:
        return "dimensionless"
    if s == "%":
        return "percent"
    # TeX whitespace macros
    s = s.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ")
    # TeX exponents: K^{-1} → K**-1 ; K^2 → K**2
    s = _re_u.sub(r"\^\{\s*([-+]?\d+)\s*\}", r"**\1", s)
    s = _re_u.sub(r"\^\s*([-+]?\d+)", r"**\1", s)
    # LaTeX macros
    s = _re_u.sub(r"\\mu\b", "u", s)
    s = _re_u.sub(r"\\Omega\b", "ohm", s)
    s = _re_u.sub(r"\\degree\s*C?\b", "degC", s)
    # Order matters: Omega → ohm BEFORE mu-prefix collapse so
    # "mu Omega cm" → "mu ohm cm" → "uohm * cm".
    s = _re_u.sub(r"\bOmega\b", "ohm", s)
    # Prefix attachment: `mu <Letter>` → `u<Letter>` (micro-prefix).
    # Pint treats bare `µ` (U+00B5) as the SI length unit `micron`, so
    # KMDS canonical strings like "µ V K^-1" blow up with a
    # DimensionalityError unless we collapse the µ into the next token.
    s = _re_u.sub(r"\bmu\s+(?=[A-Za-z])", "u", s)
    s = _re_u.sub(r"µ\s*(?=[A-Za-z])", "u", s)
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = _re_u.sub(r"\s+", " ", s).strip()
    # Space between unit tokens → multiplication, respecting '/' separators
    parts = [p.strip() for p in s.split("/")]
    for i, p in enumerate(parts):
        tokens = [t for t in p.split(" ") if t]
        parts[i] = " * ".join(tokens)
    return " / ".join(parts)


def _to_si(value: float, unit: str | None) -> tuple:
    """Convert a scalar `value` in the given KMDS-style `unit` into SI base
    units via Pint's `to_base_units()`. Returns (value_si, unit_si_str,
    error_or_None)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return value, None, "non-numeric value"
    if unit is None:
        return v, None, None
    raw = str(unit).strip()
    if raw.lower() in _DIMLESS_LITERALS:
        return v, "dimensionless", None
    if raw in _MANUAL_CGS_EM:
        factor, si_u = _MANUAL_CGS_EM[raw]
        reg = _get_pint_registry()
        q = reg.Quantity(v * factor, si_u).to_base_units()
        return float(q.magnitude), str(q.units), None
    norm = _normalize_kmds_unit(unit)
    if norm is None:
        return v, None, None
    reg = _get_pint_registry()
    try:
        q = reg.Quantity(v, norm).to_base_units()
    except Exception as e:
        return v, None, f"{type(e).__name__}: {e}"
    return float(q.magnitude), str(q.units), None


def _kmds_canonical_unit(quantity) -> str:
    """Return the KMDS/SD2 canonical unit for a property name.

    Starrydata2 does NOT store all values in SI base units — it keeps
    customary units per property (µV/K for Seebeck, mAh/g for specific
    capacity, mA/cm² for current density, …). The KMDS schema's
    `unit_of(term)` encodes the same convention, so looking it up here
    gives us the real conversion target. Returns '' when the property
    can't be matched to a KMDS term, in which case the caller falls
    back to SI base units.
    """
    if quantity is None:
        return ""
    if isinstance(quantity, dict):
        quantity = quantity.get("term") or quantity.get("name") or ""
    name = str(quantity).strip()
    if not name:
        return ""
    try:
        import kmds_vocab as _kv
        if not _kv.available():
            return ""
        term = _kv.match(name)
        if not term:
            return ""
        return _kv.unit_of(term) or ""
    except Exception:
        return ""


def _to_canonical(value, raw_unit, target_unit) -> tuple:
    """Convert a scalar from `raw_unit` → `target_unit` via Pint.

    Returns (value_converted, unit_used_str, error_or_None). Falls back
    to SI base units (`_to_si`) when `target_unit` is blank, so callers
    can pass "" to opt out per-axis without special-casing.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return value, None, "non-numeric value"
    raw_s = "" if raw_unit is None else str(raw_unit).strip()
    tgt_s = "" if target_unit is None else str(target_unit).strip()
    if not raw_s:
        return v, None, "raw unit missing"
    if not tgt_s:
        return _to_si(v, raw_s)
    if raw_s.lower() in _DIMLESS_LITERALS and tgt_s.lower() in _DIMLESS_LITERALS:
        return v, "dimensionless", None

    # CGS-EM pre-step (Oe/G/emu/kOe/kG → SI equivalent) so the target
    # conversion below can see a unit Pint understands natively.
    if raw_s in _MANUAL_CGS_EM:
        factor, si_u = _MANUAL_CGS_EM[raw_s]
        reg = _get_pint_registry()
        tgt_norm = _normalize_kmds_unit(tgt_s) or tgt_s
        try:
            q = reg.Quantity(v * factor, si_u).to(tgt_norm)
        except Exception as e:
            return v, None, f"{type(e).__name__}: {e}"
        return float(q.magnitude), str(q.units), None

    raw_norm = _normalize_kmds_unit(raw_s) or raw_s
    tgt_norm = _normalize_kmds_unit(tgt_s) or tgt_s
    reg = _get_pint_registry()
    try:
        q = reg.Quantity(v, raw_norm).to(tgt_norm)
    except Exception as e:
        return v, None, f"{type(e).__name__}: {e}"
    return float(q.magnitude), str(q.units), None


def _build_xy_zip_for_fig(sub_df) -> bytes:
    """Bundle per-sample x,y CSVs for one figure into a single ZIP.

    Columns kept intentionally minimal (`x,y` with header) because the SD2
    paste target just parses two comma-separated columns and the curator
    enters the units manually from the paper graph.
    """
    import io as _io_z
    import re as _re_z
    import zipfile as _zip_z
    buf = _io_z.BytesIO()
    with _zip_z.ZipFile(buf, "w", _zip_z.ZIP_DEFLATED) as zf:
        for name in sorted(sub_df["sample_name"].dropna().unique().tolist()):
            xy = (sub_df[sub_df["sample_name"] == name][["x", "y"]]
                  .sort_values("x"))
            safe = _re_z.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)) or "series"
            zf.writestr(
                f"{safe}.csv",
                xy.to_csv(index=False, header=True, lineterminator="\n"),
            )
    return buf.getvalue()


def _kmds_fig_labels(kmds: dict) -> list:
    """Return ordered list of (figure_local_id, numeric) for KMDS figures.

    Numeric is parsed from the local id (`"Fig. 4"` → 4). Either half may
    be None. Walker handles both `metadata.publication.figures[]` and the
    occasional top-level `figures[]` via ald_db._find_figures.
    """
    import re as _re
    import ald_db as _ald
    out = []
    for fig in _ald._find_figures(kmds or {}):
        if not isinstance(fig, dict):
            continue
        fid = (fig.get("figure local id")
               or fig.get("figure_local_id") or "")
        m = _re.search(r"(\d+)", str(fid))
        num = int(m.group(1)) if m else None
        out.append((str(fid), num))
    return out


def _fig_label_from_caption(caption: str) -> tuple:
    """Parse 'Fig. 3', 'Figure 12b', 'FIG.5' out of the caption prefix.
    Returns (label, numeric) with either side None when no match."""
    import re as _re
    if not caption:
        return (None, None)
    m = _re.match(
        r"\s*(?:FIG(?:URE)?\.?|Fig\.?|Figure)\s*[:：]?\s*(\d+)",
        str(caption), flags=_re.IGNORECASE,
    )
    if not m:
        return (None, None)
    n = int(m.group(1))
    return (f"Fig. {n}", n)


def _kmds_figures_info(kmds: dict) -> list:
    """Richer version of _kmds_fig_labels — also pulls each KMDS figure's
    graphs so we can map detected panel crops to the KMDS `graph name`
    (Fig. 4a / 4b / …) instead of stopping at the figure level.

    Returns a list of dicts:
      {"local_id", "numeric" (S?-prefixed str like "4" / "S2"),
       "graphs": [{"graph_name", "panel", "graph_id"}]}
    """
    import re as _re_fi
    import ald_db as _ald_fi
    out = []
    for fig in _ald_fi._find_figures(kmds or {}):
        if not isinstance(fig, dict):
            continue
        fid_raw = str(fig.get("figure local id") or "").strip()
        m = _re_fi.search(r"(S?)0*(\d+)", fid_raw, flags=_re_fi.IGNORECASE)
        num = (f"{m.group(1).upper()}{m.group(2)}" if m else None)
        gs = []
        for g in (fig.get("graphs") or []):
            if not isinstance(g, dict):
                continue
            gname = str(g.get("graph name") or "")
            pm = _re_fi.match(r"Fig\.?\s*S?\d+\s*([a-z])",
                              gname, flags=_re_fi.IGNORECASE)
            letter = pm.group(1).lower() if pm else None
            gs.append({"graph_name": gname,
                       "panel": letter,
                       "graph_id": g.get("graph local id")})
        out.append({"local_id": fid_raw, "numeric": num, "graphs": gs})
    return out


def _detected_to_kmds_fig_map(detected_figs, kmds: dict) -> list:
    """Map each detected figure crop to the KMDS panel label it best fits.

    Three resolution levels, in order:
      (A) caption text carries both figure number AND panel letter
          (e.g. "Fig. 4a: …"): direct match → "Fig. 4a".
      (B) **Panel-level greedy** when total KMDS panels ≈ detection count
          (±2): walk detections and KMDS figures in parallel, consuming
          N panels per N-graph figure. Catches the common case where the
          PDF detector returns one crop per panel of a multi-panel figure.
      (C) caption gives figure number only, or positional fallback:
          figure number resolved, then panel letter assigned per run
          — consecutive detections that map to the same KMDS figure get
          panels a, b, c, … in detection order, capped to the number of
          graphs the KMDS figure actually lists.
      (D) nothing resolved: label stays None and the UI falls back to
          `#N · p.P`.

    List length always equals len(detected_figs).
    """
    import re as _re_dm
    kmds_info = _kmds_figures_info(kmds)
    numeric_to_kinfo = {info["numeric"]: info
                        for info in kmds_info if info.get("numeric")}
    letters = "abcdefghijklmnopqrstuvwxyz"

    # Panel-level greedy pass: if the detector returned exactly one crop
    # per KMDS panel, align them 1:1 so a 9-panel figure's nine
    # detections become Fig. 4a/4b/…/4i. STRICT equality required —
    # anything else and we misassign (e.g. the common case where the AI
    # only extracted the data-bearing panels but the detector returned
    # every panel including schematics / band structures).
    total_panels = sum(max(1, len(k["graphs"])) for k in kmds_info)
    multi_panel_exists = any(len(k["graphs"]) > 1 for k in kmds_info)
    if (multi_panel_exists and total_panels > 0
            and total_panels == len(detected_figs)):
        greedy = [None] * len(detected_figs)
        di = 0
        for kinfo in kmds_info:
            num = kinfo["numeric"]
            n_panels = max(1, len(kinfo["graphs"]))
            for pi in range(n_panels):
                if di >= len(detected_figs):
                    break
                panel = None
                if len(kinfo["graphs"]) > 1:
                    g = (kinfo["graphs"][pi]
                         if pi < len(kinfo["graphs"]) else None)
                    panel = ((g or {}).get("panel")
                             or (letters[pi]
                                 if pi < len(letters) else None))
                label = (f"Fig. {num}{panel}" if (num and panel)
                         else (f"Fig. {num}" if num else None))
                greedy[di] = {"label": label, "numeric": num,
                              "panel": panel, "source": "panel-greedy"}
                di += 1
            if di >= len(detected_figs):
                break
        # Fill remainder (if detections > panels) with None entries.
        for i in range(len(greedy)):
            if greedy[i] is None:
                greedy[i] = {"label": None, "numeric": None,
                             "panel": None, "source": "none"}
        return greedy

    # Pass 1: resolve figure AND (when possible) caption-panel for each.
    resolved = []
    for i, (_, meta) in enumerate(detected_figs):
        cap = str((meta or {}).get("caption") or "")
        cap_label, cap_num = _fig_label_from_caption(cap)
        cap_panel = None
        pm = _re_dm.search(r"Fig\.?\s*\d+\s*\(?([a-z])\)?",
                            cap, flags=_re_dm.IGNORECASE)
        if pm:
            cap_panel = pm.group(1).lower()
        kinfo = None
        source = "none"
        if cap_num is not None and str(cap_num) in numeric_to_kinfo:
            kinfo = numeric_to_kinfo[str(cap_num)]
            source = "caption+kmds"
        elif cap_num is not None:
            # caption gave a number, but KMDS doesn't have that figure
            source = "caption-only"
        elif i < len(kmds_info):
            kinfo = kmds_info[i]
            source = "positional-kmds"
        resolved.append({
            "kinfo": kinfo,
            "cap_num": cap_num,
            "cap_panel": cap_panel,
            "source": source,
        })

    # Pass 2: assign panel letters per run of same-KMDS-figure detections.
    out = []
    run_counter: dict = {}
    for i, r in enumerate(resolved):
        kinfo = r["kinfo"]
        cap_panel = r["cap_panel"]
        if kinfo is None:
            if r["cap_num"] is not None:
                lbl = (f"Fig. {r['cap_num']}{cap_panel}"
                       if cap_panel else f"Fig. {r['cap_num']}")
                out.append({"label": lbl, "numeric": r["cap_num"],
                            "panel": cap_panel, "source": r["source"]})
            else:
                out.append({"label": None, "numeric": None,
                            "panel": None, "source": "none"})
            continue
        num = kinfo["numeric"]
        n_graphs = len(kinfo["graphs"]) or 0
        # Pick panel: caption > positional-within-run.
        panel = cap_panel
        if panel is None and n_graphs > 1:
            idx = run_counter.get(num, 0)
            if idx < n_graphs:
                # Prefer the panel letter the KMDS graph itself carries;
                # fall back to a-z if the graph name didn't resolve.
                g = kinfo["graphs"][idx]
                panel = g.get("panel") or (letters[idx]
                                           if idx < len(letters) else None)
            run_counter[num] = idx + 1
        elif panel is None and n_graphs == 1:
            # Single-panel figure: no letter.
            panel = None
        label = (f"Fig. {num}{panel}" if (num and panel)
                 else (f"Fig. {num}" if num else None))
        out.append({"label": label, "numeric": num,
                    "panel": panel, "source": r["source"]})
    return out


def _axis_props_from_kmds(kmds: dict) -> dict:
    """Return {fig_key: {"x": {"unit", "quantity"},
                          "y": {"unit", "quantity"}}}.

    `fig_key` is BOTH the 1-based positional index (int) AND the KMDS
    `figure local id` (string). The caller falls back to positional when
    the pulled dataframe's fig number doesn't line up with a local id,
    which is often the case (wpd-auto fig 4 ↔ KMDS figures[0] when the
    paper's Fig. 4 was the only one extracted).

    `axis.unit` is flattened when KMDS gives it as a dict like
    `{"term": "deg"}` (see ald_db._flatten_unit).
    """
    import ald_db as _ald_c
    out = {}
    figs = _ald_c._find_figures(kmds or {})

    def _flatten(x):
        if isinstance(x, dict):
            return (x.get("term") or x.get("symbol") or x.get("name")
                    or x.get("label") or None)
        return x

    def _as_int_key(s):
        if s is None:
            return None
        try:
            return int(str(s).strip())
        except (TypeError, ValueError):
            m = _re_axis.search(r"(\d+)", str(s))
            return int(m.group(1)) if m else None

    import re as _re_axis
    for i, fig in enumerate(figs, start=1):
        if not isinstance(fig, dict):
            continue
        graphs = fig.get("graphs") or []
        if not graphs or not isinstance(graphs[0], dict):
            continue
        g = graphs[0]
        rec = {"x": {"unit": None, "quantity": None},
               "y": {"unit": None, "quantity": None}}
        for a in g.get("axes") or []:
            if not isinstance(a, dict):
                continue
            kind = str(a.get("axis") or "").lower()
            if kind not in ("x", "y"):
                continue
            us = a.get("unit_sources") or {}
            unit = (_flatten(a.get("unit"))
                    or us.get("axis_label")
                    or us.get("caption")
                    or us.get("body"))
            q = _flatten(a.get("quantity"))
            rec[kind] = {"unit": unit, "quantity": q}
        # Key under both positional and the figure's local id, and also
        # any numeric suffix of that id ("Fig. 4" / "fig4" → 4) so a
        # pulled fig=4 matches either path.
        out[i] = rec
        fid = fig.get("figure local id") or fig.get("figure_local_id")
        if fid:
            out[str(fid)] = rec
            num = _as_int_key(fid)
            if num is not None and num not in out:
                out[num] = rec
    return out


def _axis_units_from_kmds(kmds: dict) -> dict:
    """Return {fig_number_1based: {"x": unit_str, "y": unit_str}}.
    Prefers `axis.unit` (human-decided), falls back to the three
    unit_sources entries in axis_label → caption → body order. Fig
    numbering mirrors _resolve_axes's positional fallback."""
    import ald_db as _ald_c
    out = {}
    figs = _ald_c._find_figures(kmds or {})
    for i, fig in enumerate(figs, start=1):
        if not isinstance(fig, dict):
            continue
        graphs = fig.get("graphs") or []
        if not graphs or not isinstance(graphs[0], dict):
            continue
        g = graphs[0]
        rec = {"x": None, "y": None}
        for a in g.get("axes") or []:
            if not isinstance(a, dict):
                continue
            kind = str(a.get("axis") or "").lower()
            if kind not in ("x", "y"):
                continue
            us = a.get("unit_sources") or {}
            rec[kind] = (a.get("unit")
                         or us.get("axis_label")
                         or us.get("caption")
                         or us.get("body"))
        out[i] = rec
    return out


def _render_unit_sources_table(kmds: dict, title_suffix: str = "") -> None:
    """Show a per-fig / per-axis table of the 3 unit sources
    (axis_label, caption, body) extracted from KMDS.

    Reads `metadata.publication.figures[].graphs[].axes[]` (via the generic
    walker in ald_db._find_figures) so the layout stays robust across the
    old nested and the new flat KMDS schemas.
    """
    import ald_db as _ald_u
    import pandas as _pd_u
    figures = _ald_u._find_figures(kmds or {})
    if not figures:
        st.caption("No figures[] in KMDS, so no unit info to show.")
        return

    def _q_term(q):
        if isinstance(q, dict):
            return q.get("term") or q.get("name") or str(q)
        return q or ""

    def _pick_axis(axes, prefix: str):
        """Return (property, unit_resolved, us_axis, us_caption, us_body)
        for the first axis whose kind starts with `prefix` (e.g. 'x', 'y').
        Secondary axes are ignored for the main pair display."""
        for a in axes or []:
            if not isinstance(a, dict):
                continue
            kind = str(a.get("axis") or "").lower()
            if kind == prefix:
                us = a.get("unit_sources") or {}
                return (
                    _q_term(a.get("quantity")),
                    a.get("unit") or "",
                    us.get("axis_label") or "",
                    us.get("caption") or "",
                    us.get("body") or "",
                )
        return ("", "", "", "", "")

    rows = []
    for fi, fig in enumerate(figures, start=1):
        if not isinstance(fig, dict):
            continue
        fid = fig.get("figure local id") or f"#{fi}"
        for gi, g in enumerate(fig.get("graphs") or [], start=1):
            if not isinstance(g, dict):
                continue
            gid = g.get("graph local id") or f"g{gi}"
            axes = g.get("axes") or []
            (px, ux, xla, xca, xbo) = _pick_axis(axes, "x")
            (py, uy, yla, yca, ybo) = _pick_axis(axes, "y")
            rows.append({
                "fig": fid,
                "graph": gid,
                "property x": px,
                "property y": py,
                "unit x (resolved)": ux,
                "axis_label x": xla,
                "caption x": xca,
                "body x": xbo,
                "unit y (resolved)": uy,
                "axis_label y": yla,
                "caption y": yca,
                "body y": ybo,
            })

    if not rows:
        st.caption("No axes[] found in KMDS.")
        return

    df_u = _pd_u.DataFrame(rows)

    # Flag rows where the 3 sources disagree for either axis (ignoring blanks).
    def _disagree_axis(r, pre):
        vals = [v for v in (r[f"axis_label {pre}"], r[f"caption {pre}"],
                             r[f"body {pre}"]) if v]
        return len(set(vals)) > 1
    df_u["⚠ mismatch x"] = df_u.apply(lambda r: _disagree_axis(r, "x"), axis=1)
    df_u["⚠ mismatch y"] = df_u.apply(lambda r: _disagree_axis(r, "y"), axis=1)

    st.markdown(f"#### 📏 Per-graph unit info{title_suffix}")
    st.caption(
        "Copied from KMDS `axis.unit_sources`. For rows with a mismatch (⚠), "
        "check the paper body and confirm the `unit` manually."
    )
    st.dataframe(df_u, use_container_width=True, hide_index=True, height=260)

    # ── Legend marker inspection (graph.sample_markers) ──
    # Only render rows that actually carry a marker entry; placeholder
    # "(未抽出)" rows were pure noise. If every graph is empty (common
    # when the AI skipped marker extraction), skip the whole section.
    marker_rows = []
    for fi, fig in enumerate(figures, start=1):
        if not isinstance(fig, dict):
            continue
        fid = fig.get("figure local id") or f"#{fi}"
        for gi, g in enumerate(fig.get("graphs") or [], start=1):
            if not isinstance(g, dict):
                continue
            gid = g.get("graph local id") or f"g{gi}"
            for m in (g.get("sample_markers") or []):
                if not isinstance(m, dict):
                    continue
                marker_rows.append({
                    "fig": fid, "graph": gid,
                    "sample": m.get("sample local id") or "",
                    "color": m.get("color") or "",
                    "shape": m.get("shape") or "",
                    "line_style": m.get("line_style") or "",
                })
    if marker_rows:
        st.markdown("#### 🎨 Per-graph legend markers (sample_markers)")
        st.caption(
            "Copied from KMDS `graph.sample_markers[]`. Used to auto-assign "
            "samples when registering in wpd-auto."
        )
        df_m = _pd_u.DataFrame(marker_rows)

        def _fmt_color_html(c):
            if not c:
                return ""
            return (f"<span style='display:inline-block;width:14px;"
                    f"height:14px;border:1px solid #888;"
                    f"border-radius:2px;background:{c};"
                    f"vertical-align:middle;margin-right:4px'></span>"
                    f"<code>{c}</code>")
        df_m["color"] = df_m["color"].map(_fmt_color_html)
        st.markdown(
            df_m.to_html(escape=False, index=False),
            unsafe_allow_html=True,
        )


_WPD_AUTO_DEFAULT = "http://starryai.nims.go.jp/wpd-auto/"


def _ensure_trailing_slash(u: str) -> str:
    return u if u.endswith("/") else u + "/"


def _wpd_auto_base() -> str:
    """Alias for _wpd_auto_iframe_base — kept so older call sites don't
    need to change in one pass. Prefer the explicit `_wpd_auto_iframe_base`
    or `_wpd_auto_api_root` below going forward."""
    return _wpd_auto_iframe_base()


def _wpd_auto_iframe_base() -> str:
    """URL for the review iframe (what the user sees). Defaults to NIMS
    production when the sidebar hasn't been rendered yet."""
    return _ensure_trailing_slash(
        st.session_state.get("_wpd_auto_iframe", _WPD_AUTO_DEFAULT))


def _wpd_auto_api_root() -> str:
    """URL for /api/v1/* and /healthz (where extract/calibrate/pull hit).
    Separate from the iframe base so you can run the UI locally against a
    remote backend during UI development."""
    return _ensure_trailing_slash(
        st.session_state.get("_wpd_auto_api", _WPD_AUTO_DEFAULT))


def _wpd_auto_api_base() -> str:
    """{_wpd_auto_api_root()}api/v1 — the prefix every /extract,
    /calibrate, /collect call lives under."""
    return _wpd_auto_api_root() + "api/v1"


def _cleanup_orphans_for_paper(conn, paper_doi: str) -> dict:
    """Delete orphan-* measurement rows that have a non-orphan twin at
    the same (fig, series_label). curve_points are cascaded by hand since
    there's no FK. Rows with edited_by_user=TRUE are preserved regardless.
    Returns {"deleted_measurements": N, "deleted_points": N}.
    """
    # Find orphan rows that have a non-orphan equivalent (same fig, same
    # series_label, different sample_local_id, not itself orphan).
    orphan_rows = conn.execute("""
        SELECT m1.sample_local_id, m1.fig, m1.series_label
        FROM measurements m1
        WHERE m1.paper_doi = ?
          AND m1.sample_local_id LIKE 'orphan-%'
          AND COALESCE(m1.edited_by_user, FALSE) = FALSE
          AND EXISTS (
            SELECT 1 FROM measurements m2
            WHERE m2.paper_doi = m1.paper_doi
              AND m2.fig = m1.fig
              AND m2.series_label = m1.series_label
              AND m2.sample_local_id NOT LIKE 'orphan-%'
          )
    """, (paper_doi,)).fetchall()

    n_pts = 0
    n_meas = 0
    for sid, fig, label in orphan_rows:
        pts = conn.execute("""
            SELECT COUNT(*) FROM curve_points
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (paper_doi, sid, int(fig), label)).fetchone()[0]
        conn.execute("""
            DELETE FROM curve_points
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (paper_doi, sid, int(fig), label))
        conn.execute("""
            DELETE FROM measurements
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (paper_doi, sid, int(fig), label))
        n_pts += pts
        n_meas += 1

    # Also delete orphan samples with no remaining measurements.
    conn.execute("""
        DELETE FROM samples
        WHERE paper_doi = ? AND sample_local_id LIKE 'orphan-%'
          AND NOT EXISTS (
            SELECT 1 FROM measurements m
            WHERE m.paper_doi = samples.paper_doi
              AND m.sample_local_id = samples.sample_local_id
          )
    """, (paper_doi,))

    return {"deleted_measurements": n_meas, "deleted_points": n_pts}


def data_browser_tab():
    """📊 Local accumulator browser — papers / samples / cross-paper plot."""
    st.subheader("📊 Data Browser (collected papers)")
    st.caption(f"DB: `{_user_db_path()}` (switch users from the sidebar)")
    import ald_db, pandas as _pd, json as _jb
    try:
        conn = ald_db.connect(_user_db_path())
    except Exception as e:
        st.error(f"DB connect failed: {e}")
        return

    # ── Audit log (append-only, read-only view) ──────────────────────
    # Shows who did what and when. Independent from the per-paper
    # browser below so blocked / failed events (no paper row) still
    # surface. Hidden by default — most of the time the curator only
    # wants the paper view.
    with st.expander("🧾 Work log (extraction_log)", expanded=False):
        try:
            log_df = conn.execute(
                "SELECT ts, user, action, doi, license_status, "
                "provider, model, pdf_name, details "
                "FROM extraction_log ORDER BY ts DESC LIMIT 500"
            ).fetchdf()
        except Exception as e:
            st.caption(f"log read failed: {type(e).__name__}: {e}")
            log_df = None
        if log_df is not None and not log_df.empty:
            _col1, _col2, _col3 = st.columns(3)
            _col1.metric("rows (last 500)", len(log_df))
            _col2.metric("users",
                          int(log_df["user"].nunique()))
            _col3.metric("blocked",
                          int((log_df["action"] == "license_blocked").sum()))
            st.dataframe(
                log_df,
                use_container_width=True,
                hide_index=True,
                height=360,
            )
            st.download_button(
                ":material/download: Log CSV",
                data=log_df.to_csv(index=False).encode("utf-8"),
                file_name=f"figharvest_log_{_current_user()}.csv",
                mime="text/csv",
            )
        else:
            st.caption("No records yet.")

    try:
        papers_df = conn.execute("""
            SELECT doi, title, journal, year, ingested_at,
                   (SELECT COUNT(*) FROM samples WHERE paper_doi = p.doi) AS n_samples,
                   (SELECT COUNT(*) FROM curve_points WHERE paper_doi = p.doi) AS n_points
            FROM papers p
            ORDER BY ingested_at DESC
        """).fetchdf()
    except Exception as e:
        st.error(f"Failed to fetch papers: {e}")
        conn.close()
        return

    if papers_df.empty:
        st.info("No papers in the DB yet. Add some via the "
                "**📥 Ingest this paper's data into the DB** button on the Paper → wpd-auto tab.")
        conn.close()
        return

    # Summary
    c1, c2, c3 = st.columns(3)
    c1.metric("Papers", f"{len(papers_df):,}")
    c2.metric("Samples", int(papers_df["n_samples"].sum()))
    c3.metric("Data points", int(papers_df["n_points"].sum()))

    st.markdown("### Paper List")
    st.dataframe(papers_df, use_container_width=True, hide_index=True,
                 height=240)

    st.markdown("### Select a paper for details")
    paper_pick = st.selectbox(
        "DOI",
        options=papers_df["doi"].tolist(),
        format_func=lambda d: (
            f"{d} — {papers_df[papers_df['doi']==d]['title'].iloc[0][:60]}"
        ),
        key="db_browser_paper_pick",
    )
    if paper_pick:
        # Orphan cleanup: delete orphan-* rows that have a non-orphan twin
        # at the same (fig, series_label). Protected rows are preserved.
        orph_count = conn.execute("""
            SELECT COUNT(*) FROM measurements m1
            WHERE m1.paper_doi = ?
              AND m1.sample_local_id LIKE 'orphan-%'
              AND COALESCE(m1.edited_by_user, FALSE) = FALSE
              AND EXISTS (
                SELECT 1 FROM measurements m2
                WHERE m2.paper_doi = m1.paper_doi
                  AND m2.fig = m1.fig AND m2.series_label = m1.series_label
                  AND m2.sample_local_id NOT LIKE 'orphan-%'
              )
        """, (paper_pick,)).fetchone()[0]
        if orph_count > 0:
            cc1, cc2 = st.columns([3, 1])
            cc1.warning(
                f"⚠️ **{orph_count}** orphan-* measurements overlap with non-orphan "
                f"rows (leftover from past ingests without KMDS)."
            )
            if cc2.button(
                f"🧹 Clean up {orph_count} orphans",
                key=f"db_cleanup_orphans_{paper_pick}",
                use_container_width=True,
            ):
                try:
                    summary = _cleanup_orphans_for_paper(conn, paper_pick)
                    st.success(
                        f"✅ Deleted {summary['deleted_measurements']} measurements / "
                        f"{summary['deleted_points']} points"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"Cleanup failed: {type(e).__name__}: {e}")

        samples_df = conn.execute("""
            SELECT sample_local_id, name, mixing_type, description
            FROM samples WHERE paper_doi = ?
        """, (paper_pick,)).fetchdf()
        meas_df = conn.execute("""
            SELECT fig, sample_local_id, series_label,
                   prop_x, unit_x, prop_y, unit_y, n_points, edited_by_user
            FROM measurements WHERE paper_doi = ?
            ORDER BY fig, series_label
        """, (paper_pick,)).fetchdf()
        tcol, scol = st.columns(2)
        with tcol:
            st.caption(f"Samples ({len(samples_df)})")
            st.dataframe(samples_df, use_container_width=True,
                         hide_index=True, height=240)
        with scol:
            st.caption(f"Measurements ({len(meas_df)})")
            st.dataframe(meas_df, use_container_width=True,
                         hide_index=True, height=240)

        # Unit sources per graph (from the stored KMDS JSON)
        src_json_row = conn.execute(
            "SELECT source_json FROM papers WHERE doi = ?",
            (paper_pick,)).fetchone()
        if src_json_row and src_json_row[0]:
            try:
                _kmds_browser = _jb.loads(src_json_row[0])
                _render_unit_sources_table(_kmds_browser)
            except Exception as e:
                st.caption(f"unit_sources read failed: {type(e).__name__}: {e}")

        # Per-paper curve plot
        pts_df = conn.execute("""
            SELECT fig, sample_local_id, series_label, x, y
            FROM curve_points WHERE paper_doi = ?
            ORDER BY fig, series_label, point_order
        """, (paper_pick,)).fetchdf()
        if not pts_df.empty:
            fig_opts = sorted(pts_df["fig"].unique().tolist())
            fig_pick = st.selectbox(
                "Pick a fig to plot",
                options=fig_opts,
                format_func=lambda n: f"#{n}",
                key="db_browser_fig_pick",
            )
            sub = pts_df[pts_df["fig"] == fig_pick]
            try:
                import plotly.express as _px
                figp = _px.line(sub, x="x", y="y",
                                color="series_label", markers=True)
                figp.update_layout(
                    margin=dict(l=0, r=0, t=10, b=0),
                    legend=dict(orientation="h", y=-0.2),
                    height=450,
                )
                st.plotly_chart(figp, use_container_width=True)
            except Exception:
                pass

    conn.close()


def _json_dumps_bytes(obj):
    import json as _j
    return _j.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


# DOI / CrossRef license helpers live in license_utils so Streamlit sub-pages
# (e.g. the Scopus filter page) can share the same classification + cache.
from license_utils import (  # noqa: F401
    _extract_doi_from_text, _crossref_license, OA_FREE_STATUSES,
    _unpaywall_oa_pdf, _download_pdf_bytes,
    _pdf_license_from_bytes, _reconcile_license,
    _extract_doi_from_pdf_bytes,
    is_experimental_paper,
)


def _ai_kmds_extraction_section(ss):
    """AI → KMDS JSON extraction + local-LLM extraction UI.

    Shared between tabs so KMDS extraction is independent of chart
    digitization. Uses `paper_wpda_pdf_bytes` / `paper_wpda_pdf_name` keys
    so a PDF uploaded in Paper → wpd-auto is auto-reused here.
    """
    k_bytes, k_name = "paper_wpda_pdf_bytes", "paper_wpda_pdf_name"
    pdf_bytes_ai = ss.get(k_bytes, b"")
    pdf_name_ai = ss.get(k_name, "paper.pdf")

    provider = ss.get("_ai_provider", "Gemini")
    api_key = ss.get("_ai_key", "")
    model = ss.get("_ai_model", "")

    # Scopus Filter から Select された論文の情報を Step 1 の上に表示。
    # pills + タイトル + 著者 + ジャーナル/年/DOI、右端に Original Paper
    # ボタン。Streamlit の st.columns で左右分割。
    _hv_q = ss.get("_harvest_queue") or []
    _picked = _hv_q[0] if _hv_q else None
    if _picked:
        _pk_doi = str(_picked.get("doi") or "").strip()
        _pk_title = str(_picked.get("title") or "(untitled)")
        _pk_authors = str(_picked.get("authors") or "")
        _pk_year = str(_picked.get("year") or "")
        _pk_src = str(_picked.get("source") or "")
        _pk_cat = str(_picked.get("category") or "")
        _pk_lic = str(_picked.get("license") or "")
        _pk_lic_status = str(_picked.get("license_status") or "")

        # Pill 色定義 (Scopus Filter と同じパレット)。
        _LIC_PILL_HV = {
            "cc_by":        ("CC BY",         "#1b5e20", "#c8e6c9"),
            "cc0":          ("CC0",           "#0d47a1", "#bbdefb"),
        }
        _CAT_PILL_HV = {
            "experimental":  ("experimental",  "#004d40", "#b2dfdb"),
            "mixed":         ("mixed",         "#311b92", "#d1c4e9"),
        }
        _pills = ""
        if _pk_lic_status in _LIC_PILL_HV:
            _lbl, _fg, _bg = _LIC_PILL_HV[_pk_lic_status]
            if _pk_lic_status == "cc_by":
                _lbl = _pk_lic or "CC BY"
            _pills += (
                f"<span style='display:inline-block;padding:2px 10px;"
                f"border-radius:12px;background:{_bg};color:{_fg};"
                f"font-size:0.75rem;font-weight:600;margin-right:6px'>"
                f"{_lbl}</span>")
        if _pk_cat in _CAT_PILL_HV:
            _lbl, _fg, _bg = _CAT_PILL_HV[_pk_cat]
            _pills += (
                f"<span style='display:inline-block;padding:2px 10px;"
                f"border-radius:12px;background:{_bg};color:{_fg};"
                f"font-size:0.75rem;font-weight:600;margin-right:6px'>"
                f"{_lbl}</span>")

        # 1 行目メタ (著者 or 無し)、2 行目メタ (ジャーナル · 年 · DOI)。
        _meta2_bits = []
        if _pk_src:
            _meta2_bits.append(f"<i>{_pk_src}</i>")
        if _pk_year:
            _meta2_bits.append(_pk_year)
        if _pk_doi:
            _meta2_bits.append(f"<code>{_pk_doi}</code>")
        _meta1_html = (f"<br><small style='color:#444'>{_pk_authors}</small>"
                       if _pk_authors else "")
        _meta2_html = (f"<br><small style='color:#666'>"
                       f"{' · '.join(_meta2_bits)}</small>"
                       if _meta2_bits else "")

        with st.container(border=True):
            _pc_left, _pc_right = st.columns([6, 1])
            with _pc_left:
                st.markdown(
                    f"{_pills}<br>"
                    f"<span style='font-weight:600;font-size:1rem;"
                    f"line-height:1.3'>{_pk_title}</span>"
                    f"{_meta1_html}{_meta2_html}",
                    unsafe_allow_html=True,
                )
            with _pc_right:
                if _pk_doi:
                    st.link_button(
                        ":material/open_in_new: Original Paper",
                        f"https://doi.org/{_pk_doi}",
                        use_container_width=True,
                        help="Open doi.org in a new tab (for PDF download)",
                    )

        # Step 1 との間に少し air を入れる。
        st.markdown("<div style='height:0.6rem'></div>",
                    unsafe_allow_html=True)

    # ===================================================================
    # Step 1: PDF + DOI 入力
    # Step 2: 自動判定 (OA/ライセンス → 実験論文)。全部ローカル or abstract 経由で、
    #         非 OA の PDF 本文は一切 LLM へ送信しない。
    # Step 3: 全チェック通過で 🚀 抽出開始
    # ===================================================================

    # ─── Step 1: PDF + DOI ──────────────────────────────────
    st.markdown("### 1️⃣ Upload Paper PDF")

    # Streamlit doesn't actually wrap child widgets inside a st.markdown
    # <div>, so scoped CSS like `.kmds-step1-drop [data-testid=...]` never
    # matches. Instead, style the dropzone globally — orange dashed border
    # applies to every file_uploader on the page, which is fine because
    # the only prominent one is Step 1. Curators repeatedly missed the
    # dropzone when the Scopus-preset DOI pulled focus to the right column,
    # so making it visually dominant is worth the global side-effect.
    st.markdown("""
    <style>
      [data-testid="stFileUploaderDropzone"] {
        border: 2px dashed #ff6f00 !important;
        background: #fff8e1 !important;
        min-height: 140px !important;
      }
      [data-testid="stFileUploaderDropzone"]:hover {
        background: #ffecb3 !important;
        border-color: #e65100 !important;
      }
      [data-testid="stFileUploaderDropzoneInstructions"] span,
      [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #bf360c !important;
      }
      [data-testid="stFileUploaderDropzoneInstructions"] span {
        font-weight: 700 !important;
      }
    </style>
    """, unsafe_allow_html=True)

    # Drop zone が full-width、DOI 検出は裏で走らせて下に 1 行だけ表示。
    _pdf_up = st.file_uploader(
        "📄 Drop your paper PDF here",
        type=["pdf"], key="_kmds_pdf_up_ai",
        help="If you already uploaded it on the Paper → wpd-auto tab, it loads automatically. "
             "Swapping it here updates both tabs.",
    )
    if _pdf_up is not None:
        ss["paper_wpda_pdf_bytes"] = _pdf_up.getvalue()
        ss["paper_wpda_pdf_name"] = _pdf_up.name
        pdf_bytes_ai = _pdf_up.getvalue()
        pdf_name_ai = _pdf_up.name

    # DOI auto-detect (Scopus preset → filename → PDF body) — 入力欄は廃止。
    # PDF 本文に DOI が無い超レアケースのみ PDF-only ライセンス判定に fallback。
    _doi_from_name = _extract_doi_from_text(pdf_name_ai)
    _doi_from_pdf = (_extract_doi_from_pdf_bytes(pdf_bytes_ai)
                      if pdf_bytes_ai else "")
    _doi_preset = (ss.get("_kmds_doi_override") or "").strip()
    _doi_auto = _doi_preset or _doi_from_name or _doi_from_pdf
    doi_input = _doi_auto
    ss["_kmds_doi_override"] = _doi_auto

    # 1 行ステータス: PDF 状態 + DOI (リンク化) をまとめる。
    # DOI 自体を a タグにしてOriginal Paperへ飛ばす (別途リンクボタンは置かない)。
    if pdf_bytes_ai and _doi_auto:
        _src = ("Scopus" if _doi_preset else
                "filename" if _doi_from_name else "PDF body")
        st.markdown(
            f"<small>📄 <code>{pdf_name_ai}</code> "
            f"({len(pdf_bytes_ai):,} bytes) &nbsp;·&nbsp; "
            f"📎 DOI: "
            f"<a href='https://doi.org/{_doi_auto}' target='_blank'>"
            f"<code>{_doi_auto}</code></a> "
            f"<span style='color:#888'>({_src})</span></small>",
            unsafe_allow_html=True,
        )
    elif pdf_bytes_ai:
        st.markdown(
            f"<small>📄 <code>{pdf_name_ai}</code> "
            f"({len(pdf_bytes_ai):,} bytes) &nbsp;·&nbsp; "
            f"⚠ Couldn't detect DOI from PDF body — license will be judged from PDF body only"
            f"</small>",
            unsafe_allow_html=True,
        )
    elif _doi_auto:
        # PDF 未投入だが Scopus から DOI プリセット済みのケース。
        # DOI クリックで publisher サイトを開き、そこから PDF を DL する動線。
        st.markdown(
            f"<small>📎 DOI: "
            f"<a href='https://doi.org/{_doi_auto}' target='_blank'>"
            f"<code>{_doi_auto}</code></a> "
            f"<span style='color:#888'>(Scopus)</span> &nbsp;·&nbsp; "
            f"click to open the original paper and download the PDF</small>",
            unsafe_allow_html=True,
        )
    else:
        st.caption("Drop a PDF and the DOI will be auto-detected")

    # ─── Step 2: Auto Checks (Data type / OA / License) ──────────────
    # Step 1 (PDF ドロップ) との間に大きな余白を入れて section 感を出す。
    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
    st.markdown("### 2️⃣ Auto Checks")

    # Defaults so Step 3 can always read these variables, even when
    # the user hasn't filled in DOI / PDF yet.
    license_ok = False
    experimental_ok = False
    _final_status = "unknown"
    _is_experimental = None
    _has_input = bool(doi_input or pdf_bytes_ai)

    # OA + License judgments (computed first so Data type can gate on it).
    crossref_info = (_crossref_license(doi_input) if doi_input
                     else {"status": "unknown", "reason": "No DOI",
                           "publisher": "", "title": "",
                           "license_url": None})
    pdf_lic_info = (_pdf_license_from_bytes(pdf_bytes_ai)
                    if pdf_bytes_ai
                    else {"status": "unknown", "reason": "No PDF loaded",
                          "matched": []})
    reconciled = _reconcile_license(crossref_info, pdf_lic_info)
    _final_status = reconciled["status"]
    _reason = reconciled.get("reason", "")
    _pub = reconciled.get("publisher", "")
    _title = (reconciled.get("title") or "")[:80]
    _lurl = reconciled.get("license_url")
    license_ok = _has_input and _final_status in OA_FREE_STATUSES
    _OA_NG = {"closed", "elsevier_tdm", "unknown", "error"}
    _oa_ok = (_has_input and _final_status not in _OA_NG
              and _final_status != "conflict")

    # Data type (experimental) — only run if license passed.
    exp_result = None
    _exp_key_src = ""
    exp_cache_key = ""
    if license_ok:
        _exp_key_src = doi_input or (
            f"pdf:{hash(pdf_bytes_ai[:4096]) if pdf_bytes_ai else 'none'}")
        exp_cache_key = f"_exp_judgment_{_exp_key_src}|{provider}|{model}"
        exp_result = ss.get(exp_cache_key)
        if exp_result is None:
            with st.spinner("Fetching abstract and judging…"):
                exp_result = is_experimental_paper(
                    doi=doi_input, pdf_bytes=pdf_bytes_ai,
                    api_key=api_key, provider=provider, model=model,
                )
            ss[exp_cache_key] = exp_result
        _is_experimental = exp_result.get("is_experimental")
        experimental_ok = bool(_is_experimental)

    # Audit logs (block events) — same as before, preserve behavior.
    if _has_input and not license_ok and _final_status != "unknown":
        _blk_key = f"{doi_input}|{_final_status}"
        _blk_seen = ss.setdefault("_license_block_logged", set())
        if _blk_key not in _blk_seen:
            _blk_seen.add(_blk_key)
            try:
                import ald_db as _ald_log
                _ald_log.log_action(
                    _user_db_path(), user=_current_user(),
                    action="license_blocked", doi=(doi_input or None),
                    license_status=_final_status,
                    details={"publisher": _pub, "title": _title,
                             "crossref_status": reconciled.get("crossref_status"),
                             "pdf_status": reconciled.get("pdf_status"),
                             "reason": _reason},
                )
            except Exception:
                pass
    if exp_result is not None and not experimental_ok:
        _nex_key = f"{doi_input}|non_experimental"
        _nex_seen = ss.setdefault("_non_experimental_logged", set())
        if _nex_key not in _nex_seen:
            _nex_seen.add(_nex_key)
            try:
                import ald_db as _ald_log
                _ald_log.log_action(
                    _user_db_path(), user=_current_user(),
                    action="non_experimental_blocked",
                    doi=(doi_input or None),
                    license_status=_final_status,
                    details={
                        "paper_type": exp_result.get("paper_type") or "",
                        "method": exp_result.get("method") or "",
                        "confidence": exp_result.get("confidence") or "",
                        "cr_type": exp_result.get("cr_type") or "",
                        "reason": exp_result.get("reason") or "",
                    },
                )
            except Exception:
                pass

    # ── 3 column render: Data type / OA Check / License Check ──
    _c_dtype, _c_oa, _c_lic = st.columns(3, gap="small")

    # Data type
    with _c_dtype:
        st.markdown("**🧪 Data type**")
        if not _has_input:
            st.info(":material/hourglass_empty: Waiting for PDF / DOI")
        elif not license_ok:
            st.info(":material/lock: License check must pass first")
        else:
            _ptype = exp_result.get("paper_type") or ""
            _conf = exp_result.get("confidence") or ""
            _method = exp_result.get("method") or ""
            _exp_reason = exp_result.get("reason") or ""
            if experimental_ok:
                st.success(
                    f"✅ **Experimental** ({_ptype})  \n"
                    f"method: `{_method}` / confidence: `{_conf}`  \n"
                    f"{_exp_reason}"
                )
            else:
                st.error(
                    f"🚫 **Non-experimental** ({_ptype})  \n"
                    f"method: `{_method}` / confidence: `{_conf}`  \n"
                    f"{_exp_reason}"
                )
        with st.expander("📋 Details", expanded=False):
            if exp_result is not None:
                _cr_type = exp_result.get("cr_type") or ""
                if _cr_type:
                    st.markdown(f"**CrossRef type**: `{_cr_type}`")
                if exp_result.get("abstract"):
                    st.markdown("**Abstract** (CrossRef public metadata)")
                    st.caption(
                        exp_result["abstract"][:1200]
                        + ("..." if len(exp_result["abstract"]) > 1200 else ""))
                st.divider()
            st.markdown(
                "**Rules**\n\n"
                "**① Early reject by CrossRef type**\n"
                "- `review-article` / `book-chapter` → non-experimental (medium)\n\n"
                "**② LLM classification** (send abstract only to Claude / Gemini, never the PDF body)\n"
                "- paper_type ∈ {experimental, review, theory_simulation, methods, other}\n"
                "- Only `experimental` passes\n\n"
                "**③ Keyword heuristic** (abstract / first 3 pages of the PDF)\n"
                "- Experimental: synthesi / XRD / TEM / SEM / Raman / XPS / anneal, etc.\n"
                "- Review: review / overview / recent progress, etc.\n"
                "- Theory: DFT / first-principles / VASP / simulation, etc.\n"
                "- Experimental ≥2 and most hits → experimental; review ≥2 and most → review; "
                "otherwise pass by default.\n\n"
                "**Priority**: ① CrossRef type → ② LLM → ③ heuristic"
            )
        # Re-judge button — only meaningful after a judgment ran.
        if exp_result is not None:
            _spc, _btn = st.columns([2, 1])
            with _btn:
                if st.button(
                    "🔄 Re-judge", key=f"_exp_rerun_{_exp_key_src}",
                    help="Re-run abstract / heuristic judgment",
                    use_container_width=True,
                ):
                    ss.pop(exp_cache_key, None)
                    st.rerun()

    # OA Check
    with _c_oa:
        st.markdown("**🌐 OA Check**")
        if not _has_input:
            st.info(":material/hourglass_empty: Waiting for PDF / DOI")
        else:
            if _oa_ok:
                st.success(f"✅ **Open Access**  \n{crossref_info.get('reason', '')}")
            elif _final_status == "conflict":
                st.warning(f"⚠ **Metadata conflict**  \n{_reason}")
            else:
                st.error(
                    f"🚫 **Non-OA** ({crossref_info.get('reason', '-')})  \n"
                    "Blocked from sending to commercial LLM"
                )
        with st.expander("📋 Details", expanded=False):
            st.markdown(
                "**Rules**\n\n"
                "OA = a CrossRef license URL exists and the status is not "
                "`closed` / `elsevier_tdm` / `unknown` / `error`.  \n"
                "If the PDF body scan disagrees, it's treated as `conflict` (blocked).\n\n"
                "**No PDF body loaded** → use CrossRef judgment as-is  \n"
                "**No DOI** → judge from PDF body only"
            )

    # License Check
    with _c_lic:
        st.markdown("**📜 License Check**")
        if not _has_input:
            st.info(":material/hourglass_empty: Waiting for PDF / DOI")
        else:
            if license_ok:
                st.success(
                    f"✅ **{crossref_info.get('reason', '')}**  \n"
                    f"{pdf_lic_info.get('reason', '')}"
                )
            elif _final_status == "conflict":
                st.warning(f"⚠ **Conflict**  \n{_reason}")
            else:
                st.error(
                    f"🚫 **{crossref_info.get('reason', '-')}**  \n"
                    + (f"PDF body: {pdf_lic_info.get('reason', '')}  \n"
                       if pdf_bytes_ai else "")
                    + "CC BY / CC0 only"
                )
        with st.expander("📋 Details", expanded=False):
            _meta_lines = []
            if _pub:
                _meta_lines.append(f"**Publisher**: {_pub}")
            if _title:
                _meta_lines.append(f"**Title**: _{_title}..._")
            if _lurl:
                _meta_lines.append(f"**License URL**: {_lurl}")
            if _meta_lines:
                st.markdown("  \n".join(_meta_lines))
            if pdf_lic_info.get("matched"):
                st.markdown("**PDF body matches**")
                for lbl, snip in pdf_lic_info["matched"]:
                    st.caption(f"- `{lbl}` : {snip[:120]}")
            if _meta_lines or pdf_lic_info.get("matched"):
                st.divider()
            st.markdown(
                "**Rules**\n\n"
                "**① CrossRef metadata** (`/works/{DOI}`)\n"
                "- `creativecommons.org/licenses/by/{2.0|3.0|4.0}` → **CC BY** ✅\n"
                "- `creativecommons.org/publicdomain/zero` → **CC0** ✅\n"
                "- `by-nc[-sa|nd]` → **CC BY-NC** 🚫\n"
                "- `by-sa` / `by-nd` → **CC BY-SA / BY-ND** 🚫\n"
                "- `tdmrep-license` / `elsevier.com` → **Elsevier TDM** 🚫\n"
                "- No info → **unknown / closed** 🚫\n\n"
                "**② PDF body scan** (first 2 pages via PyMuPDF)\n"
                "- `CC0 / public domain` → CC0\n"
                "- `CC[-]?BY[-]?NC` → BY-NC\n"
                "- `CC[-]?BY[-]?SA / share-alike` → BY-SA\n"
                "- `CC[-]?BY[-]?ND / no derivatives` → BY-ND\n"
                "- `CC[-]?BY` → CC BY\n"
                "- `all rights reserved` → closed\n\n"
                "**Pass condition**: `cc_by` or `cc0` only"
            )

    # ─── Step 3: Run Extraction ──────────────────────────────
    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
    st.markdown("### 3️⃣ Run Extraction")
    _s3a, _s3b = st.columns([2, 1])
    with _s3a:
        st.caption(
            f"Provider: **{provider}** / model: `{model or '(not selected)'}`  "
            "— change in the sidebar"
        )
        # Pre-flight checklist
        _checks = []
        _checks.append(("API key", bool(api_key)))
        _checks.append(("Model", bool(model)))
        _checks.append(("PDF", bool(pdf_bytes_ai)))
        _checks.append(("OA / license", bool(license_ok)))
        _checks.append(("Experimental paper", bool(experimental_ok)))
        _ok_cnt = sum(1 for _, ok in _checks if ok)
        _summary = " ".join(
            f"{'✅' if ok else '⬜'} {lab}" for lab, ok in _checks
        )
        st.caption(f"Ready status ({_ok_cnt}/{len(_checks)}): {_summary}")
    with _s3b:
        btn_disabled = not (api_key and pdf_bytes_ai and model
                             and license_ok and experimental_ok)
        _run_btn = st.button(
            f"🚀 Start extraction with {provider}", key="paper_ai_run",
            type="primary", use_container_width=True, disabled=btn_disabled,
        )
    if _run_btn:
        try:
            import base64 as _b64g
            import requests as _rq
            import time as _tg
            import json as _jg

            schema_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "publication_extension_v15.2.5_nullable.json",
            )
            prompt_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "extraction_prompt.md",
            )
            prompt_body = ""
            if os.path.exists(prompt_path):
                with open(prompt_path) as f:
                    prompt_body = f.read()
            schema_body = ""
            if os.path.exists(schema_path):
                with open(schema_path) as f:
                    raw_schema = _jg.load(f)
                def _slim(node):
                    # Keep "description" so critical instructions (title must
                    # be extracted, sample name prefers legend label etc.)
                    # reach the model. Only drop verbose metadata.
                    DROP = {"$comment", "default", "readOnly", "writeOnly",
                            "markdownDescription"}
                    if isinstance(node, dict):
                        return {k: _slim(v) for k, v in node.items()
                                if k not in DROP and not k.startswith("x-")}
                    if isinstance(node, list):
                        return [_slim(x) for x in node]
                    return node
                schema_body = _jg.dumps(_slim(raw_schema),
                                        ensure_ascii=False, separators=(",", ":"))

            full_prompt = (
                "Extract the attached paper PDF into KMDS JSON conforming "
                "to the schema below.\n\n"
                "--- RULES ---\n" + (prompt_body or "Record only values "
                "explicitly stated in the paper. Use null for unknowns.") +
                "\n\n--- KMDS SCHEMA ---\n" + schema_body +
                "\n\n--- OUTPUT ---\nReturn ONLY the KMDS JSON object. "
                "No markdown fences, no prose."
            )

            t0 = _tg.time()
            prog = st.progress(0.0, text=f"Preparing request to {provider}…")
            raw_out = ""

            if provider == "Gemini":
                UP_BASE = "https://generativelanguage.googleapis.com"
                prog.progress(0.1, text="Uploading PDF to Gemini Files API…")
                up_r = _rq.post(
                    f"{UP_BASE}/upload/v1beta/files?key={api_key}",
                    headers={
                        "X-Goog-Upload-Protocol": "resumable",
                        "X-Goog-Upload-Command": "start",
                        "X-Goog-Upload-Header-Content-Length": str(len(pdf_bytes_ai)),
                        "X-Goog-Upload-Header-Content-Type": "application/pdf",
                        "Content-Type": "application/json",
                    },
                    json={"file": {"display_name": pdf_name_ai}}, timeout=60,
                )
                if up_r.status_code != 200:
                    raise RuntimeError(f"Upload init HTTP {up_r.status_code}: {up_r.text[:400]}")
                upload_url = up_r.headers.get("X-Goog-Upload-URL")
                if not upload_url:
                    raise RuntimeError(f"Upload URL missing. Headers: {dict(up_r.headers)}")
                put_r = _rq.post(
                    upload_url,
                    headers={
                        "Content-Length": str(len(pdf_bytes_ai)),
                        "X-Goog-Upload-Offset": "0",
                        "X-Goog-Upload-Command": "upload, finalize",
                    },
                    data=pdf_bytes_ai, timeout=300,
                )
                if put_r.status_code != 200:
                    raise RuntimeError(f"Upload HTTP {put_r.status_code}: {put_r.text[:400]}")
                file_uri = put_r.json()["file"]["uri"]

                prog.progress(0.4, text=f"Extracting with {model}… (PDF {len(pdf_bytes_ai)/1024:.0f}KB)")
                url = (f"https://generativelanguage.googleapis.com/v1beta/"
                       f"models/{model}:generateContent?key={api_key}")
                body = {
                    "contents": [{"parts": [
                        {"file_data": {"mime_type": "application/pdf",
                                       "file_uri": file_uri}},
                        {"text": full_prompt},
                    ]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": 0.1,
                    },
                }
                r = None
                for attempt in range(4):
                    r = _rq.post(url, json=body, timeout=600)
                    if r.status_code != 503:
                        break
                    wait = 15 * (2 ** attempt)
                    prog.progress(0.4,
                        text=f"Model overloaded (503), waiting {wait}s to retry (attempt {attempt+1}/4)…")
                    _tg.sleep(wait)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                data = r.json()
                try:
                    raw_out = data["candidates"][0]["content"]["parts"][0]["text"]
                except (KeyError, IndexError):
                    raise RuntimeError(f"Unexpected response: {str(data)[:500]}")

            else:  # Claude (streaming SSE)
                prog.progress(0.3, text=f"Extracting with {model}… (PDF {len(pdf_bytes_ai)/1024:.0f}KB)")
                pdf_b64 = _b64g.b64encode(pdf_bytes_ai).decode("ascii")
                url = "https://api.anthropic.com/v1/messages"
                # Stream the response so the TCP connection stays active
                # with incremental SSE events — otherwise long (60-180s)
                # Claude generations go silent on the wire and corporate
                # proxies (NIMS proxyout.nims.go.jp:8888) kill the idle
                # tunnel with ECONNRESET. 128K extended-output beta is
                # kept because panel-heavy papers (9+ panels) routinely
                # need 20-40K output tokens.
                headers = {
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "anthropic-beta": "output-128k-2025-02-19",
                    "content-type": "application/json",
                    "accept": "text/event-stream",
                }
                body = {
                    "model": model,
                    "max_tokens": 64000,
                    "stream": True,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "document",
                             "source": {"type": "base64",
                                        "media_type": "application/pdf",
                                        "data": pdf_b64}},
                            {"type": "text", "text": full_prompt},
                        ],
                    }],
                }

                def _consume_stream(resp) -> tuple:
                    """Parse Anthropic SSE → (concatenated_text, stop_reason,
                    output_tokens). Raises on error events."""
                    import json as _js
                    pieces = []
                    stop_reason = None
                    out_tokens = None
                    last_prog_update = _tg.time()
                    for line in resp.iter_lines(decode_unicode=True):
                        if not line or not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if not payload:
                            continue
                        try:
                            ev = _js.loads(payload)
                        except Exception:
                            continue
                        etype = ev.get("type")
                        if etype == "content_block_delta":
                            delta = ev.get("delta") or {}
                            if delta.get("type") == "text_delta":
                                pieces.append(delta.get("text") or "")
                                # Throttle progress updates (otherwise
                                # Streamlit re-renders on every chunk and
                                # the UI thrashes).
                                _now = _tg.time()
                                if _now - last_prog_update > 1.0:
                                    _chars = sum(len(p) for p in pieces)
                                    prog.progress(
                                        0.5,
                                        text=(f"Extracting with {model}… "
                                              f"({_chars/1024:.1f}KB received)"),
                                    )
                                    last_prog_update = _now
                        elif etype == "message_delta":
                            d = ev.get("delta") or {}
                            if d.get("stop_reason"):
                                stop_reason = d["stop_reason"]
                            u = ev.get("usage") or {}
                            if u.get("output_tokens"):
                                out_tokens = u["output_tokens"]
                        elif etype == "error":
                            err = ev.get("error") or {}
                            raise RuntimeError(
                                f"stream error: {err.get('type')}: "
                                f"{err.get('message')}"
                            )
                    return "".join(pieces), stop_reason, out_tokens

                # Retry on rate-limits AND TCP-level resets both before
                # and during the stream (big PDF + NIMS proxy occasionally
                # kills the tunnel mid-generation).
                raw_out = None
                stop_reason = None
                out_tokens = None
                _last_conn_err = None
                for attempt in range(4):
                    try:
                        r = _rq.post(url, headers=headers, json=body,
                                     timeout=600, stream=True)
                        if r.status_code in (429, 503, 529):
                            r.close()
                            wait = 20 * (2 ** attempt)
                            prog.progress(0.3,
                                text=f"Rate limit / overload ({r.status_code}), "
                                     f"waiting {wait}s to retry…")
                            _tg.sleep(wait)
                            continue
                        if r.status_code != 200:
                            # Retry once without 128K beta on 400/403/404
                            # in case the account isn't opted in.
                            err_body = r.text[:500]
                            r.close()
                            if ("anthropic-beta" in headers
                                    and r.status_code in (400, 403, 404)):
                                headers.pop("anthropic-beta", None)
                                body["max_tokens"] = 32000
                                continue
                            raise RuntimeError(
                                f"HTTP {r.status_code}: {err_body}")
                        raw_out, stop_reason, out_tokens = _consume_stream(r)
                        break
                    except (_rq.exceptions.ConnectionError,
                            _rq.exceptions.ChunkedEncodingError,
                            _rq.exceptions.ReadTimeout) as _ce:
                        _last_conn_err = _ce
                        wait = 20 * (2 ** attempt)
                        prog.progress(0.3,
                            text=f"Connection dropped ({type(_ce).__name__}), "
                                 f"waiting {wait}s to retry "
                                 f"(attempt {attempt+1}/4)…")
                        _tg.sleep(wait)
                        continue
                if raw_out is None:
                    raise RuntimeError(
                        f"All 4 connection retries failed: "
                        f"{type(_last_conn_err).__name__}: {_last_conn_err}"
                        if _last_conn_err else
                        "Stream fetch failed (no details)"
                    )
                if stop_reason == "max_tokens":
                    st.warning(
                        f"⚠️ Claude hit the max_tokens limit "
                        f"({body['max_tokens']}, used {out_tokens}), so the "
                        f"response was cut off. JSON parsing below will fail. "
                        f"Split the PDF or shorten the prompt."
                    )
                ss["paper_ai_stop_reason"] = stop_reason
                ss["paper_ai_output_tokens"] = out_tokens

            elapsed_ai = _tg.time() - t0
            prog.progress(1.0, text=f"Done ({elapsed_ai:.1f}s)")
            ss["paper_ai_raw"] = raw_out
            ss["paper_ai_elapsed"] = elapsed_ai
            ss["paper_ai_provider_used"] = provider
            ss["paper_ai_model_used"] = model
            # Persist KMDS result keyed by PDF hash so the next reload
            # finds the extraction already done.
            _save_session_cache(ss, ss.get("paper_wpda_pdf_bytes", b""))
            try:
                import ald_db as _ald_log
                _ald_log.log_action(
                    _user_db_path(), user=_current_user(),
                    action="ai_extract_ok",
                    doi=(doi_input or None), license_status=_status,
                    provider=provider, model=model,
                    pdf_name=pdf_name_ai,
                    pdf_hash=_pdf_hash(pdf_bytes_ai),
                    details={"elapsed_s": round(elapsed_ai, 2),
                              "output_tokens": ss.get("paper_ai_output_tokens"),
                              "stop_reason": ss.get("paper_ai_stop_reason")},
                )
            except Exception:
                pass
        except Exception as e:
            st.error(f"Failed: {type(e).__name__}: {e}")
            try:
                import ald_db as _ald_log
                _ald_log.log_action(
                    _user_db_path(), user=_current_user(),
                    action="ai_extract_fail",
                    doi=(doi_input or None), license_status=_status,
                    provider=provider, model=model,
                    pdf_name=pdf_name_ai,
                    pdf_hash=_pdf_hash(pdf_bytes_ai),
                    details={"error": f"{type(e).__name__}: {str(e)[:200]}"},
                )
            except Exception:
                pass

    if "paper_ai_raw" in ss:
        st.success(
            f"{ss.get('paper_ai_provider_used','?')} / "
            f"{ss.get('paper_ai_model_used','?')} extraction done "
            f"(took {ss.get('paper_ai_elapsed', 0):.1f}s)"
        )

    # Editable textarea showing the raw extracted JSON. Users can also
    # paste a JSON they got from somewhere else and the downstream UI
    # (review, DB ingest, Section 5 overlay) will pick it up.
    kmds_json_text = st.text_area(
        "Extraction result (JSON)",
        value=ss.get("paper_ai_raw", ""),
        height=200,
        key="paper_claudeproj_json_text",
        placeholder='{\n  "metadata": {...},\n  "materials": [...]\n}',
        help="The AI extraction result lands here. You can also paste in your own JSON.",
    )
    if kmds_json_text.strip():
        import json as _j
        parsed_kmds = None
        try:
            parsed_kmds = _j.loads(kmds_json_text)
        except Exception as e:
            st.error(f"JSON parse failed: {e}")
        # Auto-save whenever the textarea round-trips (user paste,
        # Streamlit's text_area writes to session_state automatically).
        _save_session_cache(ss, ss.get("paper_wpda_pdf_bytes", b""))
        if parsed_kmds is not None:
            st.download_button(
                "⬇️ Download JSON",
                data=_j.dumps(parsed_kmds, ensure_ascii=False, indent=2
                              ).encode("utf-8"),
                file_name="kmds.json",
                mime="application/json",
                key="paper_claudeproj_dl",
            )


def _wrap_for_kmds_viewer(data: dict) -> dict:
    """Normalize the extraction JSON so kmds_viewer.html can render it.

    The viewer expects the KMDS-ish layout `{metadata: {publication: {...}},
    materials: [...]}`. When the AI returns the newer flat publication_extension
    shape (top-level DOI / title / samples), synthesize a thin wrapper and
    deduplicate sample.components[] into a materials[] list for the overview.
    """
    if not isinstance(data, dict):
        return data
    if data.get("metadata") and isinstance(data["metadata"], dict) \
            and data["metadata"].get("publication"):
        return data
    if "DOI" in data or "title" in data or "authors" in data:
        materials = list(data.get("materials") or [])
        if not materials:
            seen: dict = {}
            order: list = []
            for sm in (data.get("samples") or []):
                if not isinstance(sm, dict):
                    continue
                for c in (sm.get("components") or []):
                    if not isinstance(c, dict):
                        continue
                    key = str(c.get("name") or "").strip()
                    if not key:
                        continue
                    if key not in seen:
                        seen[key] = {
                            "id": f"m-{len(order)+1:03d}",
                            "name": c.get("name"),
                            "description": c.get("description"),
                            "role": c.get("role"),
                            "references": c.get("references"),
                            "used_in_samples": [],
                        }
                        order.append(key)
                    sid = sm.get("sample local id") or sm.get("name")
                    if sid:
                        seen[key]["used_in_samples"].append(sid)
            materials = [seen[k] for k in order]
        return {
            "metadata": {
                "data name": (data.get("title") or "")[:80] or None,
                "data classification": None,
                "data generation date": None,
                "data source": data.get("DOI"),
                "contributor": None,
                "keywords": (data.get("author keywords")
                             or data.get("keywords")),
                "embargo": None,
                "rights": None,
                "publication": data,
            },
            "materials": materials,
            "system": data.get("system"),
        }
    return data


def _annotate_graph_panel_names(data: dict) -> dict:
    """Backfill `graph name` with the paper's panel label (Fig. 4a / 4b /…).

    Older extractions (and sloppier models) write generic `graph local id`
    values like `g-004` which then surface in the viewer pills. Here we
    walk the figures and, when `graph name` is missing or generic, derive
    a human name from:

      1. the figure's local id (e.g. "Fig. 4") +
      2. the first "(X)" / "Panel (X)" / "panel X" letter we find in
         `graph.description` / `graph.structure` / `graph local id`.

    Idempotent — if `graph name` is already something meaningful
    (contains "Fig" or starts with a non-"g-" letter) we leave it alone.
    """
    import re as _re_g
    if not isinstance(data, dict):
        return data
    pub = (data.get("metadata") or {}).get("publication") or {}
    figures = pub.get("figures") or data.get("figures") or []
    for fig in figures:
        if not isinstance(fig, dict):
            continue
        fid_raw = str(fig.get("figure local id") or "").strip()
        # Match S?<digits> and strip leading zeros so "f-004" → "4",
        # "fig-s003" → "S3", "Fig. 12" → "12".
        fid_m = _re_g.search(r"(S?)0*(\d+)", fid_raw, flags=_re_g.IGNORECASE)
        fig_num = (f"{fid_m.group(1).upper()}{fid_m.group(2)}"
                   if fid_m else None)
        graphs = fig.get("graphs") or []
        letters = "abcdefghijklmnopqrstuvwxyz"
        auto_i = 0
        for g in graphs:
            if not isinstance(g, dict):
                continue
            existing = str(g.get("graph name") or "").strip()
            if existing and (existing.lower().startswith("fig")
                             or not _re_g.match(r"^g[-_]?\d+$",
                                                 existing.lower())):
                continue
            # Panel letter: look in description → structure → graph id.
            panel = None
            for src in (g.get("description"), g.get("structure"),
                         g.get("graph local id")):
                if not src:
                    continue
                s = str(src)
                m = (_re_g.search(r"\(([a-z])\)", s, flags=_re_g.IGNORECASE)
                     or _re_g.search(r"\bpanel\s+\(?([a-z])\)?",
                                     s, flags=_re_g.IGNORECASE)
                     or _re_g.search(r"Fig\.?\s*\d+\s*([a-z])\b",
                                     s, flags=_re_g.IGNORECASE))
                if m:
                    panel = m.group(1).lower()
                    break
            # Positional fallback: single-graph figures get no letter,
            # multi-graph figures step through a, b, c, … for consistency.
            if panel is None and len(graphs) > 1:
                panel = letters[auto_i] if auto_i < len(letters) else None
            auto_i += 1
            if fig_num and panel:
                g["graph name"] = f"Fig. {fig_num}{panel}"
            elif fig_num:
                g["graph name"] = f"Fig. {fig_num}"
    return data


def _kmds_review_render(data: dict):
    """Embed the standalone KMDS Paper Record Viewer with injected data.

    Loads src/kmds_viewer.html every call so edits to the viewer are picked
    up live. `window.KMDS_DATA` is set via an injected <script> tag so the
    viewer's own `validateAndRender(...)` runs on DOMContentLoaded.
    """
    import streamlit.components.v1 as components
    viewer_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "kmds_viewer.html",
    )
    if not os.path.exists(viewer_path):
        st.error(f"KMDS viewer HTML not found at {viewer_path}")
        return
    with open(viewer_path, encoding="utf-8") as f:
        html = f.read()

    data = _wrap_for_kmds_viewer(data)
    data = _annotate_graph_panel_names(data)
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    inject = (
        "<script>\n"
        "window.KMDS_DATA = " + data_json + ";\n"
        "window.addEventListener('DOMContentLoaded', () => {\n"
        "  try { validateAndRender(window.KMDS_DATA); } catch (e) {\n"
        "    const b = document.getElementById('errorBox');\n"
        "    if (b) { b.textContent = 'Auto-render failed: ' + e.message;\n"
        "             b.classList.add('show'); }\n"
        "  }\n"
        "});\n"
        "</script>\n</body>"
    )
    html = html.replace("</body>", inject, 1)
    components.html(html, height=1600, scrolling=True)


def vlm_kmds_tab():
    """Claude + KMDS: PDF upload → AI extraction → Starrydata-like review."""
    ss = st.session_state

    # --- AI extraction section (its Step 2 includes the PDF uploader
    # shared via session_state with Paper → wpd-auto, so no separate
    # uploader needed here any more) ---
    _ai_kmds_extraction_section(ss)

    st.divider()

    # --- Paper review (Starrydata-style KMDS viewer) ---
    # File uploader + title override were removed; the uploader is still
    # available in Advanced Tools → KMDS record viewer / editor.
    raw_json = ss.get("paper_claudeproj_json_text", "") or ""
    if raw_json.strip():
        st.subheader("📄 Paper Review")
        try:
            _kmds_review_render(json.loads(raw_json))
        except Exception as e:
            st.warning(f"KMDS JSON parse failed: {e}")

    # ── KMDS vocabulary lookup (only advanced tool worth keeping) ──
    # Lets the curator check in advance whether a property name is on
    # the official KMDS vocabulary or will be created as an extension.
    # Kept outside the Paper → wpd-auto flow but inside the KMDS tab
    # so it's one click away.
    st.divider()
    with st.expander("🔍 KMDS vocabulary check", expanded=False):
        st.caption(
            "Check whether a known property name is in the official KMDS "
            "vocabulary or will be added as an extension."
        )
        try:
            import kmds_vocab
            vocab_ok = kmds_vocab.available()
        except Exception as e:
            st.error(f"kmds_vocab unavailable: {e}")
            vocab_ok = False
        if vocab_ok:
            q = st.text_input(
                "Property name",
                placeholder="e.g. Seebeck coefficient, Discharge capacity",
                key="kmds_vocab_query",
            )
            if q.strip():
                match = kmds_vocab.match(q.strip())
                if match:
                    is_ext = kmds_vocab.is_extension(match)
                    unit = kmds_vocab.unit_of(match) or "—"
                    icon = "🔵 extension" if is_ext else "✅ official"
                    st.success(
                        f"**{match}** ({icon}) · default unit: `{unit}`")
                else:
                    st.warning(
                        f"'{q}' isn't in the KMDS vocabulary. "
                        "It'll be created as an extension on first use."
                    )
        else:
            st.info("Can't load KMDS vocabulary "
                    "(ncmrd_schema_tanaka.json missing?)")


def _render_scopus_harvest_queue():
    """No-op: the Scopus → Harvest queue banner was removed because the
    single-paper handoff from Scopus Filter already pre-fills Step 1
    directly. Showing the same 1-paper banner with an "抽出" button that
    just re-presets the DOI was redundant."""
    return


def main():
    # Full-width layout + zero horizontal scroll. Streamlit's default
    # .block-container has a max-width of ~46rem even with layout="wide"
    # in some builds, and various child elements (data_editor, wide code
    # blocks, oversized images) still push past the viewport unless we
    # clamp them explicitly.
    st.markdown("""
    <style>
      /* Hide Streamlit's built-in header (Deploy button, 3-dot menu, "Running"
         badge). Their fixed slot on the right was the reason the page could
         still slide sideways even after overflow-x: hidden — Streamlit
         reserves horizontal space for them regardless of layout=wide. */
      header[data-testid="stHeader"] {display: none !important;}
      [data-testid="stToolbar"]      {display: none !important;}
      [data-testid="stDecoration"]   {display: none !important;}
      [data-testid="stStatusWidget"] {display: none !important;}
      #MainMenu {visibility: hidden !important;}
      footer   {visibility: hidden !important;}

      html, body {overflow-x: hidden !important; width: 100% !important;}
      * {max-width: 100%;}
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"] {
        overflow-x: hidden !important;
        max-width: 100vw !important;
      }
      .main .block-container,
      section.main > div.block-container {
        max-width: 100% !important;
        width: 100% !important;
        padding: 0.2rem 0.8rem !important;
      }

      /* Global vertical rhythm — tighten the stack gap everywhere.
         Streamlit's default stVerticalBlock gap is ~1rem which wastes
         half a screen on a page with many sections. */
      [data-testid="stVerticalBlock"] {gap: 0.2rem !important;}
      [data-testid="stHorizontalBlock"] {gap: 0.3rem !important;}
      .element-container {margin-bottom: 0 !important; margin-top: 0 !important;}
      /* Container border (st.container(border=True)) — default padding
         is ~1rem which bloats row cards. */
      [data-testid="stVerticalBlockBorderWrapper"] {
        padding: 0.4rem 0.6rem !important;
      }
      /* Full width for the main content area next to the sidebar. */
      section[data-testid="stSidebar"] + section {width: 100% !important;}
      [data-testid="stSidebar"] {min-width: 240px; max-width: 280px;}

      /* Image: fit inside its column both ways. */
      /* Image: obey BOTH max-width (column) AND max-height (viewport) so
         landscape charts shrink to fit without ever being clipped. Do NOT
         force width:100% — that overrides the natural aspect and cuts the
         axis ticks off along one edge. */
      [data-testid="stImage"] img,
      [data-testid="stImage"] > img,
      div[data-testid="stImage"] img {
        max-width: 100% !important;
        max-height: 38vh !important;
        width: auto !important;
        height: auto !important;
        margin: 0 auto !important;
        display: block !important;
        object-fit: contain !important;
      }
      /* Data editor: cap height so it doesn't push everything below it
         off-screen; a scrollbar appears inside the table instead. */
      [data-testid="stDataEditor"] > div {
        max-height: 42vh !important;
        overflow-y: auto !important;
      }
      /* Column must be allowed to shrink below its content (default
         min-width:auto blocks that) but NOT clip children — clipping
         was what removed the calibration markers near the image edge. */
      [data-testid="stColumn"], [data-testid="column"] {
        min-width: 0 !important;
        max-width: 100% !important;
      }
      [data-testid="stHorizontalBlock"] {
        max-width: 100% !important;
        flex-wrap: wrap;
      }

      /* Long JSON lines were the other source of horizontal scroll. */
      pre, code {white-space: pre-wrap !important; word-break: break-word;}

      /* Data editor / dataframe: keep inside the column width. */
      [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
        max-width: 100% !important;
        overflow-x: auto;  /* scroll INSIDE the table, not the whole page */
      }

      div[data-testid="stExpander"] summary {padding: 0.15rem 0.4rem;}
      h1 {font-size: 1.35rem !important; margin: 0 0 0.15rem 0 !important;}
      h2 {font-size: 1.1rem !important; margin: 0.1rem 0 0.1rem !important;}
      h3 {font-size: 1rem !important;    margin: 0.1rem 0 0.05rem !important;}
      .stMarkdown p {margin-bottom: 0.1rem !important; margin-top: 0 !important;}
      [data-testid="stDownloadButton"] button {white-space: nowrap;}

      /* Divider — thinner + much tighter. Was 1.4rem top+bottom
         which single-handedly added 45px of air per section. */
      hr, [data-testid="stDivider"] hr {
        border: 0 !important;
        border-top: 1px solid #d0d4dc !important;
        margin: 0.25rem 0 !important;
      }
      /* Subheaders no longer need extra air now that gap is tightened. */
      [data-testid="stSubheader"] {
        padding-top: 0 !important;
        margin-bottom: 0.1rem !important;
      }
      /* Info / success / error alert boxes — Streamlit's default is
         1rem of padding which eats a lot of vertical space. */
      [data-testid="stAlert"] {
        padding: 0.4rem 0.6rem !important;
        margin: 0.1rem 0 !important;
      }
      /* Alerts that sit side-by-side in a horizontal block (Step 2:
         Data type / OA / License) must appear the same height so the
         3-column row looks balanced. Fix the height outright and let
         overflow scroll internally. We have to target both the outer
         [data-testid="stAlert"] wrapper AND its immediate child div
         (Streamlit renders the colored alert body inside a nested div
         that sets its own min-height based on content). */
      [data-testid="stHorizontalBlock"] {align-items: flex-start !important;}
      [data-testid="stHorizontalBlock"] [data-testid="stAlert"],
      [data-testid="stHorizontalBlock"] [data-testid="stAlert"] > div,
      [data-testid="stHorizontalBlock"] [data-testid="stAlertContent"] {
        height: 8rem !important;
        min-height: 8rem !important;
        max-height: 8rem !important;
        box-sizing: border-box !important;
        overflow-y: auto !important;
      }
      /* Expanders — less bottom margin so stacked sections don't drift. */
      div[data-testid="stExpander"] {
        margin: 0.1rem 0 !important;
      }
      /* Captions below headers / fields — collapse the baseline air. */
      [data-testid="stCaptionContainer"],
      .stMarkdown small {margin: 0 !important;}
      /* Buttons — default has 0.5rem top padding. Shrink the whole
         button + its row margin. */
      [data-testid="stButton"] button,
      [data-testid="stLinkButton"] a {
        padding: 0.25rem 0.6rem !important;
        min-height: 2rem !important;
      }
      /* file_uploader area — remove extra vertical air that isn't the
         drop zone itself. */
      [data-testid="stFileUploader"] {margin: 0 !important;}
      [data-testid="stFileUploader"] label {
        margin-bottom: 0.1rem !important;
      }
      /* Form text input: shrink the label gap. */
      [data-testid="stTextInput"] label {
        margin-bottom: 0.1rem !important;
      }
    </style>
    """, unsafe_allow_html=True)

    st.title("🌾 FigHarvest")
    st.caption("Harvest material-science paper figures into KMDS + a local "
               "DuckDB, unify units to SI via Pint, and overlay on the "
               "public [Starrydata](https://github.com/starrydata) corpus.")

    # (The upstream weights-update banner lived here; it was tied to the
    # Models tab that was removed. Local ML weights are optional now — the
    # wpd-auto backend path doesn't need them — so no banner is required.)

    config = _render_sidebar()
    infer_module, chartdete_module = _load_models(config)

    _render_scopus_harvest_queue()

    (tab_vlm, tab_paper, tab_browser) = st.tabs([
        "✨ Claude + KMDS",
        "📄 Paper → wpd-auto",
        "📊 Data Browser",
    ])
    with tab_vlm:
        vlm_kmds_tab()
    with tab_paper:
        paper_to_wpda_tab(config)
    with tab_browser:
        data_browser_tab()


if __name__ == "__main__":
    # Multi-page navigation (overrides auto-discovery of pages/).
    # Lets us control the sidebar order explicitly — Scopus Filter sits
    # above FigHarvest per the design — and skip the emoji icons that
    # the filename-based auto-discovery would otherwise show.
    #
    # The two Page objects are also stashed in st.session_state so
    # sub-pages can do `st.switch_page(st.session_state["_nav_harvest"])`
    # — the file-path form of switch_page doesn't work when the target
    # page is defined from a callable (as FigHarvest/main is here).
    _scopus_page = st.Page(
        "pages/Scopus_Filter.py",
        title="Scopus Filter",
        url_path="scopus-filter",
    )
    _harvest_page = st.Page(
        main,
        title="FigHarvest",
        default=True,
        url_path="figharvest",
    )
    _history_page = st.Page(
        "pages/My_History.py",
        title="My History",
        url_path="my-history",
    )
    st.session_state["_nav_scopus"] = _scopus_page
    st.session_state["_nav_harvest"] = _harvest_page
    st.session_state["_nav_history"] = _history_page
    _pg = st.navigation([_scopus_page, _harvest_page, _history_page])
    _pg.run()
