"""Online planar LiDAR SLAM in the first scan's frame. No odometry or TF input."""

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree


CELL = 0.04  # metres
MIN_POINTS = 40


def _level(xyz, d2):
    """Estimate roll and pitch from a near-horizontal floor, if visible."""
    floor = xyz[(d2 < 64) & (xyz[:, 2] < -0.45) & (xyz[:, 2] > -2.5)]
    if len(floor) < 120:
        return xyz
    # Bounded, deterministic RANSAC followed by a least-squares refinement.
    rng = np.random.default_rng(42)
    p = floor[rng.choice(len(floor), min(1800, len(floor)), replace=False)].astype(float)
    a, b, c = p[rng.integers(len(p), size=(3, 64))]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    n *= np.sign(n[:, 2:3])
    offset = np.sum(a * n, axis=1)
    ok = (n[:, 2] > 0.94) & (offset < -0.45)
    if not ok.any():
        return xyz
    dist = np.einsum("ij,kj->ik", n[ok], p) - offset[ok, None]
    mask = np.abs(dist) < 0.04
    support = p[mask[mask.sum(axis=1).argmax()]]
    if len(support) < max(80, len(p) * 0.2):
        return xyz
    if np.linalg.eigvalsh(np.cov(support[:, :2].T))[0] < 0.09:
        return xyz
    X = np.column_stack((support[:, :2], np.ones(len(support))))
    u, v, _ = np.linalg.lstsq(X, support[:, 2], rcond=None)[0]
    normal = np.array([-u, -v, 1.0])
    normal /= np.linalg.norm(normal)
    # Minimal rotation carrying the floor normal onto +Z.
    nx, ny, nz = normal
    z = np.einsum("ij,j->i", xyz, normal)
    xy = xyz[:, :2] - (xyz[:, 2] + z)[:, None] * np.array([nx, ny]) / (1 + nz)
    return np.column_stack((xy, z))


def _cells(xy):
    ix, iy = np.floor(xy / CELL).astype(np.int64).T
    return (ix << 32) + iy


def _scan(points):
    xyz = np.asarray(points)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("expected a point cloud of shape (N, 3)")
    # Keep a bounded sample without repeatedly selecting the same laser rings.
    if len(xyz) > 90000:
        xyz = xyz[np.linspace(0, len(xyz) - 1, 90000, dtype=np.intp)]
    xyz = xyz[np.isfinite(xyz).all(axis=1)].astype(np.float64, copy=False)
    d2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
    keep = (d2 > 0.60**2) & (d2 < 18.0**2) & (np.abs(xyz[:, 2]) < 3.0)
    xyz = _level(xyz[keep], d2[keep])
    # Exclude the floor, ceiling and most of the aircraft. Take the nearest
    # return in each azimuth sector, keeping its actual XY coordinates.
    xy = xyz[(xyz[:, 2] > -0.65) & (xyz[:, 2] < 1.25), :2]
    if len(xy) < MIN_POINTS:
        return xy
    bins = np.floor(np.arctan2(xy[:, 1], xy[:, 0]) * (720 / math.pi)).astype(int) % 1440
    d2 = (xy * xy).sum(axis=1)
    nearest = np.full(1440, np.inf)
    np.minimum.at(nearest, bins, d2)
    xy = xy[d2 == nearest[bins]]
    return xy[np.unique(_cells(xy), return_index=True)[1]]


def _rotated(scan, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return scan @ np.array([[c, s], [-s, c]])


class _LocalMap:
    """Nearest-neighbour index with PCA surface normals for point-to-line ICP."""

    def __init__(self, points):
        self.points = points
        self.tree = cKDTree(points)
        _, idx = self.tree.query(points, k=7)
        neighbours = points[idx]
        centred = neighbours - neighbours.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", centred, centred)
        dx = cov[:, 0, 0] - cov[:, 1, 1]
        dy = 2 * cov[:, 0, 1]
        angle = 0.5 * np.arctan2(dy, dx)
        self.normals = np.column_stack((-np.sin(angle), np.cos(angle)))
        self.linear = np.hypot(dx, dy) > 0.60 * (cov[:, 0, 0] + cov[:, 1, 1])

    def match(self, scan, seed):
        pose = np.array(seed, dtype=float)
        for iteration in range(15):
            rotated = _rotated(scan, pose[2])
            world = rotated + pose[:2]
            dist, idx = self.tree.query(world)
            gate = 0.72 if iteration < 4 else 0.32 if iteration < 8 else 0.16
            keep = (dist < gate) & self.linear[idx]
            if keep.sum() < max(24, len(scan) * 0.25):
                return None
            normal = self.normals[idx[keep]]
            delta = self.points[idx[keep]] - world[keep]
            residual = (normal * delta).sum(axis=1)
            nx, ny = normal.T
            x, y = rotated[keep].T
            J = np.column_stack((nx, ny, x * ny - y * nx))
            # Cauchy weights suppress occlusions and moving objects.
            scale = max(0.025, 1.5 * np.median(np.abs(residual)))
            weight = 1 / (1 + (residual / scale) ** 2)
            weighted = J.T * weight
            H = weighted @ J
            # Reject underconstrained geometry, e.g. one uninterrupted wall.
            norm = np.sqrt(np.maximum(np.diag(H), 1e-9))
            if np.linalg.eigvalsh(H / np.outer(norm, norm))[0] < 0.01:
                return None
            step = np.linalg.solve(H, weighted @ residual)
            pose += np.clip(step, (-0.45, -0.45, -0.14), (0.45, 0.45, 0.14))
            if max(abs(step[0]), abs(step[1]), abs(step[2]) * 4) < 0.0002:
                break

        world = _rotated(scan, pose[2]) + pose[:2]
        dist, idx = self.tree.query(world)
        residual = ((self.points[idx] - world) * self.normals[idx]).sum(axis=1)
        inliers = (dist < 0.15) & (np.abs(residual) < 0.08) & self.linear[idx]
        overlap = float(inliers.mean())
        if overlap < 0.45:
            return None
        rmse = float(np.sqrt(np.mean(residual[inliers] ** 2)))
        return pose, overlap, rmse

    def coarse_seed(self, scan, previous):
        """Correlate against a distance field to recover after missed scans."""
        step = 0.075
        radius = 280
        size = 2 * radius + 1
        grid = np.ones((size, size), np.uint8)
        xy = np.rint((self.points - previous[:2]) / step).astype(int) + radius
        xy = xy[((xy >= 0) & (xy < size)).all(axis=1)]
        grid[xy[:, 1], xy[:, 0]] = 0
        distance = cv2.distanceTransform(grid, cv2.DIST_L2, 3)
        field = np.exp(-0.5 * (distance / 1.6) ** 2).ravel()
        offsets = np.mgrid[-16:17, -16:17].reshape(2, -1).T
        shifts = offsets[:, 0] + size * offsets[:, 1]
        best, seed = -1, previous
        subset = scan[::max(1, len(scan) // 250)]
        for angle in np.arange(-5, 6) * 0.035:
            rot = _rotated(subset, previous[2] + angle)
            x, y = (np.rint(rot / step).astype(int) + radius).T
            score = field[(x + size * y)[None, :] + shifts[:, None]].mean(axis=1)
            i = score.argmax()
            if score[i] > best:
                best = score[i]
                seed = previous + np.array([*(offsets[i] * step), angle])
        return seed


class LaserSLAM:
    """Register XYZ scans in metres. Trajectory contains (x, y, yaw in radians)."""

    def __init__(self):
        self.trajectory = []
        self._cells = {}
        self._local = None
        self._anchor = None
        self._seen = 0
        self._errors = []
        self._overlap = []
        self.last_error = None

    def update(self, xyz):
        """Return False without changing the map or path if registration fails."""
        self._seen += 1
        self.last_error = None
        scan = _scan(xyz)
        if len(scan) < MIN_POINTS:
            self.last_error = f"insufficient planar returns ({len(scan)})"
            return False

        if not self.trajectory:
            pose = np.zeros(3)
        else:
            previous = np.array(self.trajectory[-1])
            fit = self._local.match(scan, previous)
            if fit is None or fit[1] < 0.6:
                retry = self._local.match(scan, self._local.coarse_seed(scan, previous))
                if retry is not None and (fit is None or retry[1] > fit[1]):
                    fit = retry
            if fit is None:
                self.last_error = "weak overlap or underconstrained scan geometry"
                return False
            pose, overlap, rmse = fit
            if np.linalg.norm(pose[:2] - previous[:2]) > 1.6 or abs(pose[2] - previous[2]) > 0.4:
                self.last_error = "implausible motion between scans"
                return False
            self._errors.append(rmse)
            self._overlap.append(overlap)

        self.trajectory.append(tuple(map(float, pose)))
        world = _rotated(scan, pose[2]) + pose[:2]
        for key, (x, y) in zip(_cells(world), world):
            sx, sy, count = self._cells.get(key, (0.0, 0.0, 0))
            self._cells[key] = (sx + x, sy + y, count + 1)
        # Keyframes keep the reference stable during hover. Reuse previously
        # mapped geometry when returning to an earlier part of the route.
        if self._anchor is None or np.linalg.norm(self._anchor[:2] - pose[:2]) > 0.22 or abs(
            self._anchor[2] - pose[2]
        ) > 0.09:
            points, hits = self._points()
            nearby = np.linalg.norm(points - pose[:2], axis=1) < 18
            stable = nearby & (hits >= 2)
            self._local = _LocalMap(points[stable if stable.sum() >= len(scan) * 0.65 else nearby])
            self._anchor = pose
        return True

    def _points(self):
        sums = np.array(list(self._cells.values()), dtype=float)
        return sums[:, :2] / sums[:, 2:3], sums[:, 2]

    def metrics(self):
        path = np.asarray(self.trajectory, dtype=float).reshape(-1, 3)
        length = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()
        return {
            "method": "2D point-to-line ICP against a local map",
            "frames_seen": self._seen,
            "accepted_frames": len(self.trajectory),
            "rejected_frames": self._seen - len(self.trajectory),
            "path_length_m": float(length),
            "last_pose": list(self.trajectory[-1]) if self.trajectory else None,
            "last_error": self.last_error,
            "map_cells": len(self._cells),
            "cell_size_m": CELL,
            "mean_rmse_m": float(np.mean(self._errors)) if self._errors else None,
            "mean_overlap": float(np.mean(self._overlap)) if self._overlap else None,
        }

    def render(self):
        """Return the map and an enlarged trajectory as a BGR uint8 array."""
        path = np.asarray(self.trajectory, dtype=float).reshape(-1, 3)
        points, hits = self._points() if self._cells else (np.empty((0, 2)), np.empty(0))
        return _render(points, hits, path, self.metrics())


def _render(points, hits, path, metrics):
    # Render in BGR. The route has its own metric grid so a short flight
    # remains legible inside a room tens of metres across.
    image = np.full((680, 960, 3), (249, 247, 244), dtype=np.uint8)
    ink, muted, white = (65, 46, 21), (133, 111, 88), (255, 255, 255)
    dark, mint, orange = (60, 42, 18), (206, 225, 85), (53, 95, 242)
    blue = (217, 101, 38)
    aa = cv2.LINE_AA

    def text(label, x, y, scale=0.62, color=ink, width=1, right=False):
        font = cv2.FONT_HERSHEY_SIMPLEX
        if right:
            x -= cv2.getTextSize(label, font, scale, width)[0][0]
        cv2.putText(image, label, (x, y), font, scale, color, width, aa)

    def line(a, b, color, width=1):
        cv2.line(image, a, b, color, width, aa)

    def draw_panel(rect, bounds, detail):
        left, top, right, bottom = rect
        bg = white if detail else dark
        fg = ink if detail else white
        grid = (242, 236, 228) if detail else (78, 59, 34)
        cv2.rectangle(image, (left, top), (right, bottom), bg, -1)
        centre = (bounds.max(axis=0) + bounds.min(axis=0)) / 2
        size = np.maximum(np.ptp(bounds, axis=0), 0.8)
        scale = min((right - left - 68) / size[0], (bottom - top - 108) / size[1])
        mid = np.array([(left + right) / 2, (top + bottom) / 2])
        factor = np.array([scale, -scale])

        def project(xy):
            return np.rint(mid + (xy - centre) * factor).astype(np.int32)

        step = 10 ** math.floor(math.log10(80 / scale))
        if step * scale < 24:
            step *= 5
        elif step * scale < 48:
            step *= 2
        origin = project(np.zeros(2))
        for axis, start, end in ((0, left, right), (1, top, bottom)):
            spacing = scale * step
            pos = start + (origin[axis] - start) % spacing
            while pos < end:
                i = int(round(pos))
                if axis == 0:
                    line((i, top), (i, bottom), grid)
                else:
                    line((left, i), (right, i), grid)
                pos += spacing

        if not detail:
            # Show repeated hits more strongly, preserving sparse observations.
            pixels = project(points)
            repeated = hits >= 2
            for mask, color in ((~repeated, (141, 140, 59)), (repeated, mint)):
                for x, y in pixels[mask]:
                    cv2.circle(image, (int(x), int(y)), 2, color, -1, aa)

        track = project(path[:, :2])
        if len(track) > 1:
            cv2.polylines(image, [track], False, bg, 10 if detail else 6, aa)
            cv2.polylines(image, [track], False, orange, 5 if detail else 3, aa)
        start, end = tuple(track[0]), tuple(track[-1])
        # Keep a blue ring visible when the route finishes at its start.
        cv2.circle(image, start, 11 if detail else 8, white, -1, aa)
        cv2.circle(image, start, 9 if detail else 6, blue, -1, aa)
        cv2.circle(image, end, 6 if detail else 4, white, -1, aa)
        cv2.circle(image, end, 4 if detail else 3, orange, -1, aa)
        if detail:
            yaw = path[-1, 2]
            tip = tuple(np.rint(track[-1] + 26 * np.array([math.cos(yaw), -math.sin(yaw)])).astype(int))
            cv2.arrowedLine(image, end, tip, orange, 3, aa, tipLength=0.4)

        x, y = left + 18, bottom - 20
        x2 = x + round(scale * step)
        line((x, y), (x2, y), fg, 3)
        for i in (x, x2):
            line((i, y - 6), (i, y + 2), fg, 2)
        text(f"{step:g} m", x2 + 10, y + 5, 0.58, fg, 2)
        if not detail:
            text("LOCAL MAP", left + 17, top + 31, 0.60, white, 2)
            text("+X right    +Y up", right - 17, bottom - 15, 0.54, white, right=True)

    text("LiDAR SLAM", 23, 51, 1.10, ink, 3)
    text("2D scan matching", 264, 50, 0.69, muted)
    cv2.circle(image, (607, 42), 7, blue, -1, aa)
    text("Start", 624, 49, 0.65, ink, 2)
    cv2.arrowedLine(image, (725, 42), (752, 42), orange, 3, aa, tipLength=0.38)
    text("End / heading", 765, 49, 0.65, ink, 2)
    if not len(path):
        text("No accepted scans", 300, 355, 1.0, muted, 2)
        return image

    draw_panel((22, 80, 572, 657), np.vstack((points, path[:, :2])), False)
    draw_panel((594, 80, 938, 383), path[:, :2], True)
    text("FLIGHT PATH", 611, 111, 0.6, muted, 2)
    cv2.rectangle(image, (594, 402), (938, 657), white, -1)
    rmse = metrics["mean_rmse_m"]
    entries = [
        ("Travel", f'{metrics["path_length_m"]:.2f} m'),
        ("Scans used", f'{len(path)} / {metrics["frames_seen"]}'),
        ("ICP RMS", f"{1000 * rmse:.1f} mm" if rmse is not None else "--"),
        ("Grid size", f"{100 * CELL:.0f} cm"),
    ]
    for i, (label, value) in enumerate(entries):
        y = 442 + 63 * i
        if i:
            line((610, y - 39), (921, y - 39), (241, 237, 232))
        text(label, 610, y, 0.65, muted)
        text(value, 921, y, 0.76, ink, 2, right=True)
    return image
