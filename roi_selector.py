"""
roi_selector.py  —  Polygon ROI / Restricted Zone Selector
============================================================
Standalone module. main.py imports this only when --roi flag is passed.
To exclude: simply don't pass --roi. No changes needed in main.py.

Usage from main.py:
    python main.py --source video.mp4 --roi

Controls (in the ROI window):
    Left-click   : Add polygon point
    Right-click  : Undo last point
    ENTER        : Confirm polygon (needs ≥ 3 points)
    R            : Reset / clear all points
    ESC          : Skip ROI (ROI disabled for this run)
"""

import cv2
import numpy as np


class ROISelector:
    def __init__(self):
        self.polygon  = []   # list of (x, y) tuples
        self.enabled  = False
        self._bg      = None  # frozen copy of first frame for preview redraws

    # ─── PUBLIC: call once before inference loop ───────────────────────────

    def select(self, frame):
        """
        Open an interactive window on `frame`.
        Blocks until the user confirms or skips.
        Sets self.enabled = True if a valid polygon was drawn.
        """
        self._bg = frame.copy()
        WIN = "ROI Selector  |  Left-click: add pt  |  Right-click: undo  |  ENTER: confirm  |  R: reset  |  ESC: skip"

        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, min(frame.shape[1], 1280), min(frame.shape[0], 720))

        def _mouse(event, x, y, flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.polygon.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and self.polygon:
                self.polygon.pop()
            self._refresh(WIN)

        cv2.setMouseCallback(WIN, _mouse)
        self._refresh(WIN)

        while True:
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 10):           # ENTER / Return
                if len(self.polygon) >= 3:
                    self.enabled = True
                    print(f"[ROI] ✓ Polygon confirmed — {len(self.polygon)} vertices.")
                    break
                else:
                    print("[ROI] ✗ Need at least 3 points to form a polygon.")

            elif key in (ord('r'), ord('R')):
                self.polygon = []
                self._refresh(WIN)
                print("[ROI] Reset — draw again.")

            elif key == 27:               # ESC
                self.enabled = False
                self.polygon = []
                print("[ROI] Skipped — ROI gate disabled for this run.")
                break

        cv2.destroyWindow(WIN)

    # ─── PUBLIC: per-frame calls ───────────────────────────────────────────

    def is_inside(self, cx: float, cy: float) -> bool:
        """Return True if point (cx, cy) lies inside the polygon."""
        if not self.enabled or len(self.polygon) < 3:
            return False
        pts    = np.array(self.polygon, dtype=np.int32)
        result = cv2.pointPolygonTest(pts, (float(cx), float(cy)), False)
        return result >= 0   # 0 = on edge, +1 = inside

    def draw_overlay(self, frame):
        """
        Draw the restricted zone on `frame` (in-place).
        Red semi-transparent fill + red border + "RESTRICTED ZONE" label.
        Call this every frame before drawing bounding boxes so the boxes
        appear on top.
        """
        if not self.enabled or len(self.polygon) < 3:
            return
        pts     = np.array(self.polygon, dtype=np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], (0, 0, 180))          # dark-red fill
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
        cv2.polylines(frame, [pts], isClosed=True,
                      color=(0, 0, 255), thickness=2)
        # Label above the polygon's topmost point
        top_y = max(pts[:, 1].min() - 12, 16)
        cv2.putText(frame, "RESTRICTED ZONE",
                    (pts[:, 0].min(), top_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    # ─── INTERNAL ─────────────────────────────────────────────────────────

    def _refresh(self, win_name: str):
        """Redraw the preview frame with current polygon state."""
        disp = self._bg.copy()

        # Draw instruction bar at top
        cv2.rectangle(disp, (0, 0), (disp.shape[1], 32), (30, 30, 30), -1)
        cv2.putText(disp,
                    "Left-click: add  |  Right-click: undo  |  ENTER: confirm  |  R: reset  |  ESC: skip",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

        if not self.polygon:
            cv2.imshow(win_name, disp)
            return

        pts = np.array(self.polygon, dtype=np.int32)

        # Semi-transparent fill once we have ≥ 3 points
        if len(self.polygon) >= 3:
            overlay = disp.copy()
            cv2.fillPoly(overlay, [pts], (0, 255, 255))
            cv2.addWeighted(overlay, 0.25, disp, 0.75, 0, disp)
            cv2.polylines(disp, [pts], isClosed=True,
                          color=(0, 255, 255), thickness=2)
        else:
            cv2.polylines(disp, [pts], isClosed=False,
                          color=(0, 255, 255), thickness=2)

        # Draw each vertex as a circle with index label
        for idx, pt in enumerate(self.polygon):
            cv2.circle(disp, pt, 6, (0, 200, 255), -1)
            cv2.putText(disp, str(idx + 1), (pt[0] + 8, pt[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Point count
        status = (f"Points: {len(self.polygon)}   "
                  f"{'— ENTER to confirm' if len(self.polygon) >= 3 else '— need ' + str(3 - len(self.polygon)) + ' more'}")
        cv2.putText(disp, status, (8, disp.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 1)

        cv2.imshow(win_name, disp)
