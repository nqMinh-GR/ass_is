"""
pipeline.py — Football Detection Pipeline (YOLOv8 + Supervision)

Chứa toàn bộ logic từ phần 6 của notebook:
  - Helper functions & classes (resolve_goalkeepers, BallPossessionTracker, HUD, Voronoi)
  - process_video()  → xử lý file video, trả về output path + possession summary
  - process_frame()  → xử lý 1 frame đơn, trả về annotated frame (numpy array)

Models được truyền vào từ ngoài (đã load sẵn trong Colab session),
không load lại bên trong file này.
"""

from __future__ import annotations

import os
import cv2
import numpy as np
from collections import deque
from typing import Optional

import supervision as sv
from sports.configs.soccer import SoccerPitchConfiguration
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch, draw_pitch_voronoi_diagram


# ══════════════════════════════════════════════════════════════════════════════
# Class IDs (khớp với model football-players-detection)
# ══════════════════════════════════════════════════════════════════════════════
BALL_ID       = 0
GOALKEEPER_ID = 1
PLAYER_ID     = 2
REFEREE_ID    = 3

CONFIG = SoccerPitchConfiguration()


# ══════════════════════════════════════════════════════════════════════════════
# 1. Helper functions
# ══════════════════════════════════════════════════════════════════════════════

def resolve_goalkeepers_team_id(
    players: sv.Detections,
    goalkeepers: sv.Detections,
) -> np.ndarray:
    """Assigns each goalkeeper to the nearest team centroid."""
    goalkeepers_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    players_xy     = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    team_0_centroid = players_xy[players.class_id == 0].mean(axis=0)
    team_1_centroid = players_xy[players.class_id == 1].mean(axis=0)
    return np.array([
        0 if np.linalg.norm(gk - team_0_centroid) < np.linalg.norm(gk - team_1_centroid) else 1
        for gk in goalkeepers_xy
    ])


def project_points(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Projects 2D image points onto pitch plane using homography H."""
    if len(points) == 0:
        return np.empty((0, 2))
    return cv2.perspectiveTransform(
        points.reshape(-1, 1, 2).astype(np.float32), H
    ).reshape(-1, 2)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Ball Possession Tracker
# ══════════════════════════════════════════════════════════════════════════════

class BallPossessionTracker:
    """
    Tracks ball possession time per team based on pitch-plane proximity.

    Args:
        proximity_threshold: Max pitch distance to award possession (default 250).
        fps: Video frame rate, used to convert frames → seconds.
    """

    def __init__(self, proximity_threshold: float = 250.0, fps: float = 25.0):
        self.proximity_threshold = proximity_threshold
        self.fps = fps
        self._frames: dict[int, int] = {0: 0, 1: 0}
        self._current: Optional[int] = None

    def update(
        self,
        pitch_ball: np.ndarray,
        pitch_players: np.ndarray,
        player_team_ids: np.ndarray,
    ) -> Optional[int]:
        if len(pitch_ball) == 0 or len(pitch_players) == 0:
            self._current = None
            return None
        ball_pos  = pitch_ball[0]
        distances = np.linalg.norm(pitch_players - ball_pos, axis=1)
        min_idx   = np.argmin(distances)
        if distances[min_idx] <= self.proximity_threshold:
            team = int(player_team_ids[min_idx])
            self._frames[team] += 1
            self._current = team
        else:
            self._current = None
        return self._current

    @property
    def current_team(self) -> Optional[int]:
        return self._current

    def seconds(self, team: int) -> float:
        return self._frames[team] / self.fps

    def total_seconds(self) -> float:
        return sum(self._frames.values()) / self.fps

    def percentage(self, team: int) -> float:
        total = sum(self._frames.values())
        return (self._frames[team] / total * 100) if total > 0 else 0.0

    def reset(self):
        self._frames = {0: 0, 1: 0}
        self._current = None

    def summary(self) -> dict:
        return {
            0: {"seconds": self.seconds(0), "percent": self.percentage(0)},
            1: {"seconds": self.seconds(1), "percent": self.percentage(1)},
        }


# ══════════════════════════════════════════════════════════════════════════════
# 3. Possession HUD overlay
# ══════════════════════════════════════════════════════════════════════════════

def draw_possession_hud(
    frame: np.ndarray,
    possession_tracker: BallPossessionTracker,
    team_colors_hex: dict = {0: "#00BFFF", 1: "#FF1493"},
    team_names: dict      = {0: "Team A",  1: "Team B"},
    position: tuple       = (20, 60),
    bar_width: int        = 400,
    bar_height: int       = 28,
) -> np.ndarray:
    """Draws a possession split-bar HUD onto the video frame."""

    def hex_to_bgr(h):
        h = h.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (b, g, r)

    frame = frame.copy()
    x, y  = position
    pct0  = possession_tracker.percentage(0) / 100
    c0, c1 = hex_to_bgr(team_colors_hex[0]), hex_to_bgr(team_colors_hex[1])

    # Background
    cv2.rectangle(frame, (x - 4, y - 30), (x + bar_width + 4, y + bar_height + 8), (30, 30, 30), -1)

    # Split bar
    split = int(bar_width * pct0)
    cv2.rectangle(frame, (x, y),         (x + split,      y + bar_height), c0, -1)
    cv2.rectangle(frame, (x + split, y), (x + bar_width,  y + bar_height), c1, -1)
    cv2.rectangle(frame, (x, y),         (x + bar_width,  y + bar_height), (255, 255, 255), 1)

    # Highlight active possessor
    current = possession_tracker.current_team
    if current == 0:
        cv2.rectangle(frame, (x, y), (x + split, y + bar_height), (255, 255, 255), 2)
    elif current == 1:
        cv2.rectangle(frame, (x + split, y), (x + bar_width, y + bar_height), (255, 255, 255), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    label0 = f"{team_names[0]}  {possession_tracker.percentage(0):.1f}%  ({possession_tracker.seconds(0):.0f}s)"
    label1 = f"{team_names[1]}  {possession_tracker.percentage(1):.1f}%  ({possession_tracker.seconds(1):.0f}s)"
    cv2.putText(frame, label0, (x, y - 8), font, 0.55, c0, 2)
    tw = cv2.getTextSize(label1, font, 0.55, 2)[0][0]
    cv2.putText(frame, label1, (x + bar_width - tw, y - 8), font, 0.55, c1, 2)

    return frame


# ══════════════════════════════════════════════════════════════════════════════
# 4. Voronoi with smooth blend
# ══════════════════════════════════════════════════════════════════════════════

def draw_pitch_voronoi_diagram_blend(
    config: SoccerPitchConfiguration,
    team_1_xy: np.ndarray,
    team_2_xy: np.ndarray,
    team_1_color: sv.Color = sv.Color.RED,
    team_2_color: sv.Color = sv.Color.WHITE,
    opacity: float         = 0.5,
    padding: int           = 50,
    scale: float           = 0.1,
    pitch: Optional[np.ndarray] = None,
    steepness: float       = 15.0,
) -> np.ndarray:
    """Draws a smooth-blend Voronoi control diagram on the soccer pitch."""
    if pitch is None:
        pitch = draw_pitch(config=config, padding=padding, scale=scale)

    scaled_w = int(config.width  * scale)
    scaled_l = int(config.length * scale)
    voronoi  = np.zeros_like(pitch, dtype=np.uint8)
    c1 = np.array(team_1_color.as_bgr(), dtype=np.uint8)
    c2 = np.array(team_2_color.as_bgr(), dtype=np.uint8)

    yy, xx = np.indices((scaled_w + 2 * padding, scaled_l + 2 * padding))
    yy -= padding; xx -= padding

    def calc_dist(xy):
        return np.sqrt(
            (xy[:, 0][:, None, None] * scale - xx) ** 2 +
            (xy[:, 1][:, None, None] * scale - yy) ** 2
        )

    d1 = np.min(calc_dist(team_1_xy), axis=0)
    d2 = np.min(calc_dist(team_2_xy), axis=0)
    ratio = d2 / np.clip(d1 + d2, 1e-5, None)
    blend = np.tanh((ratio - 0.5) * steepness) * 0.5 + 0.5

    for ch in range(3):
        voronoi[:, :, ch] = (blend * c1[ch] + (1 - blend) * c2[ch]).astype(np.uint8)

    return cv2.addWeighted(voronoi, opacity, pitch, 1 - opacity, 0)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Single-frame processor (dùng cho Streamlit preview)
# ══════════════════════════════════════════════════════════════════════════════

def process_frame(
    frame: np.ndarray,
    player_model,
    field_model,
    team_classifier,
    tracker: sv.ByteTrack,
    possession_tracker: BallPossessionTracker,
    H_buffer: deque,
    params: dict,
    team_colors_hex: dict = {0: "#00BFFF", 1: "#FF1493"},
    team_names: dict      = {0: "Team A",   1: "Team B"},
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Xử lý 1 frame: detect → track → team classify → homography → possession → annotate.

    Returns:
        annotated_frame : frame BGR đã được vẽ ellipse, label, HUD
        radar           : mini-map BGR (hoặc None nếu homography thất bại)
    """
    CONF_DETECT   = float(params.get("CONF_DETECT",   0.3))
    NMS_THRESHOLD = float(params.get("NMS_THRESHOLD", 0.5))
    BALL_PAD_PX   = int(params.get("BALL_PAD_PX",     10))
    CONF_THRESHOLD   = float(params.get("CONF_THRESHOLD",   0.5))
    RANSAC_THRESHOLD = float(params.get("RANSAC_THRESHOLD", 5.0))

    # ── STEP 1: Detection ────────────────────────────────────────────────────
    result     = player_model.infer(frame, confidence=CONF_DETECT)[0]
    detections = sv.Detections.from_inference(result)

    ball   = detections[detections.class_id == BALL_ID]
    ball.xyxy = sv.pad_boxes(ball.xyxy, px=BALL_PAD_PX)

    others = detections[detections.class_id != BALL_ID]
    others = others.with_nms(NMS_THRESHOLD, class_agnostic=True)
    others = tracker.update_with_detections(others)

    goalkeepers = others[others.class_id == GOALKEEPER_ID]
    players     = others[others.class_id == PLAYER_ID]
    referees    = others[others.class_id == REFEREE_ID]

    # ── STEP 2: Team Classification ──────────────────────────────────────────
    if len(players) > 0:
        crops = [sv.crop_image(frame, xyxy) for xyxy in players.xyxy]
        players.class_id = team_classifier.predict(crops)

    if len(goalkeepers) > 0 and len(players) > 0:
        goalkeepers.class_id = resolve_goalkeepers_team_id(players, goalkeepers)

    if len(referees) > 0:
        referees.class_id = np.full(len(referees), 2, dtype=int)  # class 2 → gold colour

    all_det = sv.Detections.merge([players, goalkeepers, referees])
    all_det.class_id = all_det.class_id.astype(int)

    # ── STEP 3: Annotate frame ───────────────────────────────────────────────
    ellipse_ann = sv.EllipseAnnotator(
        color=sv.ColorPalette.from_hex(["#00BFFF", "#FF1493", "#FFD700"]), thickness=2)
    label_ann = sv.LabelAnnotator(
        color=sv.ColorPalette.from_hex(["#00BFFF", "#FF1493", "#FFD700"]),
        text_color=sv.Color.BLACK, text_position=sv.Position.BOTTOM_CENTER)
    triangle_ann = sv.TriangleAnnotator(
        color=sv.Color.from_hex("#FFD700"), base=25, height=21, outline_thickness=1)

    labels    = [f"#{tid}" for tid in all_det.tracker_id]
    annotated = frame.copy()
    annotated = ellipse_ann.annotate(annotated, all_det)
    annotated = label_ann.annotate(annotated, all_det, labels)
    annotated = triangle_ann.annotate(annotated, ball)

    # ── STEP 4: Field Keypoints & Homography ─────────────────────────────────
    radar = None
    kp_result = field_model.infer(frame, confidence=CONF_DETECT)[0]
    keypoints  = sv.KeyPoints.from_inference(kp_result)

    min_len   = min(len(keypoints.xy[0]), len(CONFIG.vertices))
    frame_pts = keypoints.xy[0][:min_len]
    conf      = keypoints.confidence[0][:min_len]
    pitch_pts = np.array(CONFIG.vertices)[:min_len]

    valid_mask = conf > CONF_THRESHOLD
    frame_pts  = frame_pts[valid_mask]
    pitch_pts  = pitch_pts[valid_mask]

    if len(frame_pts) >= 4:
        H, _ = cv2.findHomography(
            frame_pts.astype(np.float32),
            pitch_pts.astype(np.float32),
            cv2.RANSAC, RANSAC_THRESHOLD,
        )
        if H is not None:
            H_buffer.append(H)
            H_smooth = np.mean(np.array(H_buffer), axis=0)

            # ── STEP 5: Project onto pitch ───────────────────────────────────
            pitch_ball    = project_points(ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER), H_smooth)
            pitch_players = project_points(players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER), H_smooth)
            pitch_gk      = project_points(goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER), H_smooth)
            pitch_refs    = project_points(referees.get_anchors_coordinates(sv.Position.BOTTOM_CENTER), H_smooth)

            all_pitch_p = np.concatenate([pitch_players, pitch_gk]) if len(pitch_gk) else pitch_players
            all_team_id = np.concatenate([
                players.class_id,
                goalkeepers.class_id if len(goalkeepers) else np.array([], dtype=int),
            ])

            # ── STEP 6: Possession update ────────────────────────────────────
            possession_tracker.update(pitch_ball, all_pitch_p, all_team_id)

            # ── STEP 7: Mini-map radar ───────────────────────────────────────
            radar = draw_pitch(CONFIG)
            radar = draw_points_on_pitch(
                CONFIG, pitch_ball,
                face_color=sv.Color.WHITE, edge_color=sv.Color.BLACK, radius=8, pitch=radar)
            radar = draw_points_on_pitch(
                CONFIG, pitch_players[players.class_id == 0] if len(players) else np.empty((0,2)),
                face_color=sv.Color.from_hex("00BFFF"), edge_color=sv.Color.BLACK, radius=14, pitch=radar)
            radar = draw_points_on_pitch(
                CONFIG, pitch_players[players.class_id == 1] if len(players) else np.empty((0,2)),
                face_color=sv.Color.from_hex("FF1493"), edge_color=sv.Color.BLACK, radius=14, pitch=radar)
            radar = draw_pitch_voronoi_diagram(
                config=CONFIG,
                team_1_xy=pitch_players[players.class_id == 0] if len(players) else np.empty((0,2)),
                team_2_xy=pitch_players[players.class_id == 1] if len(players) else np.empty((0,2)),
                team_1_color=sv.Color.from_hex("00BFFF"),
                team_2_color=sv.Color.from_hex("FF1493"),
                pitch=radar,
            )

            # Embed mini-map top-left
            h, w, _ = annotated.shape
            radar_resized = cv2.resize(radar, (w // 3, h // 3))
            annotated[0:radar_resized.shape[0], 0:radar_resized.shape[1]] = radar_resized

    # ── STEP 8: Possession HUD ───────────────────────────────────────────────
    annotated = draw_possession_hud(
        annotated, possession_tracker,
        team_colors_hex=team_colors_hex,
        team_names=team_names,
        position=(20, 60), bar_width=400,
    )

    return annotated, radar


# ══════════════════════════════════════════════════════════════════════════════
# 6. Full video processor
# ══════════════════════════════════════════════════════════════════════════════

def process_video(
    source_path: str,
    target_path: str,
    player_model,
    field_model,
    team_classifier,
    params: dict,
    team_colors_hex: dict = {0: "#00BFFF", 1: "#FF1493"},
    team_names: dict      = {0: "Team A",   1: "Team B"},
    progress_callback=None,
) -> dict:
    """
    Xử lý toàn bộ video, ghi output ra target_path.

    Args:
        source_path:       Đường dẫn video đầu vào.
        target_path:       Đường dẫn video đầu ra.
        player_model:      Model detect cầu thủ/bóng (đã load).
        field_model:       Model detect keypoint sân (đã load).
        team_classifier:   TeamClassifier (đã fit).
        params:            Dict hyperparams từ DB (hoặc truyền thẳng).
        team_colors_hex:   Màu hex mỗi team.
        team_names:        Tên hiển thị mỗi team.
        progress_callback: Hàm nhận (frame_idx, total_frames) để update UI.

    Returns:
        Dict possession summary từ BallPossessionTracker.summary()
    """
    HOMOGRAPHY_HISTORY = int(params.get("HOMOGRAPHY_HISTORY", 5))

    video_info  = sv.VideoInfo.from_video_path(source_path)
    tracker     = sv.ByteTrack()
    possession  = BallPossessionTracker(
        proximity_threshold=float(params.get("POSSESSION_THRESHOLD", 250.0)),
        fps=video_info.fps,
    )
    H_buffer = deque(maxlen=HOMOGRAPHY_HISTORY)

    frame_gen = sv.get_video_frames_generator(source_path)

    with sv.VideoSink(target_path, video_info=video_info) as sink:
        for idx, frame in enumerate(frame_gen):
            annotated, _ = process_frame(
                frame, player_model, field_model,
                team_classifier, tracker, possession,
                H_buffer, params,
                team_colors_hex=team_colors_hex,
                team_names=team_names,
            )
            sink.write_frame(annotated)
            if progress_callback:
                progress_callback(idx + 1, video_info.total_frames)

    return possession.summary()


# ══════════════════════════════════════════════════════════════════════════════
# 7. Train team classifier (helper để gọi từ notebook hoặc app)
# ══════════════════════════════════════════════════════════════════════════════

def train_team_classifier(source_path: str, player_model, params: dict):
    """
    Collect player crops từ video (stride frames) và fit TeamClassifier.

    Returns:
        Fitted TeamClassifier instance.
    """
    from sports.common.team import TeamClassifier
    from tqdm import tqdm

    stride  = int(params.get("STRIDE", 30))
    conf    = float(params.get("CONF_DETECT", 0.3))
    crops   = []

    stride_gen = sv.get_video_frames_generator(source_path, stride=stride)
    for frame in tqdm(stride_gen, desc="Collecting player crops"):
        result     = player_model.infer(frame, confidence=conf)[0]
        detections = sv.Detections.from_inference(result)
        players    = detections[detections.class_id == PLAYER_ID]
        crops     += [sv.crop_image(frame, xyxy) for xyxy in players.xyxy]

    classifier = TeamClassifier(device="cuda")
    classifier.fit(crops)
    return classifier
