import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import cv2
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer, VideoProcessorBase


@dataclass
class FrameAnalysis:
    brightness: float
    blur_score: float
    faces: List[Tuple[int, int, int, int]]
    tilt_degrees: float
    avg_bgr: Tuple[float, float, float]
    face_center_hint: Optional[Tuple[float, float]] = None  # normalized (x,y)


def compute_brightness(gray: np.ndarray) -> float:
    return float(np.mean(gray))


def compute_blur_score(gray: np.ndarray) -> float:
    # Variance of Laplacian: lower => blurrier
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_level_tilt(gray: np.ndarray) -> float:
    # Estimate camera roll (tilt) in degrees using Hough transform on edges
    edges = cv2.Canny(gray, 60, 180)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=120)
    if lines is None:
        return 0.0

    angles = []
    for rho_theta in lines[:200]:  # sample a subset for speed
        rho, theta = rho_theta[0]
        # Normalize around horizontal axes (0 or pi)
        theta_deg = (theta * 180.0 / np.pi)
        # Map to [-90, 90]
        theta_deg = ((theta_deg + 90) % 180) - 90
        # Consider lines near horizontal to infer roll
        if abs(theta_deg) <= 45:
            angles.append(theta_deg)

    if not angles:
        return 0.0
    # Robust central tendency
    angles = np.array(angles)
    median_angle = float(np.median(angles))
    # Small smoothing/rounding for stability
    return max(-15.0, min(15.0, round(median_angle, 1)))


def detect_faces(gray: np.ndarray, face_cascade: Optional[cv2.CascadeClassifier]) -> List[Tuple[int, int, int, int]]:
    if face_cascade is None:
        return []
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def estimate_white_balance_preset(avg_bgr: Tuple[float, float, float]) -> str:
    b, g, r = avg_bgr
    # Simple heuristic based on blue/red balance
    if r - b > 25:
        return "Tungsten/Incandescent"
    if b - r > 25:
        return "Cloudy/Shade"
    return "Auto/Daylight"


def recommend_settings(analysis: FrameAnalysis) -> Tuple[str, str, str, str]:
    # Recommend ISO, aperture, shutter, white balance
    brightness = analysis.brightness
    blur = analysis.blur_score
    faces_n = len(analysis.faces)
    wb = estimate_white_balance_preset(analysis.avg_bgr)

    # Baseline from brightness
    if brightness < 60:
        iso = "1600"
        aperture = "f/1.8–2.8"
        shutter = "1/30s (tripod)"
    elif brightness < 100:
        iso = "800"
        aperture = "f/2.8–3.5"
        shutter = "1/60s"
    elif brightness < 150:
        iso = "400"
        aperture = "f/3.5–4.0"
        shutter = "1/125s"
    elif brightness < 200:
        iso = "200"
        aperture = "f/4–5.6"
        shutter = "1/200s"
    else:
        iso = "100"
        aperture = "f/5.6–8"
        shutter = "1/250–1/500s"

    # If faces present, favor faster shutter to freeze motion
    if faces_n >= 1:
        shutter = {
            "1/30s (tripod)": "1/60s",
            "1/60s": "1/125s",
            "1/125s": "1/200s",
            "1/200s": "1/250s",
            "1/250–1/500s": "1/250–1/500s",
        }.get(shutter, shutter)

    # If blur score is low (blurry), suggest faster shutter or support
    if blur < 80:
        shutter = "1/250s+ (stabilize cam)"
        # compensate by raising ISO if not already high
        if iso in {"100", "200", "400"}:
            iso = "800"

    return iso, aperture, shutter, wb


def draw_rule_of_thirds(frame: np.ndarray, color=(0, 255, 0)) -> None:
    h, w = frame.shape[:2]
    # Vertical lines
    cv2.line(frame, (w // 3, 0), (w // 3, h), color, 1)
    cv2.line(frame, (2 * w // 3, 0), (2 * w // 3, h), color, 1)
    # Horizontal lines
    cv2.line(frame, (0, h // 3), (w, h // 3), color, 1)
    cv2.line(frame, (0, 2 * h // 3), (w, 2 * h // 3), color, 1)


def overlay_text_block(frame: np.ndarray, lines: List[str], origin=(10, 30), color=(255, 255, 255)) -> None:
    x, y = origin
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x, y + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def draw_tilt_gauge(frame: np.ndarray, tilt_deg: float) -> None:
    h, w = frame.shape[:2]
    center = (w - 110, 40)
    radius = 30
    # Gauge circle
    cv2.circle(frame, center, radius, (200, 200, 200), 2)
    # Level baseline
    cv2.line(frame, (center[0] - radius, center[1]), (center[0] + radius, center[1]), (180, 180, 180), 1)
    # Needle
    angle_rad = -math.radians(tilt_deg)
    end = (
        int(center[0] + radius * math.cos(angle_rad)),
        int(center[1] + radius * math.sin(angle_rad)),
    )
    cv2.line(frame, center, end, (0, 215, 255), 3)
    txt = f"{tilt_deg:+.1f}°"
    cv2.putText(frame, txt, (center[0] - 25, center[1] + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, txt, (center[0] - 25, center[1] + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


class CameraCoachProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = None
        try:
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                self.face_cascade = None
        except Exception:
            self.face_cascade = None

        # UI toggles adjustable from Streamlit side
        self.show_grid: bool = True
        self.show_faces: bool = True
        self.show_tilt: bool = True
        self.show_suggestions: bool = True

    def analyze_frame(self, frame_bgr: np.ndarray) -> FrameAnalysis:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        brightness = compute_brightness(gray)
        blur_score = compute_blur_score(gray)
        tilt_deg = estimate_level_tilt(gray)
        faces = detect_faces(gray, self.face_cascade)
        avg_bgr = tuple(np.mean(frame_bgr.reshape(-1, 3), axis=0))  # type: ignore

        face_center_hint = None
        if faces:
            h, w = gray.shape[:2]
            xs, ys = [], []
            for (x, y, fw, fh) in faces:
                xs.append(x + fw / 2)
                ys.append(y + fh / 2)
            cx = float(np.mean(xs)) / max(1.0, float(w))
            cy = float(np.mean(ys)) / max(1.0, float(h))
            face_center_hint = (cx, cy)

        return FrameAnalysis(
            brightness=brightness,
            blur_score=blur_score,
            faces=faces,
            tilt_degrees=tilt_deg,
            avg_bgr=(float(avg_bgr[0]), float(avg_bgr[1]), float(avg_bgr[2])),
            face_center_hint=face_center_hint,
        )

    def draw_overlays(self, frame_bgr: np.ndarray, analysis: FrameAnalysis) -> None:
        if self.show_grid:
            draw_rule_of_thirds(frame_bgr)

        if self.show_faces and analysis.faces:
            for (x, y, w, h) in analysis.faces:
                cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (50, 200, 255), 2)

        if self.show_tilt:
            draw_tilt_gauge(frame_bgr, analysis.tilt_degrees)

        if self.show_suggestions:
            iso, aperture, shutter, wb = recommend_settings(analysis)
            lines = [
                f"Faces: {len(analysis.faces)}  Brightness: {analysis.brightness:.0f}  Blur: {analysis.blur_score:.0f}",
                f"Level: {analysis.tilt_degrees:+.1f}° (tilt to level)" if abs(analysis.tilt_degrees) >= 1.0 else "Level: OK",
                f"Suggested: ISO {iso}  {aperture}  {shutter}  WB: {wb}",
            ]

            if analysis.face_center_hint is not None:
                cx, cy = analysis.face_center_hint
                if cx < 0.4:
                    lines.append("Pan right a little to center subject")
                elif cx > 0.6:
                    lines.append("Pan left a little to center subject")
                if cy < 0.4:
                    lines.append("Lower camera slightly (eye-level framing)")
                elif cy > 0.6:
                    lines.append("Raise camera slightly (eye-level framing)")

            overlay_text_block(frame_bgr, lines, origin=(12, 28))

    def recv(self, frame):  # type: ignore[override]
        img = frame.to_ndarray(format="bgr24")
        analysis = self.analyze_frame(img)
        self.draw_overlays(img, analysis)
        return frame.from_ndarray(img, format="bgr24")


def app_ui() -> None:
    st.set_page_config(page_title="Camera Coach – Photography Guidance", layout="wide")
    st.title("Camera Coach")
    st.caption("Live composition and camera-setting suggestions from your webcam")

    with st.sidebar:
        st.subheader("Guides & Overlays")
        grid = st.checkbox("Rule of thirds grid", True)
        faces = st.checkbox("Highlight faces", True)
        tilt = st.checkbox("Level gauge", True)
        sugg = st.checkbox("On-frame suggestions", True)

        st.markdown("---")
        st.subheader("Tips")
        st.markdown(
            "- Position your subject near grid intersections.\n"
            "- Level the horizon using the tilt gauge.\n"
            "- For motion, keep shutter ≥ 1/250s.\n"
            "- In low light, raise ISO and open aperture.\n"
            "- Use appropriate white balance: Tungsten indoors, Daylight outdoors."
        )

        st.markdown("---")
        st.subheader("How to run")
        st.code("streamlit run camera_coach_app.py", language="bash")

    rtc_config = {
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
    }

    ctx = webrtc_streamer(
        key="camera-coach",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_config,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=CameraCoachProcessor,
        async_processing=False,
    )

    if ctx and ctx.video_processor:
        ctx.video_processor.show_grid = grid
        ctx.video_processor.show_faces = faces
        ctx.video_processor.show_tilt = tilt
        ctx.video_processor.show_suggestions = sugg

    st.info(
        "If video preview doesn't appear, grant camera permissions or try another browser."
    )


if __name__ == "__main__":
    app_ui()
