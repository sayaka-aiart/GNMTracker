"""Display components. The idle view uses GNM template geometry only."""

from __future__ import annotations

import json

import cv2
import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QProgressBar, QSizePolicy, QWidget

from .i18n import Localized, phrase, tr
from .head import head_path, template_edges
from .outputs import INDEX
from .paths import MODELS

CYAN = "#04e5ff"
DIM = "#b6b6b6"
WHITE = "#ffffff"
BLUE = "#a58aff"
MINT = "#00ffcd"
ALIGN = Qt.AlignmentFlag
AA = QPainter.RenderHint.Antialiasing


def font(size, bold=False, mono=False):
    f = QFont("Consolas" if mono else "Yu Gothic UI")
    f.setPixelSize(size)
    if bold:
        f.setWeight(QFont.Weight.DemiBold)
    return f


def text(
    p,
    rect,
    title,
    color=WHITE,
    size=13,
    align=ALIGN.AlignCenter,
    bold=False,
    mono=False,
):
    p.setPen(QColor(color))
    p.setFont(font(size, bold, mono))
    p.drawText(QRectF(*rect), align, tr(title))


def logo(size):
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(AA)
    p.scale(size / 40, size / 40)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(WHITE))
    p.translate(5, 1)
    p.shear(-0.12, 0)
    p.drawRoundedRect(QRectF(0, 0, 35, 38), 5, 5)
    p.translate(-2.5, -1)
    pen = QPen(
        QColor("#000000"),
        2.6,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(9, 9, 22, 22), 42 * 16, 318 * 16)
    p.drawLine(QPointF(31, 20), QPointF(20, 20))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#000000"))
    p.drawEllipse(QPointF(20, 20), 2.8, 2.8)
    p.end()
    return pix


class Viewfinder(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(300, 210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.cache = QPixmap()
        self.model = template_edges(head_path(MODELS / "head"))
        data = json.loads((MODELS / "v4_0/landmarks/head/edge_xxs/metadata.json").read_text())[
            "signatures"
        ][0]["tasks"][0]["landmarks"]
        # QPainter accepts pairs of QPointF directly. Reuse the same points for
        # segments and dots instead of constructing a second set of QLineF objects.
        self.dots = [QPointF() for _ in range(729)]
        self.lines = [
            self.dots[d[key]] for d in data["connectivity"] for key in ("first", "second")
        ]
        self.frame = None
        self.mirror = True
        self.overlay = True
        self.hide_video = False
        self.message = "トラッキングを開始すると、ここに映像が表示されます"

    def idle(self):
        w, h = self.width(), self.height()
        scale = self.devicePixelRatioF()
        pix = QPixmap(round(w * scale), round(h * scale))
        pix.setDevicePixelRatio(scale)
        pix.fill(QColor("#000000"))
        p = QPainter(pix)
        p.setRenderHint(AA)
        v, edges, strength = self.model
        pts = v[:, :2] * (min(w, h - 68) * 3.35) + np.array([w * 0.52, h * 0.45])
        points = [QPointF(*xy) for xy in pts]
        for j in range(1, 10):
            subset = edges[np.rint(strength * 9) == j]
            pen = QPen(QColor(0, 255, 205, 10 + 14 * j), 0.64)
            p.setPen(pen)
            p.drawLines([QLineF(points[a], points[b]) for a, b in subset])
        p.end()
        return pix

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(AA)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#000000"))
        f = self.frame
        if f is None:
            if self.cache.isNull() or self.cache.deviceIndependentSize().toSize() != self.size():
                self.cache = self.idle()
            p.drawPixmap(0, 0, self.cache)
            text(p, (0, h - 49, w, 32), self.message, DIM, 14, bold=True)
        else:
            img = f.image
            ih, iw = img.shape[:2]
            z = min(w / iw, h / ih)
            x = (w - iw * z) / 2
            y = (h - ih * z) / 2
            p.save()
            if self.mirror:
                p.translate(w, 0)
                p.scale(-1, 1)
            if not self.hide_video:
                # Downsize the display copy only, outside the interpreter lock.
                scale = min(z * self.devicePixelRatioF(), 1.0)
                if scale < 1:
                    img = cv2.resize(img, (max(1, round(iw * scale)), max(1, round(ih * scale))))
                ph, pw = img.shape[:2]
                image = QImage(img.data, pw, ph, img.strides[0], QImage.Format.Format_BGR888)
                p.drawImage(QRectF(x, y, iw * z, ih * z), image)
            if f.points is not None and (self.overlay or self.hide_video):
                xy = f.points * z + np.array([x, y])
                # Reuse the Qt objects. Creating hundreds per repaint periodically
                # triggered a full Python collection in the middle of capture.
                xs, ys = xy.T.tolist()
                for dot, xp, yp in zip(self.dots, xs, ys, strict=True):
                    dot.setX(xp)
                    dot.setY(yp)
                p.setPen(QPen(QColor(0, 255, 205, 200 if self.hide_video else 140), 0.85))
                p.drawLines(self.lines)
                p.setPen(QPen(QColor(MINT), 2.1))
                p.drawPoints(self.dots)
            p.restore()
            if f.points is None or f.progress is not None:
                msg = (
                    "顔を探しています"
                    if f.points is None
                    else phrase("正面で無表情を保ってください   {0}%", int(f.progress * 100))
                )
                if f.eyes and f.points is not None:
                    msg = phrase("両目を閉じてください   {0}%", int(f.progress * 100))
                if f.puffing and f.points is not None:
                    msg = phrase("唇を閉じて両頬を膨らませてください   {0}%", int(f.progress * 100))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 222))
                p.drawRoundedRect(QRectF((w - 320) / 2, h - 58, 320, 36), 9, 9)
                text(p, (0, h - 58, w, 36), msg, WHITE, 14, bold=True)
        # Keep the marks off the face and inside the preview, even at minimum size.
        if f is None or (w - f.image.shape[1] * z) / 2 >= 32:
            for i in range(-int((h - 92) / 18), int((h - 92) / 18) + 1):
                yp = h // 2 + i * 9
                length = 17 if i % 10 == 0 else 10 if i % 5 == 0 else 5
                p.setPen(QColor(WHITE if i % 10 == 0 else "#686868"))
                p.drawLine(10, yp, 10 + length, yp)
                p.drawLine(w - 10 - length, yp, w - 10, yp)
        p.setPen(QPen(QColor(WHITE), 2))
        for x, y, i, j in [
            (1, 1, 1, 1),
            (w - 1, 1, -1, 1),
            (1, h - 1, 1, -1),
            (w - 1, h - 1, -1, -1),
        ]:
            p.drawLine(x, y, x + i * 26, y)
            p.drawLine(x, y, x, y + j * 26)
        tag = "LIVE" if f is not None else "IDLE"
        p.fillRect(QRectF(13, 12, 57, 21), QColor(0, 0, 0, 220))
        text(p, (13, 12, 57, 21), "● " + tag, WHITE, 12, mono=True)
        p.end()


def ramp(channel):
    if channel.startswith("eye"):
        return ("#00ff9c", CYAN, "#1558ff")
    if channel.startswith(("mouth", "jaw", "lip", "tongue")):
        return ("#9245ff", "#ff45a7", "#ff6b45")
    return ("#34ff61", "#c2ff37", "#ffb337")


def draw_meter(p, rect, value, colors):
    # Keep hue tied to the absolute reading instead of stretching the lit part.
    x, y, width, height = rect
    steps = max(1, round(width / 6))
    pitch = width / steps
    path = QPainterPath()
    for i in range(steps):
        path.addRect(
            x + round(i * pitch),
            y,
            max(1, round((i + 1) * pitch) - round(i * pitch) - 2),
            height,
        )
    p.fillPath(path, QColor("#2b2b2b"))
    if value <= 0:
        return
    gradient = QLinearGradient(x, y, x + width, y)
    for pos, color in zip((0, 0.5, 1), colors):
        gradient.setColorAt(pos, QColor(color))
    p.save()
    p.setClipRect(QRectF(x, y, width * min(1, value), height))
    p.fillPath(path, gradient)
    p.restore()


class ChannelMeter(QProgressBar):
    def __init__(self, name, signed=False):
        super().__init__()
        self.colors = ramp(name)
        self.setRange(-100 if signed else 0, 100)
        self.setValue(0)
        self.setTextVisible(False)
        self.setFixedSize(84, 8)
        self.setAccessibleName(name)

    def paintEvent(self, event):
        p = QPainter(self)
        if self.minimum() < 0:
            mid = self.width() // 2
            draw_meter(p, (mid, 0, mid, self.height()), self.value()/100, self.colors)
            p.translate(mid, 0)
            p.scale(-1, 1)
            draw_meter(p, (0, 0, mid, self.height()), -self.value()/100, self.colors)
            p.fillRect(0, 0, 1, self.height(), QColor("#ddd"))
        else:
            draw_meter(p, (0, 0, self.width(), self.height()), self.value() / 100, self.colors)
        p.end()


class Signals(Localized, QWidget):
    items = (
        ("左まぶた", "eyeBlinkLeft"),
        ("右まぶた", "eyeBlinkRight"),
        ("口の開き", "jawOpen"),
        ("唇の閉じ", "mouthClose"),
        ("口すぼめ", "mouthPucker"),
        ("唇の突出", "mouthFunnel"),
        ("左口角", "mouthSmileLeft"),
        ("右口角", "mouthSmileRight"),
        ("左頬の張り", 0),
        ("右頬の張り", 1),
        ("眉上げ", "browInnerUp"),
        ("舌出し", "tongueOut"),
    )

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(12 * 21)
        self.setToolTip("左右は本人基準です。頬の張りは左右別に推定し、標準では強い側を送ります。")
        self.values = np.zeros(52)
        self.cheeks = (0.0, 0.0)

    def paintEvent(self, event):
        p = QPainter(self)
        w, h = self.width(), self.height() / len(self.items)
        for i, (title, key) in enumerate(self.items):
            y = i * h
            cheek = isinstance(key, int)
            value = float(self.cheeks[key] if cheek else self.values[INDEX[key]])
            text(p, (0, y, 74, h), title, WHITE, 13, ALIGN.AlignVCenter)
            text(
                p,
                (w - 31, y, 31, h),
                str(round(value * 100)),
                WHITE,
                14,
                ALIGN.AlignRight | ALIGN.AlignVCenter,
                mono=True,
            )
            draw_meter(
                p,
                (77, round(y + h * 0.5) - 5, w - 112, 10),
                value,
                ramp("cheek" if cheek else key),
            )
        p.end()


class Gaze(Localized, QWidget):
    def __init__(self, levels):
        super().__init__()
        self.levels = levels
        self.setFixedSize(100, 86)
        self.setToolTip("本人から見た視線の方向。水色の輪が左目、紫の点が右目です。")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(AA)
        x, y = 50, 43
        p.setPen(QPen(QColor("#383838"), 1))
        p.drawRect(QRectF(0.5, 0.5, 99, 85))
        p.drawLine(QLineF(0, y, 100, y))
        p.drawLine(QLineF(x, 0, x, 86))
        p.drawEllipse(QPointF(x, y), 23, 23)
        for side, sign, color, radius in [
            ("Left", 1, CYAN, 5.0),
            ("Right", -1, BLUE, 2.7),
        ]:
            up, down, inside, outside = [
                self.levels.values[INDEX["eyeLook" + name + side]]
                for name in ("Up", "Down", "In", "Out")
            ]
            point = QPointF(x + sign * (inside - outside) * 39, y + (down - up) * 32)
            p.setPen(QPen(QColor(color), 1.7))
            p.setBrush(Qt.BrushStyle.NoBrush if side == "Left" else QColor(color))
            p.drawEllipse(point, radius, radius)

        p.end()
