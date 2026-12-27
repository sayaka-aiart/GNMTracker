"""Static icons and layout elements shared by the PULSE desktop panels."""

from functools import lru_cache

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout

from .i18n import Label, phrase
from .dialogs import button, label, row

PATHS = {
    "face": "M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m13-5v3a2 2 0 0 1-2 2h-3M8 9v1m8-1v1m-8 4q4 5 8 0",
    "send": "M3 11 21 3l-7 18-3-7zM11 14 21 3",
    "phone": "M7 2h10q2 0 2 2v16q0 2-2 2H7q-2 0-2-2V4q0-2 2-2m4 17h2",
    "help": "M12 22a10 10 0 1 0 0-20 10 10 0 1 0 0 20M9 9a3 3 0 1 1 4 3q-1 .5-1 2m0 3v.2",
    "tune": "M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    "mirror": "M12 2v20M8 5v14H2zm8 0v14h6z",
    "mesh": "M3 5l8-2 10 3-3 13-7 2-7-5zM3 5l9 8 9-7M11 3l1 10-1 8m-7-5 8-3 6 6",
    "eye": "M2 12Q12-3 22 12 12 27 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    "hide": "M3 3l18 18M9 5Q16 3 22 12l-3 4m-4 2Q8 21 2 12l3-4",
    "check": "M4 13l5 5L20 6",
    "reset": "M4 5v5h5M4 10a8 8 0 1 1 1 7",
    "stop": "M6 6h12v12H6z",
    "play": "M6 4 20 12 6 20Z",
    "folder": "M2 6q0-2 2-2h6l3 3h7q2 0 2 2v9q0 2-2 2H4q-2 0-2-2z",
    "link": "M10 14a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-2 2M14 10a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l2-2",
}


@lru_cache(maxsize=40)
def icon(name, color="#000000"):
    fill = color if name in ("stop", "play") else "none"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<path d="{PATHS[name]}" fill="{fill}" stroke="{color}" stroke-width="1.8" '
        'stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )
    pix = QPixmap(48, 48)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    QSvgRenderer(svg.encode()).render(p)
    p.end()
    return QIcon(pix)


def action(name, title, callback):
    w = button("", "icon", callback)
    w.setIcon(icon(name))
    w.setToolTip(title)
    w.setAccessibleName(title)
    w.setFixedSize(28, 28)
    return w


def symbol(name):
    w = QLabel()
    w.setPixmap(icon(name, "#ffffff").pixmap(QSize(18, 18)))
    return w


def rule(vertical=False):
    w = QFrame()
    w.setObjectName("rule")
    if vertical:
        w.setFixedWidth(1)
    else:
        w.setFixedHeight(1)
    return w


def section(number, title, *buttons):
    box = QVBoxLayout()
    box.setContentsMargins(16, 14, 16, 14)
    box.setSpacing(10)
    badge = label(f"{number:02d}", "number")
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    badge.setFixedSize(27, 23)
    box.addLayout(row(badge, label(title, "h2"), None, *buttons))
    return box


class Reading(Label):
    """Two-line measurement. Keep the label and value together for assistive readers."""

    def __init__(self, title, unit):
        super().__init__()
        self.title = title
        self.unit = unit
        self.setObjectName("reading")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(54)
        self.show_value()

    def show_value(self, value="—", title=None):
        self.setText(
            phrase('{0}<br><span style="font-family:Bahnschrift; font-size:21px; color:#fff;">{1}</span> {2}',
                   title or self.title, value, self.unit)
        )
