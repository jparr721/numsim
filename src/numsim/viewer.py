from decimal import Decimal
from inspect import signature

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .scene import Frame


def palette():
    stops = np.array(
        [[30, 27, 23], [27, 111, 117], [109, 183, 173], [251, 247, 236], [244, 169, 64]]
    )
    colors = np.stack(
        [
            np.interp(np.linspace(0, 4, 256), np.arange(5), channel)
            for channel in stops.T
        ],
        axis=1,
    )
    return [QColor(*map(int, rgb)).rgb() for rgb in colors]


class Canvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 360)
        self.colors = palette()
        self.frame = Frame()
        self.reset_camera()

    def reset_camera(self):
        self.yaw, self.pitch = 0.55, 0.38
        self.zoom = 1
        self.pan = QPointF()
        self.update()

    def mousePressEvent(self, event):
        self.last = event.position()
        self.setFocus()

    def mouseMoveEvent(self, event):
        delta = event.position() - self.last
        self.last = event.position()
        if (
            self.frame.points is not None
            and self.frame.points.shape[1] == 3
            and event.buttons() == Qt.LeftButton
            and not event.modifiers()
        ):
            self.yaw += delta.x() / 150
            self.pitch += delta.y() / 150
        else:
            self.pan += delta
        self.update()

    def wheelEvent(self, event):
        self.zoom = np.clip(self.zoom * 1.12 ** (event.angleDelta().y() / 120), 0.2, 12)
        self.update()

    def mouseDoubleClickEvent(self, event):
        self.reset_camera()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor("#FBF7EC"))
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            frame = self.frame
            x0, y0, x1, y1 = frame.bounds
            center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            scale = self.zoom * min(self.width() / (x1 - x0), self.height() / (y1 - y0))
            painter.translate(QPointF(self.width() / 2, self.height() / 2) + self.pan)
            if frame.field is not None:
                data = np.ascontiguousarray(
                    np.clip(frame.field[::-1] * 255, 0, 255), dtype=np.uint8
                )
                h, w = data.shape
                img = QImage(data.data, w, h, data.strides[0], QImage.Format_Indexed8)
                img.setColorTable(self.colors)
                width, height = (x1 - x0) * scale, (y1 - y0) * scale
                painter.drawImage(QRectF(-width / 2, -height / 2, width, height), img)
            if frame.points is None and frame.lines is None:
                return

            def project(points):
                xyz = points - np.pad(center, (0, points.shape[-1] - 2))
                if points.shape[-1] == 3:
                    a, b = np.cos(self.yaw), np.sin(self.yaw)
                    c, d = np.cos(self.pitch), np.sin(self.pitch)
                    xyz = xyz @ np.array(
                        [[a, b * d, -b * c], [0, c, d], [b, -a * d, a * c]]
                    )
                return xyz * [scale, -scale, 1][: xyz.shape[-1]]

            coords = (
                project(frame.points) if frame.points is not None else np.empty((0, 2))
            )
            points = [QPointF(x, y) for x, y in coords[:, :2]]
            ink = QColor("#193E40")
            if frame.faces is not None:
                faces = frame.faces
                spatial = coords.shape[1] == 3
                if spatial:
                    faces = faces[np.argsort(coords[faces, 2].mean(axis=1))]
                painter.setPen(QPen(ink, 1.2))
                for face in faces:
                    color = QColor("#92C9BF")
                    if spatial:
                        p, q, r = coords[face]
                        normal = np.cross(
                            (q - p) / [scale, scale, 1], (r - p) / [scale, scale, 1]
                        )
                        light = abs(normal @ [0.35, -0.55, 0.76]) / max(
                            1e-12, np.linalg.norm(normal)
                        )
                        color = color.darker(int(155 - 65 * light))
                    painter.setBrush(color)
                    painter.drawPolygon(QPolygonF([points[i] for i in face]))
            painter.setPen(QPen(ink, 2))
            if frame.edges is not None:
                for i, j in frame.edges:
                    painter.drawLine(points[i], points[j])
            if frame.dots:
                painter.setBrush(QColor("#1B6F75"))
                for point in points:
                    painter.drawEllipse(point, 4, 4)
            if frame.lines is not None:
                painter.setPen(QPen(QColor("#9A2E22"), 2))
                for a, b in project(frame.lines)[:, :, :2]:
                    painter.drawLine(QPointF(*a), QPointF(*b))
            if frame.contacts is not None and len(frame.contacts):
                painter.setPen(QPen(QColor("#9A2E22"), 3))
                painter.setBrush(QColor("#F4A940"))
                for a, b in project(frame.contacts)[:, :, :2]:
                    painter.drawLine(QPointF(*a), QPointF(*b))
                    painter.drawEllipse(QPointF(*a), 4, 4)


class Viewer(QWidget):
    def __init__(self, scenes, scene, params):
        super().__init__()
        self.scenes = scenes
        self.canvas = Canvas()
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self.advance)
        panel = QWidget()
        panel.setFixedWidth(256)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(panel)
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(16, 24, 16, 16)
        controls.setSpacing(16)
        self.menu = QComboBox()
        for factory in scenes:
            self.menu.addItem(factory.__name__.replace("_", "-"), factory)
        self.menu.setCurrentIndex(list(scenes).index(scene))
        self.menu.currentIndexChanged.connect(lambda: self.select({}))
        controls.addWidget(self.menu)
        self.form = QFormLayout()
        self.form.setVerticalSpacing(12)
        self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        controls.addLayout(self.form)
        controls.addStretch()
        self.play = QPushButton("Pause")
        actions = QHBoxLayout()
        controls.addLayout(actions)
        for button, key, action in [
            (self.play, "A", self.toggle),
            (QPushButton("Step"), "Space", self.step),
            (QPushButton("Reset"), "R", self.reset),
        ]:
            button.clicked.connect(action)
            button.setFocusPolicy(Qt.NoFocus)
            actions.addWidget(button)
            QShortcut(key, self, activated=action)
        self.resize(976, 720)
        self.select(params)
        self.timer.start()

    def select(self, params):
        self.scene = self.menu.currentData()
        self.setWindowTitle(self.menu.currentText())
        while self.form.rowCount():
            self.form.removeRow(0)
        self.inputs = {}
        for name, limits in self.scenes[self.scene].items():
            value = params.get(name, signature(self.scene).parameters[name].default)
            if isinstance(limits, list):
                control = QComboBox()
                control.addItems(limits)
                control.setCurrentText(value)
                control.currentTextChanged.connect(self.reset)
                self.inputs[name] = control.currentText
            else:
                lo, hi, step = limits
                if isinstance(value, int):
                    control = QSpinBox()
                else:
                    control = QDoubleSpinBox()
                    control.setDecimals(
                        max(
                            3,
                            *[
                                -Decimal(str(x)).as_tuple().exponent
                                for x in (*limits, value)
                            ],
                        )
                    )
                control.setRange(lo, hi)
                control.setSingleStep(step)
                control.setKeyboardTracking(False)
                control.setValue(value)
                control.valueChanged.connect(self.reset)
                self.inputs[name] = control.value
            self.form.addRow(name, control)
        self.canvas.reset_camera()
        self.reset()

    def reset(self):
        self.frames = self.scene(**{k: read() for k, read in self.inputs.items()})
        self.advance()

    def advance(self):
        self.canvas.frame = next(self.frames)
        self.canvas.update()

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("Play")
        else:
            self.timer.start()
            self.play.setText("Pause")

    def step(self):
        if self.timer.isActive():
            self.toggle()
        self.advance()


def run(scenes, scene, params):
    app = QApplication([])
    viewer = Viewer(scenes, scene, params)
    viewer.show()
    app.exec()
