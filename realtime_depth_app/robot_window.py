"""Responsive Qt dashboard for local depth-guided exploration."""
import os
from pathlib import Path
import signal
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import PySide6
from realtime_depth_app.src.robot_avoidance import preferred_sector

os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(Path(PySide6.__file__).resolve().parent/'Qt/plugins')
from PySide6 import QtCore, QtGui, QtWidgets




def make_table(headers):
    table = QtWidgets.QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
    table.setWordWrap(True)
    table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(len(headers)-1, QtWidgets.QHeaderView.Stretch)
    return table


def fill_table(table, rows):
    if table.rowCount() != len(rows):
        table.setRowCount(len(rows))
    for row, values in enumerate(rows):
        for col, value in enumerate(values):
            text = str(value)
            item = table.item(row, col)
            if item is None:
                item = QtWidgets.QTableWidgetItem(text)
                table.setItem(row, col, item)
            elif item.text() != text:
                item.setText(text)
    table.resizeRowsToContents()


class RobotWindow(QtWidgets.QMainWindow):
    def __init__(self, node, worker, args, save):
        super().__init__()
        self.node, self.worker, self.args, self.save = node, worker, args, save
        self.exports = ThreadPoolExecutor(max_workers=1, thread_name_prefix='robot-export')
        self.export_job = None
        self.last_depth_id = None
        self.last_camera_id = None
        self.last_object_id = None
        self.opened = time.monotonic()
        self.setWindowTitle('JERRY · Physical ESP32 navigation' if getattr(node, 'physical', False) else 'JERRY · Depth obstacle avoidance')
        self.resize(1320, 820)
        self.setStyleSheet('''
            QMainWindow,QWidget {background:#111b25;color:#e7edf4;font-family:Sans Serif;font-size:13px;}
            QTableWidget {background:#152331;gridline-color:#2a3d4f;}
            QHeaderView::section {background:#23384a;padding:7px;border:0;font-weight:600;}
            QPushButton {background:#253d51;border:1px solid #3d5b72;border-radius:5px;padding:9px 14px;}
            QPushButton:hover {background:#355871;} QPushButton:disabled {color:#90a4b6;}
            QPushButton#start {background:#166e5b;} QPushButton#stop {background:#963747;}
            QTabBar::tab {padding:9px 15px;} QLabel#banner {background:#203449;padding:10px;border-radius:6px;}
        ''')
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root)
        layout.setContentsMargins(16, 12, 16, 12)
        heading = QtWidgets.QLabel('JERRY  /  Physical camera navigation' if getattr(node, 'physical', False) else 'JERRY  /  Depth-guided exploration')
        heading.setStyleSheet('font-size:23px;font-weight:700;')
        layout.addWidget(heading)
        toolbar = QtWidgets.QHBoxLayout()
        self.start = QtWidgets.QPushButton('Start exploring')
        self.start.setObjectName('start')
        self.start.clicked.connect(self.start_exploring)
        self.stop = QtWidgets.QPushButton('Stop')
        self.stop.setObjectName('stop')
        self.stop.clicked.connect(lambda: node.arm(False, 'Stopped by user'))
        toolbar.addWidget(self.start)
        toolbar.addWidget(self.stop)
        actions = [('Save report', self.capture)]
        if not getattr(node, 'physical', False):
            actions[:0] = [('Pause Gazebo', lambda: node.set_sim_paused(True)),
                           ('Resume Gazebo', lambda: node.set_sim_paused(False))]
        for title, action in actions:
            button = QtWidgets.QPushButton(title)
            button.clicked.connect(action)
            toolbar.addWidget(button)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        self.manual_buttons = []
        if hasattr(node, 'manual_move'):
            manual_bar = QtWidgets.QHBoxLayout()
            manual_bar.addWidget(QtWidgets.QLabel('Manual · one 150 ms pulse per click'))
            for text, direction in [('← Left', 'left'), ('↑ Forward', 'forward'),
                                    ('↓ Backward', 'backward'), ('Right →', 'right')]:
                button = QtWidgets.QPushButton(text)
                button.clicked.connect(lambda checked=False, d=direction: node.manual_move(d))
                manual_bar.addWidget(button)
                self.manual_buttons.append(button)
            manual_bar.addStretch()
            layout.addLayout(manual_bar)
        self.banner = QtWidgets.QLabel('Connecting to ESP32 MCP…' if getattr(node, 'physical', False) else 'Connecting to Gazebo…')
        self.banner.setObjectName('banner')
        self.banner.setWordWrap(True)
        layout.addWidget(self.banner)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.views = QtWidgets.QTabWidget()
        camera = QtWidgets.QWidget()
        camera_layout = QtWidgets.QHBoxLayout(camera)
        self.images = []
        for title in ['Live robot camera', 'Relative depth · warm = near']:
            column = QtWidgets.QVBoxLayout()
            column.addWidget(QtWidgets.QLabel(title))
            label = QtWidgets.QLabel('Waiting for camera…')
            label.setAlignment(QtCore.Qt.AlignCenter)
            label.setMinimumSize(280, 240)
            label.setStyleSheet('background:#080f16;border:1px solid #30465b;')
            column.addWidget(label, 1)
            camera_layout.addLayout(column)
            self.images.append(label)
        self.views.addTab(camera, 'Camera + depth')
        object_page=QtWidgets.QWidget(self)
        self.object_page=object_page
        object_layout=QtWidgets.QVBoxLayout(object_page)
        self.objects_caption=QtWidgets.QLabel('Loading live YOLO object detection…')
        self.objects_caption.setWordWrap(True)
        object_layout.addWidget(self.objects_caption)
        self.objects_image=QtWidgets.QLabel('Waiting for a live camera frame')
        self.objects_image.setAlignment(QtCore.Qt.AlignCenter)
        self.objects_image.setMinimumSize(460,330)
        self.objects_image.setStyleSheet('background:#080f16;border:1px solid #30465b;')
        object_layout.addWidget(self.objects_image,1)
        if getattr(node,'detector',None) is not None:self.views.addTab(object_page,'Live objects · YOLO')
        else:object_page.hide()
        splitter.addWidget(self.views)
        tables = QtWidgets.QTabWidget()
        self.status_table = make_table(['Parameter', 'Value'])
        self.status_table.setObjectName('statusTable')
        tables.addTab(self.status_table, 'Status')
        sensor_page = QtWidgets.QWidget()
        sensor_layout = QtWidgets.QVBoxLayout(sensor_page)
        sensor_layout.addWidget(QtWidgets.QLabel('Ultrasonic distances'))
        self.range_table = make_table(['Sensor', 'Distance (m)', 'Age (ms)', 'Status'])
        self.range_table.setObjectName('rangeTable')
        self.range_table.setMaximumHeight(200)
        sensor_layout.addWidget(self.range_table)
        if getattr(node, 'sensor_telemetry', True):
            tables.addTab(sensor_page, 'Sensors')
        else:
            sensor_page.setParent(self)
            sensor_page.hide()
        self.object_table=make_table(['Object','Confidence','Box XYXY (px)'])
        self.object_table.setParent(self)
        self.object_table.setObjectName('objectsTable')
        if getattr(node,'detector',None) is not None:tables.addTab(self.object_table,'Objects')
        else:self.object_table.hide()
        splitter.addWidget(tables)
        splitter.setSizes([850, 430])
        layout.addWidget(splitter, 1)
        self.footer = QtWidgets.QLabel('Camera + depth · Arrows: manual pulse · Space: stop · A: automatic'
                                      if hasattr(node, 'manual_move') else
                                      'Three-zone depth grid · Space: stop · A: start')
        layout.addWidget(self.footer)
        self.shortcuts = []
        for key, action in [('Space', lambda: node.arm(False, 'Stopped by keyboard')),
                            ('A', self.start_exploring), ('Esc', self.close)]:
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.activated.connect(action)
            self.shortcuts.append(shortcut)
        if hasattr(node, 'manual_move'):
            for key, direction in [('Up', 'forward'), ('Down', 'backward'), ('Left', 'left'), ('Right', 'right')]:
                shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(lambda d=direction: node.manual_move(d))
                self.shortcuts.append(shortcut)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)

    def start_exploring(self):
        self.node.set_mode('explore')
        self.node.arm(True)
        self.banner.setText('Automatic requested · waiting for fresh camera and depth'
                            if hasattr(self.node, 'manual_move') else
                            'Start requested · waiting for fresh camera and depth')

    def capture(self):
        if self.export_job is not None and not self.export_job.done():
            return
        screenshot = self.grab().toImage()
        def export():
            self.save()
            self.args.output.mkdir(parents=True, exist_ok=True)
            screenshot.save(str(self.args.output/'dashboard.png'))
        self.export_job = self.exports.submit(export)
        self.footer.setText('Saving report in the background…')

    def display_camera(self, frame, prediction):
        updates = []
        if frame is not None and frame.id != self.last_camera_id:
            self.last_camera_id = frame.id
            updates.append((self.images[0], frame.bgr))
        if prediction is not None and prediction.packet.id != self.last_depth_id:
            self.last_depth_id = prediction.packet.id
            depth_image = cv2.applyColorMap(
                np.uint8(np.clip(prediction.view.proximity, 0, 1)*255), cv2.COLORMAP_TURBO)
            height, width = depth_image.shape[:2]
            top, bottom = int(.20*height), int(.70*height)
            selected = preferred_sector(prediction.view)
            for index, (left, right, label) in enumerate(((.06, .34, 'LEFT'), (.34, .66, 'CENTER'), (.66, .94, 'RIGHT'))):
                x1, x2 = int(left*width), int(right*width)
                color = (60, 255, 60) if index == selected else (235, 235, 235)
                cv2.rectangle(depth_image, (x1, top), (x2, bottom), color, 2)
                cv2.putText(depth_image, label, (x1+7, top+23), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, color, 2, cv2.LINE_AA)
            updates.append((self.images[1], depth_image))
        for label, image in updates:
            rgb = np.ascontiguousarray(image[:, :, ::-1])
            q = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QtGui.QImage.Format_RGB888).copy()
            label.setPixmap(QtGui.QPixmap.fromImage(q).scaled(label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))

    def display_objects(self,frame):
        from realtime_depth_app.src.robot_detection import annotate_objects
        detector=getattr(self.node,'detector',None)
        if detector is None:
            self.objects_caption.setText('Object detection disabled')
            return
        snapshot=detector.snapshot();prediction=snapshot['prediction']
        fresh=prediction is not None and snapshot['age_s']<1.
        if fresh:
            self.objects_caption.setText(f'{snapshot["status"]} · frame #{prediction.packet.id} · '
                f'{len(prediction.boxes)} objects · inference {prediction.inference_ms:.1f} ms · '
                f'frame age {snapshot["age_s"]*1000:.0f} ms')
            fill_table(self.object_table,[(b.label,f'{b.confidence:.0%}',', '.join(f'{v:.0f}' for v in b.xyxy)) for b in prediction.boxes])
            identity=('yolo',prediction.packet.id)
            if identity==self.last_object_id:return
            image=annotate_objects(prediction)
        else:
            reason=snapshot['error'].strip().splitlines()[-1] if snapshot['error'] else 'Waiting for a fresh detection frame'
            self.objects_caption.setText(snapshot['status']+' · '+reason)
            fill_table(self.object_table,[])
            if frame is None:
                self.objects_image.clear()
                self.objects_image.setText('Waiting for a fresh camera frame')
                return
            identity=('camera',frame.id)
            if identity==self.last_object_id:return
            image=frame.bgr
        self.last_object_id=identity
        rgb=np.ascontiguousarray(image[:,:,::-1])
        q=QtGui.QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QtGui.QImage.Format_RGB888).copy()
        self.objects_image.setPixmap(QtGui.QPixmap.fromImage(q).scaled(self.objects_image.size(),QtCore.Qt.KeepAspectRatio,QtCore.Qt.FastTransformation))

    def refresh(self):
        node = self.node
        frame, prediction, ranges, decision, active = node.snapshot()
        now = time.monotonic()
        connected = frame is not None and now-frame.received < .65 and now-node.clock_received < 1.
        requested = node.start_requested or node.arming or active
        busy = getattr(node, 'command_busy', False) or getattr(node, 'stopping', False) or getattr(node, 'stop_unconfirmed', False)
        self.start.setEnabled(not requested and not busy)
        self.start.setText('Automatic running' if active and self.manual_buttons else
                           ('Exploring' if active else ('Start requested…' if requested else
                            ('Start automatic' if self.manual_buttons else 'Start exploring'))))
        for button in self.manual_buttons:
            button.setEnabled(not requested and not busy and getattr(node, 'session_ready', False))
        self.banner.setText(f'{decision.state} · {decision.reason}')
        number = lambda x: f'{x*1000:.0f} ms' if x is not None and np.isfinite(x) else 'Waiting'
        rows = [
            ('ESP32 MCP connection' if getattr(node, 'physical', False) else 'Gazebo connection', 'Connected' if connected else 'Waiting for live data'),
            ('Movement request', 'Armed' if active else ('Pending' if requested else 'Stopped')),
            ('Control state', decision.state),
            ('Navigation', 'Three-zone camera depth'),
            ('Mission limits', '120 active seconds / 300 wall seconds'),
            ('Camera frame / age', f'#{frame.id} / {number(now-frame.received)}' if frame else 'Waiting'),
            ('Depth prediction age', number(now-prediction.packet.received) if prediction else 'Model warming up'),
            ('Inference latency', f'{prediction.inference_ms:.1f} ms' if prediction else self.worker.status),
            ('Movement', f'PWM {node.args.pwm} / 150 ms pulses' if getattr(node, 'physical', False) else f'{decision.linear:+.3f} m/s / {decision.angular:+.3f} rad/s'),
            ('Motor transport' if getattr(node, 'physical', False) else 'Simulation control', node.world_control_status or 'Running' if connected else node.world_control_status or 'Waiting'),
        ]
        if getattr(node, 'physical', False):
            rows[0] = ('Movement link', 'MCP ready · board checked on command' if node.session_ready else 'MCP disconnected')
            rows[3] = ('Navigation', 'Manual buttons / automatic camera depth')
            rows[4] = ('Mission limit', '120 seconds per automatic session')
        fill_table(self.status_table, rows)
        sensor_rows = []
        for side in ['rear']:
            reading = ranges.get(side)
            if reading is None:
                sensor_rows.append((side.title(), '—', '—', 'Waiting'))
            else:
                value = 'No echo' if reading.value == np.inf else ('Too close' if reading.value == -np.inf else f'{reading.value:.3f}')
                sensor_rows.append((side.title(), value, f'{reading.age_wall*1000:.0f}', 'Valid' if reading.usable() else 'Stale / invalid'))
        fill_table(self.range_table, sensor_rows)
        self.display_camera(frame, prediction)
        self.display_objects(frame)
        if self.export_job is not None and self.export_job.done():
            error = self.export_job.exception()
            self.footer.setText('Export failed: '+str(error) if error else 'Saved report and dashboard to '+str(self.args.output))
            self.export_job = None
        if self.args.duration and now-self.opened >= self.args.duration:
            self.capture()
            self.close()

    def closeEvent(self, event):
        self.node.arm(False, 'Dashboard closed')
        self.timer.stop()
        event.accept()


def run_window(node, worker, args, save):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setApplicationName('JERRY Robot Explorer')
    window = RobotWindow(node, worker, args, save)
    signal.signal(signal.SIGINT, lambda *_: window.close())
    signal.signal(signal.SIGTERM, lambda *_: window.close())
    window.show()
    try:
        app.exec()
    finally:
        window.exports.shutdown(wait=True, cancel_futures=False)
