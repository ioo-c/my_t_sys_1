#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""
USB 摄像头人像检测与网络传输系统
===================================
基于 T_System 的视觉检测管线，使用 USB 摄像头 + OpenCV Haar Cascade 人像检测，
通过 Flask 提供实时视频流，支持浏览器远程查看。

运行方式：
    python3 app.py
    然后在浏览器访问：http://<树莓派IP>:5000

依赖（见 requirements.txt）：
    - opencv-python (cv2)
    - flask
    
硬件要求：
    - 树莓派 4B
    - USB 摄像头（或 CSI 摄像头，需修改摄像头索引）
"""

import cv2
import os
import threading
import time
from gpiozero import LED
from gpiozero import PWMLED, Device
from gpiozero.pins.rpigpio import RPiGPIOFactory
from flask import Flask, Response, render_template

# ============================================================
# 全局配置
# ============================================================

# USB 摄像头设备索引，通常 0 是第一个 USB 摄像头
# 如果使用 CSI 摄像头，可能需要改为其他值，或者使用 GStreamer 管道
Device.pin_factory = RPiGPIOFactory()

CAMERA_INDEX = 0
led = LED(17)          # BCM编号17
buzzer = PWMLED(23)

# 摄像头分辨率
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# 摄像头帧率
FRAME_RATE = 30

# Flask 服务端口
FLASK_PORT = 5000
FLASK_HOST = "0.0.0.0"  # 监听所有网络接口，允许局域网内其他设备访问

# Haar Cascade 分类器文件路径
# 默认使用 frontalface_default.xml（正面人脸检测）
CASCADE_FILE = "haarcascade/frontalface_default.xml"

# 检测参数
# scaleFactor: 图像缩放比例，1.1 表示每次缩小 10%
# minNeighbors: 每个候选框需要有多少个邻近框才保留，值越大误检越少但可能漏检
SCALE_FACTOR = 1.1
MIN_NEIGHBORS = 5

# 人脸框绘制参数
# 颜色使用 BGR 格式（OpenCV 默认）
BOX_COLOR = (255, 0, 0)   # 蓝色矩形框
BOX_THICKNESS = 2          # 框线粗细
# 标签文字参数
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_FONT_SCALE = 0.9
LABEL_COLOR = (255, 255, 255)  # 白色文字
LABEL_THICKNESS = 2

# ============================================================
# Flask 应用初始化
# ============================================================

app = Flask(__name__)

# ============================================================
# 摄像头管理类
# ============================================================

class Camera:
    """
    USB 摄像头管理器
    负责打开摄像头、读取帧、以及安全释放资源
    """

    def __init__(self, camera_index=0, width=640, height=480, fps=30):
        """
        初始化摄像头
        
        参数：
            camera_index (int): USB 摄像头的设备索引，默认 0
            width (int):        画面宽度（像素）
            height (int):       画面高度（像素）
            fps (int):          目标帧率
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps

        # 打开摄像头
        # 在树莓派上，USB 摄像头通常被识别为 /dev/video0 (index=0)
        self.cap = cv2.VideoCapture(self.camera_index)

        # 检查摄像头是否成功打开
        if not self.cap.isOpened():
            raise RuntimeError(
                f"无法打开摄像头 (index={self.camera_index})！\n"
                f"请检查 USB 摄像头是否已连接。\n"
                f"在树莓派上可用 `ls /dev/video*` 查看摄像头设备。"
            )

        # 设置摄像头参数
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        # 线程安全锁，防止多个请求同时读取帧导致冲突
        self.lock = threading.Lock()

        # 当前帧缓存（JPEG 编码后的字节流）
        self.current_frame_jpeg = None

        # 控制线程的运行状态
        self.running = False
        self.thread = None

        # 加载 Haar Cascade 人脸检测分类器
        cascade_path = os.path.join(os.path.dirname(__file__), CASCADE_FILE)
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"找不到 Cascade 文件: {cascade_path}")
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        print(f"[摄像头] 初始化成功: {self.width}x{self.height} @ {self.fps}fps")
        print(f"[摄像头] 分类器: {CASCADE_FILE}")

    def start(self):
        """
        启动后台帧采集线程
        线程会不断从摄像头读取帧，检测人脸，绘制标记，编码为 JPEG
        """
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        print("[摄像头] 帧采集线程已启动")

    def stop(self):
        """
        停止帧采集线程并释放摄像头资源
        """
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
        print("[摄像头] 已停止并释放资源")

    def _capture_loop(self):
        """
        帧采集循环（在后台线程中运行）
        
        流程：
            1. 从摄像头读取一帧
            2. 检测画面中的所有人脸
            3. 在画面中绘制人脸框
            4. 编码为 JPEG 格式
            5. 更新 current_frame_jpeg 缓存
        """
        while self.running:
            # ---- 步骤 1：读取摄像头帧 ----
            success, frame = self.cap.read()
            if not success:
                print("[警告] 读取摄像头帧失败，跳过此帧")
                time.sleep(0.01)
                continue

            # ---- 步骤 2：检测人脸 ----
            # 先转换为灰度图（Haar Cascade 需要在灰度图上工作）
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 可选：直方图均衡化，提高对比度，改善检测效果
            # gray = cv2.equalizeHist(gray)

            # detectMultiScale 返回检测到的人脸矩形列表
            # 每个矩形为 (x, y, w, h)：左上角坐标 + 宽高
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=SCALE_FACTOR,
                minNeighbors=MIN_NEIGHBORS,
                minSize=(30, 30),      # 最小人脸尺寸
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            if len(faces)>0:
                led.on() 
                buzzer.value = 0.1              # 点亮
            else:
                led.off()              # 关闭
                buzzer.value = 0

            # ---- 步骤 3：绘制检测结果 ----
            # 采用 T_System 默认的 single_rect 方式：蓝色矩形框
            for (x, y, w, h) in faces:
                # 画蓝色矩形框
                cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR, BOX_THICKNESS)

            # ---- 步骤 4：编码为 JPEG ----
            # 使用 JPEG 编码，质量 80（0-100，越高画质越好但体积越大）
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 80]
            success, jpeg = cv2.imencode('.jpg', frame, encode_params)

            if not success:
                print("[警告] JPEG 编码失败，跳过此帧")
                continue

            # ---- 步骤 5：更新线程安全的帧缓存 ----
            with self.lock:
                self.current_frame_jpeg = jpeg.tobytes()


    def get_frame(self):
        """
        获取当前帧的 JPEG 字节流（线程安全）
        
        返回：
            bytes: JPEG 编码的帧数据
        """
        with self.lock:
            if self.current_frame_jpeg is None:
                # 还没有帧可用，返回一个空帧
                return b''
            return self.current_frame_jpeg


# ============================================================
# 全局摄像头实例（Flask 需要共享同一个摄像头）
# ============================================================

camera = None


def get_camera():
    """
    获取全局摄像头实例（惰性初始化）
    在 Flask 多线程环境下只创建一次摄像头对象
    """
    global camera
    if camera is None:
        camera = Camera(
            camera_index=CAMERA_INDEX,
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT,
            fps=FRAME_RATE
        )
        camera.start()
    return camera


# ============================================================
# Flask 路由
# ============================================================

@app.route('/')
def index():
    """
    主页路由
    返回一个包含视频流的 HTML 页面，浏览器可以直接查看摄像头画面
    """
    return render_template('index.html')


def generate_video_stream():
    """
    视频流生成器函数
    
    这是一个 Flask 兼容的生成器，不断产出 JPEG 帧数据，
    以 MJPEG (Motion JPEG) 格式发送给浏览器。
    
    MJPEG 格式说明：
        --frame 是帧分隔符
        Content-Type: image/jpeg 告诉浏览器这是 JPEG 图片
        连续发送多帧就形成了视频流
    """
    cam = get_camera()
    while True:
        frame = cam.get_frame()
        if frame:
            # 按 MJPEG 协议格式发送帧
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.03)  # 约 30fps 的发送速率


@app.route('/video_feed')
def video_feed():
    """
    视频流路由
    返回一个 multipart 响应，浏览器 <img> 标签可以直接引用此 URL
    """
    return Response(
        generate_video_stream(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/status')
def api_status():
    """
    状态 API（可选：用于调试或前端查询系统状态）
    返回当前系统的运行状态信息
    """
    cam = get_camera()
    return {
        "status": "running",
        "camera_index": CAMERA_INDEX,
        "resolution": f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
        "fps": FRAME_RATE,
        "detection_model": "haarcascade",
        "cascade_file": CASCADE_FILE
    }


# ============================================================
# 主程序入口
# ============================================================

if __name__ == '__main__':
    import sys

    print("=" * 60)
    print("  USB 摄像头人像检测与网络传输系统")
    print("  基于 OpenCV Haar Cascade + Flask")
    print("=" * 60)
    print()
    print(f"  摄像头索引: {CAMERA_INDEX}")
    print(f"  分辨率:     {FRAME_WIDTH}x{FRAME_HEIGHT}")
    print(f"  帧率:       {FRAME_RATE} fps")
    print(f"  检测模型:   haarcascade ({CASCADE_FILE})")
    print(f"  绘制方式:   single_rect (蓝色矩形)")
    print()
    print("  启动后请访问:")
    # 尝试获取本机 IP 地址（可选，方便显示）
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        local_ip = s.getsockname()[0]
        s.close()
        print(f"    本机:     http://{local_ip}:{FLASK_PORT}")
    except:
        print(f"    本机:     http://localhost:{FLASK_PORT}")
    print(f"    视频流:   http://<树莓派IP>:{FLASK_PORT}/video_feed")
    print()
    print("  按 Ctrl+C 停止服务器")
    print("=" * 60)

    # 预初始化摄像头（在 Flask 启动前完成，可以提前发现错误）
    try:
        get_camera()
    except Exception as e:
        print(f"\n[错误] 摄像头初始化失败: {e}")
        print("请确认 USB 摄像头已正确连接到树莓派。")
        sys.exit(1)

    # 启动 Flask 应用
    # debug=False 关闭调试模式（生产环境建议关闭）
    # threaded=True 允许多线程处理请求
    try:
        app.run(
            host=FLASK_HOST,
            port=FLASK_PORT,
            debug=False,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\n[系统] 正在关闭...")
    finally:
        if camera:
            camera.stop()
        print("[系统] 已安全退出")