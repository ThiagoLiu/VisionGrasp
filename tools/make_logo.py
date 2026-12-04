"""生成 VisionGrasp 标志：resources/logo/ 下的 SVG、PNG、ICO。

用法：.venv/Scripts/python tools/make_logo.py [输出目录]

图标是一个小 3D 场景：上方的 3D 相机朝下照向料箱，夹爪从上方伸向被识别的工件。
所有物体用同一套视角和光照投影出来，所以透视、比例和明暗是一致的。
"""
import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "resources" / "logo"

# ---------------- 视角与光照 ----------------
VIEW_YAW = math.radians(-28)       # 绕竖直轴转，形成 3/4 视角
VIEW_TILT = math.radians(24)       # 俯视角
SCALE, CX, CY = 1.0, 130, 180     # 世界坐标 → 图标像素
LIGHT = (-0.45, 0.80, 0.55)        # 光源方向（视图空间，左上前方）


def norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


L = norm(LIGHT)
H = norm((L[0], L[1], L[2] + 1))   # 高光用的半角向量（观察方向为 +z）


def rot(p, ax, ay, az):
    """依次绕 x、y、z 轴旋转（弧度）。"""
    x, y, z = p
    c, s = math.cos(ax), math.sin(ax); y, z = y * c - z * s, y * s + z * c
    c, s = math.cos(ay), math.sin(ay); x, z = x * c + z * s, -x * s + z * c
    c, s = math.cos(az), math.sin(az); x, y = x * c - y * s, x * s + y * c
    return x, y, z


def to_view(p):
    return rot(rot(p, 0, VIEW_YAW, 0), VIEW_TILT, 0, 0)


def to_screen(p):
    x, y, _ = to_view(p)
    return CX + SCALE * x, CY - SCALE * y


# ---------------- 材质 ----------------
# 基色, 环境光, 漫反射, 高光强度, 高光锐度
MAT = {
    "graphite": ((66, 72, 82), 0.40, 0.70, 0.25, 18),
    "part":     ((132, 140, 152), 0.32, 0.78, 0.45, 30),
    "silver":   ((196, 203, 212), 0.38, 0.68, 0.75, 40),
    "dark":     ((46, 51, 60), 0.45, 0.65, 0.55, 36),
    "target":   ((64, 146, 255), 0.62, 0.55, 0.60, 30),
}


def shade(mat, n):
    base, amb, kd, ks, sh = MAT[mat]
    d = max(0.0, n[0] * L[0] + n[1] * L[1] + n[2] * L[2])
    sp = max(0.0, n[0] * H[0] + n[1] * H[1] + n[2] * H[2]) ** sh
    rgb = [min(255, int(c * (amb + kd * d) + 255 * ks * sp)) for c in base]
    return "#%02x%02x%02x" % tuple(rgb)


class Scene:
    """收集各物体的面，按图层和深度排序后输出 SVG。"""

    def __init__(self):
        self.faces = []   # (图层, 深度, svg)

    def _add(self, layer, pts_world, normal_world, mat):
        n = to_view(normal_world)
        if n[2] <= 0.01:                     # 背面不画
            return
        n = norm(n)
        depth = sum(to_view(p)[2] for p in pts_world) / len(pts_world)
        pts = " ".join("%.2f,%.2f" % to_screen(p) for p in pts_world)
        col = shade(mat, n)   # 描边与面同色，只为消除相邻面之间的缝
        self.faces.append((layer, depth, f'<polygon points="{pts}" fill="{col}" stroke="{col}"/>'))

    def box(self, layer, center, size, mat, r=(0, 0, 0)):
        """长方体。r 为绕 x/y/z 的旋转角（度）。"""
        ax, ay, az = (math.radians(a) for a in r)
        hx, hy, hz = (s / 2 for s in size)

        def w(p):
            q = rot(p, ax, ay, az)
            return tuple(q[i] + center[i] for i in range(3))
        V = [(x * hx, y * hy, z * hz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        for idx, n in [((4, 5, 7, 6), (1, 0, 0)), ((0, 2, 3, 1), (-1, 0, 0)),
                       ((2, 6, 7, 3), (0, 1, 0)), ((0, 1, 5, 4), (0, -1, 0)),
                       ((1, 3, 7, 5), (0, 0, 1)), ((0, 4, 6, 2), (0, 0, -1))]:
            self._add(layer, [w(V[i]) for i in idx], rot(n, ax, ay, az), mat)

    def cylinder(self, layer, center, radius, height, mat, r=(0, 0, 0), sides=28):
        """沿局部 y 轴的圆柱（用多棱柱近似）。"""
        ax, ay, az = (math.radians(a) for a in r)

        def w(p):
            q = rot(p, ax, ay, az)
            return tuple(q[i] + center[i] for i in range(3))
        ring = [(radius * math.cos(2 * math.pi * k / sides), radius * math.sin(2 * math.pi * k / sides))
                for k in range(sides)]
        h = height / 2
        for k in range(sides):
            (x0, z0), (x1, z1) = ring[k], ring[(k + 1) % sides]
            a = 2 * math.pi * (k + 0.5) / sides
            self._add(layer, [w((x0, -h, z0)), w((x1, -h, z1)), w((x1, h, z1)), w((x0, h, z0))],
                      rot((math.cos(a), 0, math.sin(a)), ax, ay, az), mat)
        self._add(layer, [w((x, h, z)) for x, z in ring], rot((0, 1, 0), ax, ay, az), mat)
        self._add(layer, [w((x, -h, z)) for x, z in reversed(ring)], rot((0, -1, 0), ax, ay, az), mat)

    def svg(self, layer):
        fs = sorted((f for f in self.faces if f[0] == layer), key=lambda f: f[1])
        return "".join(f[2] for f in fs)


# ---------------- 场景 ----------------
TARGET = (22, 27, 6)                     # 被抓取的工件中心
CAM_POS, CAM_TILT = (-58, 132, -6), 24   # 相机位置，以及向目标方向的倾角（度）


def build_scene():
    s = Scene()
    # 料箱：底板 + 四面墙。靠近观察者的墙放到前景层，挡住箱内工件的下半部分
    s.box("bin", (0, 2, 0), (156, 4, 104), "graphite")
    walls = [((0, 10, -49), (156, 20, 6)), ((0, 10, 49), (156, 20, 6)),
             ((-75, 10, 0), (6, 20, 92)), ((75, 10, 0), (6, 20, 92))]
    for c, size in walls:
        s.box("front" if to_view(c)[2] > 0 else "bin", c, size, "graphite")

    # 散乱工件：方块和短圆柱，随机姿态
    rnd = random.Random(7)
    spots = [(-52, -28), (-30, 10), (-50, 26), (-8, -30), (-12, 24), (44, -30), (54, 8),
             (36, 30), (-34, -6), (10, -6), (52, -12), (-60, 2), (24, 34), (-22, 36)]
    for i, (x, z) in enumerate(spots):
        y = 13 + rnd.uniform(0, 6)
        r = (rnd.uniform(-40, 40), rnd.uniform(0, 90), rnd.uniform(-40, 40))
        if i % 3 == 2:
            s.cylinder("parts", (x, y, z), 8, 16, "part", r, sides=20)
        else:
            s.box("parts", (x, y, z), (17, 17, 17), "part", r)
    s.box("target", TARGET, (20, 20, 20), "target", (12, 32, -8))

    # 夹爪：竖直向下，夹指张开在目标两侧；手臂向右上方伸出画面
    gx, gz = TARGET[0], TARGET[2]
    for dx in (-17, 17):
        s.box("gripper", (gx + dx, 62, gz), (5, 30, 14), "silver")
        s.box("gripper", (gx + dx * 0.94, 50, gz), (3, 6, 10), "dark")     # 夹指垫
    s.box("gripper", (gx, 84, gz), (48, 16, 22), "dark")
    s.cylinder("gripper", (gx, 96, gz), 13, 8, "silver")
    s.cylinder("gripper", (gx, 108, gz), 11, 16, "dark")
    s.cylinder("gripper", (gx, 119, gz), 13, 6, "silver")
    s.box("gripper", (gx + 30, 160, gz), (16, 100, 16), "silver", (0, 0, -36))

    # 3D 相机：长条机身，向目标倾斜朝下；顶部吊装杆伸出画面
    cx, cy, cz = CAM_POS
    tilt = (0, 0, CAM_TILT)

    def cam(p):
        q = rot(p, 0, 0, math.radians(CAM_TILT))
        return (q[0] + cx, q[1] + cy, q[2] + cz)
    s.box("camera", cam((0, 0, 0)), (78, 16, 30), "dark", tilt)
    for ex in (-44, 44):
        s.box("camera", cam((ex, 0, 0)), (10, 18, 32), "silver", tilt)
    s.box("camera", cam((0, 11, 0)), (26, 6, 18), "silver", tilt)
    s.box("camera", cam((0, 50, 0)), (5, 74, 5), "silver", tilt)
    return s, cam


def icon_body():
    s, cam = build_scene()
    # 光束：从相机底面投向目标
    a, b = to_screen(cam((-30, -8, 0))), to_screen(cam((30, -8, 0)))
    o = to_screen(cam((0, -8, 0)))
    t = to_screen(TARGET)
    spread = 34
    c, d = (t[0] + spread, t[1] + 6), (t[0] - spread, t[1] + 6)
    beam = "%.1f,%.1f %.1f,%.1f %.1f,%.1f %.1f,%.1f" % (*a, *b, *c, *d)

    return f'''
  <defs>
    <radialGradient id="bg" cx="128" cy="96" r="200" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#2c333d"/>
      <stop offset="0.6" stop-color="#151920"/>
      <stop offset="1" stop-color="#090b0e"/>
    </radialGradient>
    <linearGradient id="rim" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffffff" stop-opacity="0.28"/>
      <stop offset="0.5" stop-color="#ffffff" stop-opacity="0.05"/>
      <stop offset="1" stop-color="#ffffff" stop-opacity="0.12"/>
    </linearGradient>
    <linearGradient id="beam" gradientUnits="userSpaceOnUse" x1="{o[0]:.1f}" y1="{o[1]:.1f}" x2="{t[0]:.1f}" y2="{t[1]:.1f}">
      <stop offset="0" stop-color="#8cc8ff" stop-opacity="0.55"/>
      <stop offset="1" stop-color="#3d8bff" stop-opacity="0.08"/>
    </linearGradient>
    <radialGradient id="halo" cx="{t[0]:.1f}" cy="{t[1]:.1f}" r="70" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#3d8bff" stop-opacity="0.45"/>
      <stop offset="1" stop-color="#3d8bff" stop-opacity="0"/>
    </radialGradient>
    <filter id="blur6" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6"/></filter>
    <filter id="blur2" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2"/></filter>
    <clipPath id="clip"><rect width="256" height="256" rx="58"/></clipPath>
  </defs>

  <!-- 底板：石墨金属铭牌 -->
  <rect width="256" height="256" rx="58" fill="url(#bg)"/>
  <rect x="7" y="7" width="242" height="242" rx="51" fill="none" stroke="#ffffff" stroke-opacity="0.06"/>
  <ellipse cx="{CX}" cy="{CY + 26}" rx="100" ry="22" fill="#000" opacity="0.6" filter="url(#blur6)"/>

  <g clip-path="url(#clip)" stroke-linejoin="round">
    <g stroke-width="0.5">{s.svg("bin")}{s.svg("parts")}</g>
    <rect width="256" height="256" fill="url(#halo)"/>
    <polygon points="{beam}" fill="url(#beam)"/>
    <g stroke-width="0.5">{s.svg("target")}</g>
    <g stroke-width="0.5">{s.svg("front")}</g>
    <g stroke-width="0.5">{s.svg("gripper")}{s.svg("camera")}</g>
  </g>

  <!-- 识别瞄准环（细线） -->
  <g fill="none" stroke="#9ccfff" stroke-width="1.1" opacity="0.9">
    <circle cx="{t[0]:.1f}" cy="{t[1]:.1f}" r="21"/>
    <path d="M{t[0]-27:.1f} {t[1]:.1f} h8 M{t[0]+19:.1f} {t[1]:.1f} h8 M{t[0]:.1f} {t[1]-27:.1f} v8 M{t[0]:.1f} {t[1]+19:.1f} v8"/>
  </g>

  <!-- 边缘倒角高光 -->
  <rect x="1" y="1" width="254" height="254" rx="57" fill="none" stroke="url(#rim)" stroke-width="2"/>
'''


def icon_svg():
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">\n'
            '  <!-- VisionGrasp 图标（由 tools/make_logo.py 生成，勿手改） -->'
            + icon_body() + "</svg>\n")


def wide_svg(with_icon=True):
    icon = f'<g transform="translate(24 24) scale(0.59375)">{icon_body()}</g>' if with_icon else ""
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 200" width="660" height="200">
  <!-- 横版标志（由 tools/make_logo.py 生成，勿手改） -->
  <defs>
    <linearGradient id="wbg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1f242c"/><stop offset="1" stop-color="#13161b"/>
    </linearGradient>
    <linearGradient id="grasp" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#8cc4ff"/><stop offset="1" stop-color="#3d8bff"/>
    </linearGradient>
    <linearGradient id="word" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#c9d0d8"/>
    </linearGradient>
  </defs>
  <rect width="660" height="200" fill="url(#wbg)"/>
  {icon}
  <text x="210" y="106" font-family="Segoe UI Semibold, Segoe UI, sans-serif" font-size="64" font-weight="600"
        letter-spacing="0.5" fill="url(#word)">Vision<tspan fill="url(#grasp)">Grasp</tspan></text>
  <rect x="213" y="126" width="36" height="1.5" fill="#8cc4ff"/>
  <text x="260" y="134" font-family="Microsoft YaHei UI, Microsoft YaHei, sans-serif" font-size="20"
        letter-spacing="7" fill="#8b95a3">3D 视觉无序抓取系统</text>
</svg>
'''


def export(out=OUT):
    from PySide6.QtCore import Qt, QByteArray, QRectF
    from PySide6.QtGui import QImage, QPainter, QGuiApplication, QPainterPath
    from PySide6.QtSvg import QSvgRenderer
    from PIL import Image

    app = QGuiApplication.instance() or QGuiApplication([])

    def render(svg, w, h):
        img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        QSvgRenderer(QByteArray(svg.encode("utf-8"))).render(p)
        p.end()
        return img

    def icon_png(size):
        """Qt 渲染 SVG 时 clipPath 不可靠，渲染后再把圆角外的像素清成透明。"""
        img = render(icon_svg(), size, size)
        full, rounded = QPainterPath(), QPainterPath()
        full.addRect(0, 0, size, size)
        r = size * 58 / 256
        rounded.addRoundedRect(0, 0, size, size, r, r)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        p.setCompositionMode(QPainter.CompositionMode_Clear)
        p.fillPath(full.subtracted(rounded), Qt.black)
        p.end()
        return img

    out.mkdir(parents=True, exist_ok=True)
    (out / "logo.svg").write_text(icon_svg(), encoding="utf-8")
    (out / "logo_wide.svg").write_text(wide_svg(), encoding="utf-8")
    icon_png(512).save(str(out / "logo_512.png"))
    icon_png(256).save(str(out / "logo_256.png"))

    wide = render(wide_svg(with_icon=False), 1320, 400)
    p = QPainter(wide)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    p.drawImage(QRectF(48, 48, 304, 304), icon_png(608))
    p.end()
    wide.save(str(out / "logo_wide.png"))

    Image.open(out / "logo_512.png").save(
        out / "logo.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("已导出到", out)


if __name__ == "__main__":
    import sys
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
