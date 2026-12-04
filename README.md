# VisionGrasp 无序抓取-管梁螺母点焊项目

螺母点焊上料：Mech-Eye PRO M 相机（眼在手外）+ 艾利特 CS620 机械臂 + 三菱 FX5U PLC。
需求、方案和开发计划见 [docs/需求与方案.md](docs/需求与方案.md)（项目唯一的方案文件）。

## 环境
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 运行主程序
```powershell
.venv\Scripts\python.exe main.py
```
默认用**仿真机械臂**和**回放相机**，没有硬件也能运行。连真机：在"设置"页切换，或新建 `config/local.yaml`：
```yaml
robot:  {backend: elite,   host: 192.168.1.200}
camera: {backend: mecheye, ip: 192.168.1.100}
```

## 单独测试设备（不用启动主程序）
机械臂（先用只读命令确认通讯，再做运动类测试）：
```powershell
.venv\Scripts\python.exe tools\test_robot.py --host 192.168.1.200 info
.venv\Scripts\python.exe tools\test_robot.py --host 192.168.1.200 watch -t 10
.venv\Scripts\python.exe tools\test_robot.py --host 192.168.1.200 fk -t 20
.venv\Scripts\python.exe tools\test_robot.py --host 192.168.1.200 do 0 1 --tool
.venv\Scripts\python.exe tools\test_robot.py --host 192.168.1.200 jog 6 5
```
加 `--fake` 可连本机假控制器，检查程序本身。

相机：
```powershell
.venv\Scripts\python.exe tools\test_camera.py list
.venv\Scripts\python.exe tools\test_camera.py --ip 192.168.1.100 info
.venv\Scripts\python.exe tools\test_camera.py --ip 192.168.1.100 capture -n 3
```
结果保存在 `data/camera_test/`（.png、.ply、.npz）。加 `--scene 满箱` 则存进场景，供模拟环境使用。

## 模拟环境（没有硬件时）
1. 去现场拍照：`tools\test_camera.py --ip 相机IP capture -n 5 --scene 满箱`，或用 Mech-Eye Viewer 导出 .ply / .pcd + .png
2. 主程序“视觉”页：新建场景 → 导入文件（连着相机时直接点“拍照”）→ 选中场景点“用此场景进入模拟环境”
3. “设备”页点“拍照”，主界面依次显示场景里的数据

## 料框 ROI、拍照建模、抓取点
- 视觉页“框选 ROI”：在 2D 图上框住料框内部；“抓取点预览”：在料框里找电磁铁能吸的位置
- 工件库页（左侧导航“工件库”）：导入模型（STL / OBJ / PLY / PCD，可一次选多个）或“拍照建模…”（工件平放在空料框里拍一张，自动抠出工件）；“生成抓取点…”自动生成并保存
- 调整抓取点：“点选添加 / 点选移动”后在 3D 模型上单击左键，或输入坐标点“移到坐标”；手动放的点只吸到模型表面上，不做平面度检查
- Mech-Vision 工程里的工件模型在 `resource/workobject_library/<工件>/models/surface.ply`，可直接导入
- 详见方案第 5.4、5.5、5.7、5.8 节

## 碰撞检测、轨迹规划
- 主界面右侧“手动操作”：每次运动前检查整条路径，会撞就不动，3D 里把撞到的部位标红
- 主界面右侧“轨迹规划”：输入（或随机生成）料框里的 6D 抓取位姿 → 规划轨迹 → 3D 里看轨迹和路点 → 预演 → 逐点或连续执行
- 料框、放置位、电磁铁尺寸在 `config/system.yaml` 的 `scene.bin`、`scene.place`、`collision` 里改；详见方案 v0.19~v0.22

## 中英文界面
- 左侧导航栏底部的按钮切换中文 / English，选择会记住
- 英文词表在 `resources/i18n/en.json`（`"中文": "English"`）；界面上还有中文没翻到，就在里面补一行，不用改代码

## 识别方式（自研 / Mech-Vision）
- 视觉页“识别方式”下拉框切换，“识别测试”识别一次，3D 里显示每个工件的位姿（绿球 = 正、红球 = 反）
- Mech-Vision 走它的标准接口（TCP、ASCII，端口 50000），Mech-Vision 里的设置见方案第 13.3 节
- 没有 Mech-Vision 时：`.venv\Scripts\python.exe sim\fake_mechvision.py` 启动假服务端

## 自动测试
```powershell
.venv\Scripts\python.exe -m pytest
```

## 目录
| 目录 | 内容 |
|---|---|
| `app/` | 配置、日志、设备管理 |
| `core/` | 报警（以后加状态机、配方、抓取循环） |
| `robot/` | 运动学；`robot/elite/` 艾利特通讯（29999 / 30001 / 30004，纯 Python） |
| `vision/camera/` | 相机：Mech-Eye、回放 |
| `vision/matching/` | 识别：自研、Mech-Vision（标准接口） |
| `vision/` | `scenes.py` 场景管理，`parts.py` 工件库，`roi.py` 料框 ROI，`modeling.py` 拍照建模，`grasp.py` 抓取点 |
| `ui/` | 界面：主窗口、7 个页面、3D 场景 |
| `sim/` | 仿真机械臂、本机假控制器、假 Mech-Vision、合成料框场景 |
| `tools/` | 设备测试工具、机械臂网格转换、碰撞胶囊体拟合 |
| `tests/` | 自动测试 |
| `resources/robot/` | CS620 连杆网格（由 tools/urdf_to_links.py 从艾利特官方 ROS2 描述包生成） |
| `ref/` | 官方资料（不进 git，下载地址见 ref/README.md） |
