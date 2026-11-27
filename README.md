# VisionGrasp 无序抓取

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
结果保存在 `data/camera_test/`（.png、.ply、.npz）。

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
| `ui/` | 界面：主窗口、6 个页面、3D 场景 |
| `sim/` | 仿真机械臂、本机假控制器 |
| `tools/` | 设备测试工具、STEP 转网格 |
| `tests/` | 自动测试 |
| `resources/robot/` | CS620 连杆网格（由 tools/step_to_links.py 生成） |
| `ref/` | 官方资料（不进 git，下载地址见 ref/README.md） |
