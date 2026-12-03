# 官方参考资料

这些文件体积较大，不放进 git。新电脑上按下面的地址重新下载即可。

## 艾利特（放在 `ref/elite/`）
来源：https://www.eliterobots.com/download （下载中心）

| 文件 | 用途 |
|---|---|
| Elite_Robots_CS_ROS2_Description-humble/ | 官方 ROS2 描述包（github.com/Elite-Robots/Elite_Robots_CS_ROS2_Description，humble 分支）。`tools/urdf_to_links.py` 用里面的 CS620 外观网格生成显示用的连杆网格；`tools/fit_capsules.py` 用碰撞网格（`meshes/cs620/collision`）拟合碰撞检测用的胶囊体；关节限位取自 `config/cs620/joint_limits.yaml` |
| Elite_Robots_CS_SDK_Python-main/ | 官方 Python SDK 源码（要编译，我们不用，只作通讯协议对照） |
| CS_CS620_V1.2.step | CS620 官方 STEP 模型（备查） |
| CS_UserManual_CS620_B1_Ver2.16.1.pdf | 用户手册：DH 参数（表 2-1）、末端 IO 规格、3.9 节通讯协议 |
| CS_ScriptManual_Ver2.16.1.pdf | 脚本手册：movej / movel / IO / 寄存器等脚本指令 |
| CS_EliRobotDashboardTutorial_Ver2.16.1.pdf | Dashboard（29999 端口）命令手册 |
| CS_CS620_WorkingRange_V1.2.pdf | 工作范围图 |
| CS620_CS625_ToolFlange.pdf | 末端法兰尺寸 |

RTSI（30004 端口）报文格式参考艾利特开源 C++ SDK（MIT 许可）：
https://github.com/Elite-Robots/Elite_Robots_CS_SDK （`source/Rtsi/`、`doc/API/cn/RTSI.cn.md`）

## 梅卡曼德（放在 `ref/mecheye_python_samples/`）
```
git clone --depth 1 https://github.com/MechMindRobotics/mecheye_python_samples ref/mecheye_python_samples
```

## 梅卡 Mech-Vision SDK（放在 `ref/mechvision_sdk_python/`）
Mech-Vision 2.2.1 自带的 `mmind_vision` 1.0.0（wheel、文档、示例）。它是 Mech-Vision 软件的客户端，不是相机 SDK，需要加密狗，只给可选的 Mech-Vision 匹配后端用。相机用的是 Mech-Eye API（`pip install MechEyeAPI`）。
