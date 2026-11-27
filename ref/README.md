# 官方参考资料

这些文件体积较大，不放进 git。新电脑上按下面的地址重新下载即可。

## 艾利特（放在 `ref/elite/`）
来源：https://www.eliterobots.com/download （下载中心）

| 文件 | 用途 |
|---|---|
| CS_CS620_V1.2.step | CS620 官方 3D 模型，`tools/step_to_links.py` 用它生成显示用的连杆网格 |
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
