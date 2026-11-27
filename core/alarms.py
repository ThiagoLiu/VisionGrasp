"""报警码表和报警管理（对应方案第 11 节）。

等级：
- I 提示：只记录，不停机
- W 警告：当前循环结束后暂停，等确认
- E 故障：立即停止运动，需要复位
- F 严重：急停类，排查后才能复位

用法::
    alarms.raise_("E101", "192.168.1.100 无响应")   # 产生报警（同一个码未复位前不会重复产生）
    alarms.reset()                                   # 复位（清除所有可复位的报警）
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlarmDef:
    code: str        # 报警码，例如 E101
    level: str       # I / W / E / F
    name: str        # 名称
    cause: str       # 可能原因
    action: str      # 处理步骤


# 报警码表：码, 等级, 名称, 可能原因, 处理步骤
_TABLE = [
    # ---------------- 相机 / 视觉 ----------------
    ("E101", "E", "相机连接失败", "网线、IP 设置、相机电源", "检查相机指示灯；ping 相机 IP；确认电脑网口和相机同网段"),
    ("E102", "E", "采集超时或失败", "相机忙、网络丢包", "已自动重试 3 次仍失败；检查网线和交换机，重启相机"),
    ("W103", "W", "点云有效点过少", "曝光不合适、镜头脏、强光干扰", "检查参数组曝光；清洁镜头；遮挡外部强光"),
    ("E104", "E", "匹配后端不可用", "选了 Mech-Vision 后端但没插加密狗或服务未启动", "插好加密狗，或在设置里切回自研匹配"),
    ("E105", "E", "模板加载失败", "配方模板文件丢失或损坏", "在配方页重新建模，或从备份恢复"),
    ("W106", "W", "匹配无结果但箱内有料", "模板或参数不合适、料况特殊", "查看识别图，调整匹配参数"),
    ("I107", "I", "正反面分不清，已跳过", "正面、反面得分太接近", "无需处理；次数过多会升级为警告"),
    ("E108", "E", "标定数据缺失或无效", "未标定或标定文件损坏", "在标定页重新进行手眼标定"),
    # ---------------- 抓取 / 流程 ----------------
    ("W201", "W", "剩余工件全部无法抓取", "工件贴壁、被压住、倾角过大", "人工拨动料箱内工件后按继续"),
    ("W202", "W", "连续抓取失败", "抓取点不准、电磁铁故障、标定偏移", "检查电磁铁通断和标定精度"),
    ("I203", "I", "料箱已清空", "本箱工件已抓完", "更换料箱后由 PLC 换箱信号或界面按钮继续"),
    ("W204", "W", "料箱位置异常或未检测到料箱", "料箱放偏或没有放", "把料箱放回定位位置"),
    ("E205", "E", "放置干涉（入销碰撞）", "工件没对准定位销", "按放置异常流程处理（方案第 7 节）"),
    ("W206", "W", "人工报告放置异常", "操作员发现工件没卡到位", "按放置异常流程处理（方案第 7 节）"),
    ("E207", "E", "同一卡位连续放置异常", "示教点、放置补偿或标定有偏差", "检查该卡位示教点、补偿值和标定"),
    ("W208", "W", "配方不一致", "PLC 下发的配方号和界面当前配方不同", "确认料箱工件种类后重新下发配方"),
    ("W209", "W", "等待中转台空闲超时", "下游机械臂未离开或 PLC 信号异常", "检查下游设备和 PLC 信号 D104"),
    # ---------------- 机械臂 ----------------
    ("E301", "E", "机械臂连接断开", "网线、IP、控制柜状态", "检查网线和控制柜；确认 IP 与配置一致"),
    ("E302", "E", "机械臂未上电或未松闸", "控制柜未上电", "在设备页点上电，或在示教器上上电松闸"),
    ("F303", "F", "急停触发", "急停按钮被按下", "排查原因 → 松开急停 → 复位"),
    ("E304", "E", "保护停止或碰撞检测触发", "机械臂碰到障碍物", "查看碰撞位置，排除障碍后复位"),
    ("E305", "E", "目标点不可达", "逆解无解或超出关节范围", "检查示教点；选件阶段一般已过滤"),
    ("E306", "E", "运动超时", "机械臂未执行指令或被阻挡", "检查示教器是否有弹窗、是否在远程模式"),
    ("E307", "E", "机械臂控制器报警", "控制器内部报警", "查看示教器上的报警信息"),
    ("E308", "E", "远程控制模式未开启", "示教器处于本地模式", "在示教器上切换到远程控制模式"),
    ("E309", "E", "电磁铁 DO 写入失败", "IO 配置或接线问题", "在设备页手动开关电磁铁，检查接线"),
    # ---------------- PLC ----------------
    ("E401", "E", "PLC 通讯失败", "IP、端口、SLMP 设置", "检查网线；确认 GX Works3 已打开 SLMP 端口"),
    ("E402", "E", "PLC 心跳丢失", "PLC 停机或程序异常", "检查 PLC 运行状态"),
    ("W403", "W", "PLC 启动条件不满足", "未回原点或有报警未复位", "先回原点、复位报警，再启动"),
    # ---------------- 系统 ----------------
    ("W501", "W", "磁盘空间不足", "图像存档过多", "已自动清理旧存档；必要时手动清理 data 目录"),
    ("E502", "E", "配置文件错误", "配置文件格式错误或缺项", "恢复默认配置或从备份恢复"),
    ("E503", "E", "软件内部异常", "程序错误", "记录日志文件 data/logs，联系开发人员"),
]
ALARM_DEFS: dict[str, AlarmDef] = {row[0]: AlarmDef(*row) for row in _TABLE}


@dataclass
class ActiveAlarm:
    """一条正在生效（或已记录）的报警。"""
    definition: AlarmDef
    detail: str = ""                           # 本次发生的具体信息
    time: float = field(default_factory=time.time)


class AlarmManager:
    """报警管理：产生、复位、查询。界面和 PLC 通过 subscribe 注册回调接收变化。"""

    def __init__(self):
        self.active: dict[str, ActiveAlarm] = {}
        self.history: list[ActiveAlarm] = []
        self._listeners: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    def subscribe(self, callback: Callable[[], None]) -> None:
        """注册回调：报警有变化时调用（注意：可能在非界面线程中调用）。"""
        self._listeners.append(callback)

    def raise_(self, code: str, detail: str = "") -> None:
        """产生报警。提示级（I）只记录历史；同一个码在复位前不会重复产生。"""
        d = ALARM_DEFS.get(code) or ALARM_DEFS["E503"]
        with self._lock:
            if code in self.active:
                return
            a = ActiveAlarm(d, detail)
            self.history.append(a)
            if d.level != "I":
                self.active[code] = a
        log.log(logging.INFO if d.level == "I" else logging.ERROR, "报警 %s %s %s", code, d.name, detail)
        self._notify()

    def reset(self) -> None:
        """复位：清除全部生效中的报警（原因未排除的会在下次检测时重新产生）。"""
        with self._lock:
            self.active.clear()
        self._notify()

    def highest_level(self) -> str:
        """当前最高报警等级（无报警返回空字符串），状态机据此决定停机方式。"""
        order = "IWEF"
        levels = [a.definition.level for a in self.active.values()]
        return max(levels, key=order.index) if levels else ""

    def current_code(self) -> int:
        """上报 PLC 的报警码：取最高等级里最早发生的那条，转成数字（E101 → 101）。"""
        if not self.active:
            return 0
        top = self.highest_level()
        first = min((a for a in self.active.values() if a.definition.level == top), key=lambda a: a.time)
        return int(first.definition.code[1:])

    def _notify(self) -> None:
        for cb in self._listeners:
            try:
                cb()
            except Exception:  # 回调出错不能影响报警本身
                log.exception("报警回调异常")


alarms = AlarmManager()
