from core.alarms import ALARM_DEFS, AlarmManager


def test_table_codes_consistent():
    """报警码首字母必须和等级一致，便于现场一眼看出严重程度。"""
    for code, d in ALARM_DEFS.items():
        assert code[0] == d.level, code


def test_raise_and_reset():
    m = AlarmManager()
    calls = []
    m.subscribe(lambda: calls.append(1))
    m.raise_("W103")
    m.raise_("E301", "断线")
    m.raise_("E301", "重复")          # 未复位前不重复
    m.raise_("I203")                  # 提示级只进历史
    assert set(m.active) == {"W103", "E301"}
    assert len(m.history) == 3
    assert m.highest_level() == "E"
    assert m.current_code() == 301
    m.reset()
    assert not m.active and m.current_code() == 0
    assert len(calls) == 4
