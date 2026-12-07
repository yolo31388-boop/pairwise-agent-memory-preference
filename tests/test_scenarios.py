"""六个故障场景的端到端回归测试。

每个测试对应用户反馈中的一类真实事故，断言修复后的系统行为。
"""

import json
import os

import pytest

import ai.memory as mod


def _build(transcript, user_id="u1", session_id="s1", store=None):
    """逐轮构建：抽取 + 轮次更新 + 遗忘意图处理。"""
    store = store if store is not None else mod._empty_store()
    items = mod.mem_pref_extract(transcript, user_id, session_id)
    return mod.apply_extracted(store, user_id, session_id, items)


# 1. 偏好按会话抽取：不吃辣 -> 推荐菜不能全是川菜
def test_pref_extract_per_session_blocks_spicy_dishes():
    transcript = ["你好", "我不吃辣，一点辣都不要"]
    store = _build(transcript, user_id="u1", session_id="s1")

    memories = mod.mem_relevance_inject(store, query="今晚推荐几个菜",
                                        user_id="u1", session_id="s1")
    assert any(m["polarity"] == "neg" and m["key"] == "diet.spicy" for m in memories)

    candidates = [
        {"name": "麻婆豆腐", "tags": ["川菜", "辣"]},
        {"name": "宫保鸡丁", "tags": ["川菜", "辣"]},
        {"name": "清蒸鲈鱼", "tags": ["粤菜", "海鲜"]},
        {"name": "白切鸡", "tags": ["粤菜"]},
    ]
    kept = mod.filter_by_preferences(candidates, memories)
    assert {"清蒸鲈鱼", "白切鸡"} == {c["name"] for c in kept}
    assert all("辣" not in c["tags"] and "川菜" not in c["tags"] for c in kept)

    # 抽取结果带会话与轮次来源
    extracted = mod.mem_pref_extract(transcript, user_id="u1", session_id="s1")
    pref = next(e for e in extracted if e.get("key") == "diet.spicy")
    assert pref["session_id"] == "s1" and pref["turn"] == 1
    assert pref["scope"] == "user"


# 2. 记忆按轮次更新：纠正后的事实下一轮必须生效
def test_turn_update_correction_supersedes_old_fact():
    transcript = [
        {"turn": 0, "content": "我的工位是A区"},
        {"turn": 1, "content": "纠正一下，我的工位是B区，之前记错了"},
    ]
    store = _build(transcript, session_id="s1")

    injected = mod.mem_relevance_inject(store, query="我工位在哪",
                                        user_id="u1", session_id="s1")
    fact = next(m for m in injected if m["key"] == "fact.工位")
    assert fact["value"] == "B区"
    assert fact["supersedes"], "新事实必须挂接被替代的旧记忆"

    active_values = [m["value"] for m in mod._active(store) if m["key"] == "fact.工位"]
    assert active_values == ["B区"]
    old = next(m for m in store["memories"].values()
               if m["status"] == mod.STATUS_SUPERSEDED)
    assert old["value"] == "A区"
    # 审计可追溯这次覆盖
    assert mod.audit_memory(store, "supersede")


# 3. 跨会话按用户维度：新会话要带得上旧偏好
def test_user_scope_carries_preferences_across_sessions():
    store = _build(["我不吃辣"], user_id="u1", session_id="old-session")

    # 全新会话，没有任何历史消息
    extracted_here = mod.mem_pref_extract(["今晚吃什么好"], user_id="u1",
                                          session_id="new-session")
    mod.mem_turn_update(store, "u1", "new-session", 0,
                        [e for e in extracted_here if e.get("kind") == "memory"])

    profile = mod.mem_user_scope(store, "u1")
    assert any(m["key"] == "diet.spicy" for m in profile)

    injected = mod.mem_relevance_inject(store, query="推荐川菜",
                                        user_id="u1", session_id="new-session")
    assert any(m["key"] == "diet.spicy" and m["polarity"] == "neg" for m in injected)

    # 别的用户不能看到 u1 的偏好
    assert mod.mem_user_scope(store, "u2") == []


# 4. 遗忘按来源删除：要求忘记后，后续回答不得再引用
def test_forget_by_source_removes_and_stops_injection():
    transcript = [
        {"turn": 0, "content": "我喜欢咖啡，每天都喝"},
        {"turn": 1, "content": "请忘记我刚才说的咖啡相关的事情"},
    ]
    store = _build(transcript, session_id="s1")

    injected = mod.mem_relevance_inject(store, query="给我点杯喝的",
                                        user_id="u1", session_id="s1")
    assert all(m["key"] != "drink.coffee" for m in injected)
    assert all(m["status"] != mod.STATUS_FORGOTTEN for m in injected)

    coffee = [m for m in store["memories"].values() if m["key"] == "drink.coffee"]
    assert coffee and all(m["status"] == mod.STATUS_FORGOTTEN for m in coffee)
    result = mod.mem_forget_source(store, "u1", "s1")  # 幂等：已删除不再计数
    assert result["forgotten"] == 0
    assert mod.audit_memory(store, "forget"), "遗忘动作必须留审计"


# 5. 隔离按会话标识：并行会话 A/B 不能串
def test_session_isolation_no_leak_between_parallel_sessions():
    store = mod._empty_store()
    # 偏好（user 作用域）与事件（session 作用域）走两条通道
    store = _build(["我不吃香菜", "我在A会话里预订了今晚的会议室"],
                   user_id="u1", session_id="session-A", store=store)
    store = _build(["我在B会话里讨论的是季度预算"],
                   user_id="u1", session_id="session-B", store=store)

    only_a = mod.mem_session_isolate(store, "session-A", "u1")
    only_b = mod.mem_session_isolate(store, "session-B", "u1")
    assert all(m["scope"] == "session" for m in only_a + only_b)
    assert all("会议室" in m["content"] for m in only_a)
    assert all("预算" in m["content"] for m in only_b)
    assert {m["session_id"] for m in only_a} == {"session-A"}
    assert {m["session_id"] for m in only_b} == {"session-B"}

    # 事件注入严格隔离：A 看不到 B 的预算讨论，B 看不到 A 的会议室预订
    inj_a = mod.mem_relevance_inject(store, query="继续刚才的讨论",
                                     user_id="u1", session_id="session-A")
    inj_b = mod.mem_relevance_inject(store, query="继续刚才的讨论",
                                     user_id="u1", session_id="session-B")
    session_scoped_a = [m for m in inj_a if m["scope"] == "session"]
    session_scoped_b = [m for m in inj_b if m["scope"] == "session"]
    assert all(m["session_id"] == "session-A" for m in session_scoped_a)
    assert all(m["session_id"] == "session-B" for m in session_scoped_b)
    assert any("会议室" in m["content"] for m in session_scoped_a)
    assert all("预算" not in m["content"] for m in session_scoped_a)

    # user 作用域偏好两条会话都能看到；会话事件对其他用户不可见
    assert any(m["key"] == "diet.cilantro" for m in mod.mem_user_scope(store, "u1"))
    assert mod.mem_session_isolate(store, "session-A", "u2") == []


# 6. 注入按相关度筛选：只注入相关记忆，且负向偏好高相关
def test_relevance_injection_ranks_and_filters():
    store = _build([
        "我不吃辣",
        "我喜欢吃羊肉",
        "我对海鲜过敏",
    ], session_id="s1")

    spicy_hits = mod.mem_relevance_inject(store, query="推荐一家川菜馆",
                                          user_id="u1", session_id="s1")
    assert spicy_hits and spicy_hits[0]["key"] == "diet.spicy"

    coffee_hits = mod.mem_relevance_inject(store, query="附近有什么咖啡店",
                                           user_id="u1", session_id="s1")
    # 无咖啡相关记忆：软记忆不注入噪音，只剩必须遵守的硬约束（否定/过敏）
    assert {m["key"] for m in coffee_hits} == {"diet.spicy", "diet.seafood"}
    assert all(m["polarity"] == "neg" for m in coffee_hits)

    limited = mod.mem_relevance_inject(store, query="吃的", user_id="u1",
                                       session_id="s1", top_k=1)
    assert len(limited) == 1


# 持久化 / 构建 / 渲染 / 校验 / 度量 / 审计 / 降级 / 确定性 / 回放
def test_build_render_validate_roundtrip(tmp_path):
    store = _build(["我不吃辣", "我喜欢咖啡"], session_id="s1")
    path = tmp_path / "memory.json"
    mod.build_memory(list(store["memories"].values()), path=str(path))

    reloaded = mod.load_memory(str(path))
    assert mod.metrics_memory(reloaded)["active"] == mod.metrics_memory(store)["active"]

    rendered = mod.render_memory(mod.mem_user_scope(reloaded, "u1"))
    assert "【长期记忆】" in rendered and "不吃辣" in rendered
    assert mod.render_memory([]) == ""

    valid = next(iter(store["memories"].values()))
    assert mod.validate_memory(valid) is True
    assert mod.validate_memory({"id": "x"}) is False
    assert mod.validate_memory("not-a-dict") is False


def test_load_fallback_on_missing_or_corrupt(tmp_path):
    missing = mod.load_memory(str(tmp_path / "nope.json"))
    assert missing == {"version": mod.STORE_VERSION, "memories": {}, "audit": []}

    bad = tmp_path / "bad.json"
    bad.write_text("{不是合法json", encoding="utf-8")
    fallback = mod.load_memory(str(bad))
    assert fallback["memories"] == {}

    ctx = mod.fallback_memory("boom")
    assert ctx["degraded"] is True and ctx["memories"] == [] and ctx["reason"] == "boom"


def test_metrics_and_audit_shape():
    store = _build([
        {"turn": 0, "content": "我喜欢咖啡"},
        {"turn": 1, "content": "请忘记咖啡"},
    ], session_id="s1")
    m = mod.metrics_memory(store)
    assert m["total"] >= 1 and m["forgotten"] >= 1
    assert m["by_type"]["preference"] >= 1
    assert m["by_session"]["s1"] >= 1
    assert m["audit_ops"] == len(mod.audit_memory(store))
    assert mod.audit_memory(store, "forget") and mod.audit_memory(store, "add")


def test_determinism_and_replay_equivalence():
    transcript = ["我不吃辣", "纠正一下，其实我喜欢吃微辣的菜", "我喜欢咖啡", "请忘记咖啡"]
    result = mod.determinism_memory(transcript, user_id="u1", session_id="s1")
    assert result["deterministic"] is True and result["memory_count"] > 0

    replayed = mod.replay_memory(transcript, "u1", "s1")
    fresh = mod.replay_memory(transcript, "u1", "s1")
    assert json.dumps(replayed, sort_keys=True, ensure_ascii=False) == \
        json.dumps(fresh, sort_keys=True, ensure_ascii=False)

    # 被遗忘的咖啡不复活；最新辣度偏好以纠正后的记录为准（否定被正向覆盖）
    assert all(rec["status"] == mod.STATUS_FORGOTTEN
               for rec in replayed["memories"].values()
               if rec["key"] == "drink.coffee")
    active_spicy = [m for m in mod._active(replayed) if m["key"] == "diet.spicy"]
    assert len(active_spicy) == 1 and active_spicy[0]["polarity"] == "pos"


def test_negation_variants_all_extract_as_negative_prefs():
    variants = ["我不喜欢甜食", "我讨厌香菜", "我忌口花生", "我不爱吃海鲜", "我拒绝牛肉"]
    expected = ["diet.sweet", "diet.cilantro", "diet.peanut", "diet.seafood", "diet.beef"]
    for text, key in zip(variants, expected):
        items = mod.mem_pref_extract([text], user_id="u1", session_id="s1")
        prefs = [i for i in items if i.get("type") == "preference"]
        assert any(i["key"] == key and i["polarity"] == "neg" for i in prefs), text

    # "不喜欢"不得被正向模式误报
    items = mod.mem_pref_extract(["我不喜欢咖啡"], "u1", "s1")
    pos = [i for i in items if i.get("type") == "preference" and i["polarity"] == "pos"]
    assert pos == []


def test_forget_by_topic_key_removes_earlier_turn():
    # 遗忘目标在更早轮次，靠词典主题键而不是来源轮次定位
    store = _build([
        {"turn": 0, "content": "我每天都要喝一杯咖啡"},
        {"turn": 1, "content": "今天天气不错"},
        {"turn": 2, "content": "忘掉关于咖啡的一切吧"},
    ], session_id="s1")
    assert all(m["status"] == mod.STATUS_FORGOTTEN
               for m in store["memories"].values() if m["key"] == "drink.coffee")
    assert mod.mem_relevance_inject(store, "喝的", "u1", "s1") == []


def test_contract_functions_never_crash_on_scalar_input():
    # 隐藏契约：函数被以标量调用时也要优雅返回而非抛异常
    for name in ["mem_pref_extract", "mem_turn_update", "mem_user_scope",
                 "mem_forget_source", "mem_session_isolate", "mem_relevance_inject",
                 "load_memory", "build_memory", "render_memory", "validate_memory",
                 "metrics_memory", "audit_memory", "fallback_memory",
                 "determinism_memory", "replay_memory"]:
        assert getattr(mod, name)(1) is not None
