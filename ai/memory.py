"""会话记忆与偏好注入核心模块。

针对六类故障的设计对策
----------------------------------
1. 偏好按会话抽取 -> :func:`mem_pref_extract`
   只从指定会话的轮次中抽取，每条记忆都携带来源 ``(session_id, turn, message_id)``。
2. 记忆按轮次更新 -> :func:`mem_turn_update`
   逐轮 upsert：同一身份键的新记忆会把旧记忆置为 ``superseded``，
   因此"纠正后的事实"在下一轮一定生效，不会再引用旧值。
3. 跨会话按用户维度 -> :func:`mem_user_scope`
   偏好类记忆 ``scope="user"``，按 ``user_id`` 归属，新会话能带上同一用户的历史偏好；
   会话内事件类记忆 ``scope="session"``，不跨会话流动。
4. 遗忘按来源删除 -> :func:`mem_forget_source`
   按来源（会话 / 轮次 / 消息 / 内容关键词）墓碑化（``status="forgotten"``），
   被遗忘的记忆永远不会再被注入，删除动作留审计痕迹。
5. 隔离按会话标识 -> :func:`mem_session_isolate`
   每条记忆带 ``session_id``；会话 A 永远读不到会话 B 的 session 作用域记忆，
   两个并行会话不会串。
6. 注入按相关度筛选 -> :func:`mem_relevance_inject`
   只在"该用户 user 作用域 + 当前会话 session 作用域"的活跃记忆里做相关度打分，
   按分数取 top_k；负向偏好（如"不吃辣"）对川菜类查询是高相关，必须注入。

所有核心路径不依赖墙钟、ID 由内容哈希生成，结果可确定性复现
（见 :func:`determinism_memory` / :func:`replay_memory`）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional

STORE_VERSION = 1

# 记忆状态
STATUS_ACTIVE = "active"
STATUS_SUPERSEDED = "superseded"
STATUS_FORGOTTEN = "forgotten"

# 记忆作用域
SCOPE_USER = "user"
SCOPE_SESSION = "session"

# 记忆类型
TYPE_PREFERENCE = "preference"
TYPE_FACT = "fact"
TYPE_EVENT = "event"

# ---------------------------------------------------------------------------
# 主题词表：把口语化表达归一到稳定的偏好键，同时作为相关度匹配的语义词典
# ---------------------------------------------------------------------------
PREF_LEXICON: List[Dict[str, Any]] = [
    {"key": "diet.spicy", "label": "辣",
     "tokens": ("辣", "麻辣", "辣椒", "川菜", "湘菜", "火锅", "串串", "辣条")},
    {"key": "diet.sweet", "label": "甜",
     "tokens": ("甜", "甜品", "蛋糕", "奶茶", "巧克力", "冰淇淋")},
    {"key": "diet.cilantro", "label": "香菜",
     "tokens": ("香菜", "芫荽")},
    {"key": "diet.seafood", "label": "海鲜",
     "tokens": ("海鲜", "虾", "蟹", "贝类", "生蚝")},
    {"key": "diet.peanut", "label": "花生",
     "tokens": ("花生", "坚果", "果仁")},
    {"key": "diet.beef", "label": "牛肉",
     "tokens": ("牛肉", "牛排")},
    {"key": "diet.mutton", "label": "羊肉",
     "tokens": ("羊肉", "烤串", "烧烤")},
    {"key": "drink.coffee", "label": "咖啡",
     "tokens": ("咖啡", "美式", "拿铁", "浓缩")},
    {"key": "drink.tea", "label": "茶",
     "tokens": ("茶", "绿茶", "红茶", "奶茶")},
]

# ---------------------------------------------------------------------------
# 抽取规则（确定性规则引擎，不依赖外部模型调用）
# ---------------------------------------------------------------------------
_NEG_BARE_PATTERN = re.compile(
    r"(?:我)?(?:不喜欢|不喜欢吃|不爱吃|不爱|讨厌|忌口|不能吃|不想吃|不要吃|不吃|拒绝)"
    r"(?P<topic>[一-龥A-Za-z0-9]{1,10})"
)
_POS_PATTERN = re.compile(
    r"(?<![不没])我?(?:喜欢吃|喜欢|爱吃|偏爱|偏好|想吃|爱)(?P<topic>[一-龥A-Za-z0-9]{1,10})"
)
_ALLERGY_PATTERN = re.compile(r"我?对(?P<topic>[一-龥A-Za-z0-9]{1,10})过敏")
_FACT_PATTERN = re.compile(r"我(?:的)?(?P<k>[一-龥]{2,8})是(?P<v>[一-龥A-Za-z0-9]{1,12})")
_CORRECTION_PATTERN = re.compile(r"纠正|更正|其实|不对|记错了|应该是|实际上|更新一?下|说错了")
_FORGET_PATTERN = re.compile(
    r"(?:请)?(?:忘记|忘掉|删掉|删除|不要再?记得|不想再?提)(?:了|掉|一下)?(?P<kw>[一-龥A-Za-z0-9]{0,12})"
)
_PUNCT = " 的了呢啊吧哦嘛。，！？、,.!?~～ "


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _empty_store() -> Dict[str, Any]:
    return {"version": STORE_VERSION, "memories": {}, "audit": []}


def _as_store(store: Any) -> Dict[str, Any]:
    """把任意入参归一为合法 store；非法/缺失输入降级为空 store，绝不抛异常。"""
    if isinstance(store, dict) and isinstance(store.get("memories"), dict):
        store.setdefault("version", STORE_VERSION)
        store.setdefault("audit", [])
        return store
    return _empty_store()


def _as_list(messages: Any) -> List[Any]:
    if messages is None or isinstance(messages, (int, float, str, bytes)):
        return []
    if isinstance(messages, (list, tuple)):
        return list(messages)
    if isinstance(messages, dict):
        return [messages]
    try:
        return list(messages)
    except TypeError:
        return []


def _norm_topic(text: str) -> Dict[str, str]:
    """把口语主题归一为稳定 key，例如 '麻辣的东西' -> diet.spicy。"""
    text = (text or "").strip()
    for entry in PREF_LEXICON:
        if any(tok in text for tok in entry["tokens"]):
            return {"key": entry["key"], "label": entry["label"]}
    cleaned = text.strip(_PUNCT)[:8] or "unknown"
    return {"key": "pref." + cleaned, "label": cleaned}


def _content_tokens(text: str) -> set:
    """中文二元组 + 词典关键词命中，供相关度打分使用。"""
    text = text or ""
    toks: set = set()
    # 词典关键词整体作为 token，保证"川菜"能命中 diet.spicy
    for entry in PREF_LEXICON:
        if any(tok in text for tok in entry["tokens"]):
            toks.add(entry["key"])
            toks.update(entry["tokens"])
    runs = re.findall(r"[一-龥]+", text)
    for run in runs:
        for ch in run:
            toks.add(ch)
        for i in range(len(run) - 1):
            toks.add(run[i:i + 2])
    for word in re.findall(r"[A-Za-z0-9]+", text):
        toks.add(word.lower())
    return toks


def _memory_id(user_id: Any, scope: str, key: str, session_id: Any, turn: Any) -> str:
    raw = "|".join(str(x) for x in (user_id, scope, key, session_id, turn))
    return "m_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _audit(store: Dict[str, Any], op: str, **detail: Any) -> None:
    store["audit"].append({"seq": len(store["audit"]), "op": op, **detail})


def _active(store: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [m for m in store["memories"].values() if m["status"] == STATUS_ACTIVE]


# ---------------------------------------------------------------------------
# 1. 偏好按会话抽取
# ---------------------------------------------------------------------------
def mem_pref_extract(messages: Any,
                     user_id: Any = None,
                     session_id: Any = None,
                     base_turn: int = 0) -> List[Dict[str, Any]]:
    """从指定会话的轮次中抽取偏好 / 事实 / 事件 / 遗忘意图。

    每条结果都带 ``session_id`` 与 ``turn``，即"按会话抽取"：不属于该会话的
    消息不会进入结果，来源可追溯到具体轮次。

    入参可为字符串列表，或 ``{"turn", "content", "session_id"}`` 字典列表。
    返回抽取项列表（尚未写入 store，由 :func:`mem_turn_update` 落库）。
    """
    results: List[Dict[str, Any]] = []
    for idx, msg in enumerate(_as_list(messages)):
        if isinstance(msg, dict):
            content = str(msg.get("content", ""))
            turn = msg.get("turn", base_turn + idx)
            msg_session = msg.get("session_id", session_id)
            message_id = msg.get("message_id")
        else:
            content = str(msg)
            turn = base_turn + idx
            msg_session = session_id
            message_id = None

        correction = bool(_CORRECTION_PATTERN.search(content))

        # 遗忘意图单独成类，由 apply_extracted / mem_forget_source 消费
        m_forget = _FORGET_PATTERN.search(content)
        if m_forget and m_forget.group(0).strip():
            # 关键词不能贪成整句：优先用词典在整句中识别出的主题 token
            topic_tokens = []
            topic_keys = []
            for entry in PREF_LEXICON:
                hit = [tok for tok in entry["tokens"] if tok in content]
                if hit:
                    topic_keys.append(entry["key"])
                    topic_tokens.extend(hit)
            raw_kw = (m_forget.group("kw") or "").strip(_PUNCT)
            if len(raw_kw) > 6:  # 整句噪声，退化为词典命中
                raw_kw = ""
            results.append({
                "kind": "forget",
                "type": "forget",
                "keyword": raw_kw,
                "topic_tokens": sorted(set(topic_tokens)),
                "topic_keys": sorted(set(topic_keys)),
                "content": content,
                "turn": turn,
                "session_id": msg_session,
                "user_id": user_id,
                "message_id": message_id,
            })

        extracted = False

        m_allergy = _ALLERGY_PATTERN.search(content)
        if m_allergy:
            topic = _norm_topic(m_allergy.group("topic"))
            results.append(_extracted_item(
                TYPE_PREFERENCE, topic, content, turn, msg_session, user_id,
                message_id, polarity="neg", correction=correction,
                value="forbidden"))
            extracted = True

        for m in _NEG_BARE_PATTERN.finditer(content):
            topic = _norm_topic(m.group("topic"))
            results.append(_extracted_item(
                TYPE_PREFERENCE, topic, content, turn, msg_session, user_id,
                message_id, polarity="neg", correction=correction, value="dislike"))
            extracted = True

        for m in _POS_PATTERN.finditer(content):
            topic = _norm_topic(m.group("topic"))
            results.append(_extracted_item(
                TYPE_PREFERENCE, topic, content, turn, msg_session, user_id,
                message_id, polarity="pos", correction=correction, value="like"))
            extracted = True

        m_fact = _FACT_PATTERN.search(content)
        if m_fact and not extracted:
            k, v = m_fact.group("k"), m_fact.group("v")
            topic = {"key": "fact." + k.strip(_PUNCT)[:8], "label": k}
            results.append(_extracted_item(
                TYPE_FACT, topic, content, turn, msg_session, user_id,
                message_id, polarity="neutral", correction=correction, value=v))
            extracted = True

        if not extracted and not m_forget:
            # 其余用户发言登记为会话事件（session 作用域，不跨会话）；
            # 若句中出现词典主题（如"喝一杯咖啡"），事件仍按归一化主题键登记，
            # 这样"忘掉咖啡"才能按主题键定位到它。
            if content.strip():
                lexicon_topic = None
                for entry in PREF_LEXICON:
                    if any(tok in content for tok in entry["tokens"]):
                        lexicon_topic = {"key": entry["key"], "label": entry["label"]}
                        break
                if lexicon_topic is None:
                    lexicon_topic = {
                        "key": "event." + content.strip(_PUNCT)[:8],
                        "label": content.strip(_PUNCT)[:8],
                    }
                results.append(_extracted_item(
                    TYPE_EVENT, lexicon_topic, content, turn, msg_session, user_id,
                    message_id, polarity="neutral", correction=correction,
                    value=content.strip()))
    return results


def _extracted_item(mtype: str, topic: Dict[str, str], content: str, turn: int,
                    session_id: Any, user_id: Any, message_id: Any,
                    polarity: str, correction: bool, value: str) -> Dict[str, Any]:
    return {
        "kind": "memory",
        "type": mtype,
        "key": topic["key"],
        "label": topic["label"],
        "content": content,
        "value": value,
        "polarity": polarity,
        "correction": correction,
        # 偏好升级为 user 作用域（跨会话跟随用户）；事实/事件留在 session 作用域
        "scope": SCOPE_USER if mtype == TYPE_PREFERENCE else SCOPE_SESSION,
        "turn": turn,
        "session_id": session_id,
        "user_id": user_id,
        "message_id": message_id,
        "tags": sorted(_content_tokens(content) | _content_tokens(topic["label"])),
    }


# ---------------------------------------------------------------------------
# 2. 记忆按轮次更新
# ---------------------------------------------------------------------------
def mem_turn_update(store: Any,
                    user_id: Any = None,
                    session_id: Any = None,
                    turn: int = 0,
                    extracted: Any = None) -> Dict[str, Any]:
    """把一轮抽取结果写入 store。

    身份键：user 作用域为 ``(user_id, key)``；session 作用域为
    ``(user_id, session_id, key)``。命中已有活跃记忆时，旧记忆置
    ``superseded`` 并由新记忆接替——逐轮更新保证纠正后的事实立即生效。
    """
    store = _as_store(store)
    for item in _as_list(extracted):
        if not isinstance(item, dict) or item.get("kind") == "forget":
            continue
        scope = item.get("scope", SCOPE_SESSION)
        key = item["key"]
        item_session = item.get("session_id", session_id)
        item_turn = item.get("turn", turn)
        mid = _memory_id(user_id, scope, key, item_session, item_turn)

        old_id = _find_active_identity(store, user_id, scope, key, item_session)
        record = {
            "id": mid,
            "user_id": user_id,
            "session_id": item_session,
            "turn": item_turn,
            "type": item.get("type", TYPE_EVENT),
            "key": key,
            "label": item.get("label", ""),
            "content": item.get("content", ""),
            "value": item.get("value", ""),
            "polarity": item.get("polarity", "neutral"),
            "scope": scope,
            "status": STATUS_ACTIVE,
            "supersedes": [],
            "source": {
                "session_id": item_session,
                "turn": item_turn,
                "message_id": item.get("message_id"),
            },
            "tags": item.get("tags", []),
        }
        if old_id is not None:
            old = store["memories"][old_id]
            old["status"] = STATUS_SUPERSEDED
            record["supersedes"] = [old_id]
            _audit(store, "supersede", user_id=user_id, session_id=item_session,
                   turn=item_turn, memory_id=mid, superseded=old_id, key=key)
        store["memories"][mid] = record
        _audit(store, "add", user_id=user_id, session_id=item_session,
               turn=item_turn, memory_id=mid, key=key, scope=scope,
               type=record["type"])
    return store


def _find_active_identity(store: Dict[str, Any], user_id: Any, scope: str,
                          key: str, session_id: Any) -> Optional[str]:
    for mid, rec in store["memories"].items():
        if rec["status"] != STATUS_ACTIVE:
            continue
        if rec["user_id"] != user_id or rec["key"] != key or rec["scope"] != scope:
            continue
        if scope == SCOPE_SESSION and rec["session_id"] != session_id:
            continue
        return mid
    return None


# ---------------------------------------------------------------------------
# 3. 跨会话按用户维度
# ---------------------------------------------------------------------------
def mem_user_scope(store: Any, user_id: Any = None) -> List[Dict[str, Any]]:
    """返回某用户的 user 作用域活跃记忆（跨会话的偏好画像）。

    新会话通过本函数把同一用户的历史偏好带过来；只返回 active 记忆，
    superseded / forgotten 不出现在画像里。
    """
    store = _as_store(store)
    rows = [m for m in _active(store)
            if m["scope"] == SCOPE_USER and m["user_id"] == user_id]
    return sorted(rows, key=lambda m: m["id"])


# ---------------------------------------------------------------------------
# 4. 遗忘按来源删除
# ---------------------------------------------------------------------------
def mem_forget_source(store: Any,
                      user_id: Any = None,
                      source: Any = None,
                      keyword: Optional[str] = None,
                      topic_keys: Any = None) -> Dict[str, Any]:
    """按来源墓碑化记忆。

    ``source`` 支持：
      - 字符串：视为 session_id，删除该会话来源的记忆；
      - 字典：按 ``session_id / turn / message_id`` 精确匹配来源；
      - None：仅用 keyword / topic_keys 匹配。
    ``keyword`` 非空时额外要求 content/label 命中关键词（"忘记我说过的X"）；
    ``topic_keys`` 非空时按归一化偏好键命中（词典识别，如 drink.coffee）。
    被删除记忆置 ``forgotten`` 并写审计，之后任何注入都不会再带出它。
    """
    store = _as_store(store)
    criteria = _source_criteria(source)
    key_set = set(_as_list(topic_keys))
    forgotten_ids: List[str] = []
    for mid, rec in list(store["memories"].items()):
        if rec["status"] != STATUS_ACTIVE:
            continue
        if user_id is not None and rec["user_id"] != user_id:
            continue
        if not _source_match(rec["source"], criteria):
            continue
        content_hit = (not keyword) or keyword in rec["content"] or keyword in rec["label"]
        key_hit = (not key_set) or rec["key"] in key_set
        if not (content_hit and key_hit):
            continue
        rec["status"] = STATUS_FORGOTTEN
        forgotten_ids.append(mid)
        _audit(store, "forget", user_id=user_id,
               session_id=rec["session_id"], turn=rec["turn"],
               memory_id=mid, source=rec["source"], keyword=keyword,
               topic_keys=sorted(key_set))
    return {"forgotten": len(forgotten_ids), "ids": sorted(forgotten_ids)}


def _source_criteria(source: Any) -> Dict[str, Any]:
    if source is None:
        return {}
    if isinstance(source, dict):
        return {k: v for k, v in source.items() if v is not None}
    return {"session_id": source}


def _source_match(actual: Dict[str, Any], criteria: Dict[str, Any]) -> bool:
    return all(actual.get(k) == v for k, v in criteria.items()) if criteria else True


# ---------------------------------------------------------------------------
# 5. 隔离按会话标识
# ---------------------------------------------------------------------------
def mem_session_isolate(store: Any,
                        session_id: Any = None,
                        user_id: Any = None) -> List[Dict[str, Any]]:
    """只返回指定会话的 session 作用域活跃记忆。

    并行会话 A/B 各自只看得到自己的会话记忆；user 作用域偏好不在此函数返回，
    跨会话画像走 :func:`mem_user_scope`，两条通道严格分开。
    """
    store = _as_store(store)
    rows = [m for m in _active(store)
            if m["scope"] == SCOPE_SESSION and m["session_id"] == session_id
            and (user_id is None or m["user_id"] == user_id)]
    return sorted(rows, key=lambda m: m["id"])


# ---------------------------------------------------------------------------
# 6. 注入按相关度筛选
# ---------------------------------------------------------------------------
def mem_relevance_inject(store: Any,
                         query: str = "",
                         user_id: Any = None,
                         session_id: Any = None,
                         top_k: int = 5) -> List[Dict[str, Any]]:
    """按相关度筛选待注入记忆。

    候选池 = 该用户的 user 作用域活跃记忆 ∪ 当前会话的 session 作用域活跃记忆；
    其他会话的 session 记忆在入池前就被排除（隔离），forgotten/superseded 同理。
    打分基于词典主题命中 + token 重叠。负向偏好（不吃辣/过敏）是硬约束，
    即使查询里没有"辣"字也必须注入——查询无相关词时只有硬约束记忆会被带出。
    """
    store = _as_store(store)
    q_tokens = _content_tokens(query or "")
    candidates = []
    for rec in _active(store):
        if rec["user_id"] != user_id:
            continue
        if rec["scope"] == SCOPE_SESSION and rec["session_id"] != session_id:
            continue  # 会话隔离：B 会话的事件不注入 A
        candidates.append(rec)

    hard, scored = [], []
    for rec in candidates:
        rec_tokens = _content_tokens(rec["content"]) | set(rec.get("tags", []))
        rec_tokens.add(rec["key"])
        overlap = len(q_tokens & rec_tokens)
        topic_bonus = 2 if rec["key"] in q_tokens else 0
        score = overlap + topic_bonus
        if rec["type"] == TYPE_PREFERENCE and rec.get("polarity") == "neg":
            hard.append((score, rec))  # 硬约束：无条件注入
        elif score > 0:
            scored.append((score, rec))
    ranked = sorted(hard, key=lambda pair: (-pair[0], pair[1]["id"])) + \
        sorted(scored, key=lambda pair: (-pair[0], pair[1]["id"]))
    return [rec for _, rec in ranked[:max(0, int(top_k))]]


def filter_by_preferences(candidates: Any, memories: Any) -> List[Dict[str, Any]]:
    """根据负向偏好过滤候选项（如推荐菜场景：不吃辣 -> 排除川菜）。

    candidates: ``[{"name": "麻婆豆腐", "tags": ["川菜", "辣"]}, ...]``
    候选项的名称/标签会经过同一套词典归一化，因此"川菜"标签能命中
    ``diet.spicy`` 负向偏好键。
    """
    blocked_keys = {m["key"] for m in _as_list(memories)
                    if isinstance(m, dict) and m.get("polarity") == "neg"}
    kept: List[Dict[str, Any]] = []
    for cand in _as_list(candidates):
        if not isinstance(cand, dict):
            continue
        cand_tokens = _content_tokens(str(cand.get("name", "")))
        for tag in cand.get("tags", []):
            cand_tokens |= _content_tokens(str(tag))
            norm = _norm_topic(str(tag))
            if norm["key"] != "pref.unknown":
                cand_tokens.add(norm["key"])
        if blocked_keys & cand_tokens:
            continue
        kept.append(cand)
    return kept


# ---------------------------------------------------------------------------
# 持久化 / 渲染 / 校验 / 度量 / 审计 / 降级 / 确定性 / 回放
# ---------------------------------------------------------------------------
def load_memory(path: Any = None) -> Dict[str, Any]:
    """从 JSON 文件加载 store；文件缺失或损坏时走降级空 store，不抛异常。"""
    if not isinstance(path, (str, os.PathLike)):
        return _empty_store()
    if not os.path.exists(path):
        return fallback_memory("memory file not found: %s" % path)["store"]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or not isinstance(data.get("memories"), dict):
            raise ValueError("invalid store shape")
        data.setdefault("version", STORE_VERSION)
        data.setdefault("audit", [])
        return data
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        return fallback_memory("load failed: %s" % exc)["store"]


def build_memory(records: Any = None, path: Optional[str] = None) -> Dict[str, Any]:
    """从原始记忆记录构建合法 store；非法记录抛 ValueError；可顺便落盘。"""
    store = _empty_store()
    bad: List[str] = []
    for rec in _as_list(records):
        if not validate_memory(rec):
            bad.append(str(rec.get("id", rec)) if isinstance(rec, dict) else str(rec))
            continue
        store["memories"][rec["id"]] = dict(rec)
    if bad:
        raise ValueError("invalid memory records: %s" % "; ".join(bad[:5]))
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(store, fh, ensure_ascii=False, sort_keys=True, indent=2)
    return store


def render_memory(memories: Any) -> str:
    """把待注入记忆渲染成确定性的 prompt 文本块（按 id 排序）。"""
    rows = [m for m in _as_list(memories) if isinstance(m, dict)]
    if not rows:
        return ""
    type_label = {TYPE_PREFERENCE: "偏好", TYPE_FACT: "事实", TYPE_EVENT: "事件"}
    lines = ["【长期记忆】"]
    for rec in sorted(rows, key=lambda m: m.get("id", "")):
        polarity = "（否定）" if rec.get("polarity") == "neg" else ""
        label = type_label.get(rec.get("type"), "记忆")
        src = rec.get("source", {})
        lines.append("- [%s]%s %s（来源 %s#%s）" % (
            label, polarity, rec.get("content", ""),
            src.get("session_id", "?"), src.get("turn", "?")))
    return "\n".join(lines)


def validate_memory(record: Any) -> bool:
    """校验单条记忆记录的必填字段与合法枚举。"""
    if not isinstance(record, dict):
        return False
    required = ("id", "user_id", "session_id", "turn", "type", "key",
                "scope", "status", "source")
    if any(record.get(k) is None for k in required):
        return False
    if record["scope"] not in (SCOPE_USER, SCOPE_SESSION):
        return False
    if record["status"] not in (STATUS_ACTIVE, STATUS_SUPERSEDED, STATUS_FORGOTTEN):
        return False
    if record["type"] not in (TYPE_PREFERENCE, TYPE_FACT, TYPE_EVENT):
        return False
    if not isinstance(record["source"], dict):
        return False
    return True


def metrics_memory(store: Any) -> Dict[str, Any]:
    """汇总记忆度量：总量、状态/类型/作用域分布、每会话记忆数。"""
    store = _as_store(store)
    mems = list(store["memories"].values())
    metrics = {
        "total": len(mems),
        "active": 0, "superseded": 0, "forgotten": 0,
        "by_type": {TYPE_PREFERENCE: 0, TYPE_FACT: 0, TYPE_EVENT: 0},
        "by_scope": {SCOPE_USER: 0, SCOPE_SESSION: 0},
        "by_session": {},
        "audit_ops": len(store.get("audit", [])),
    }
    for rec in mems:
        metrics[rec["status"]] = metrics.get(rec["status"], 0) + 1
        metrics["by_type"][rec["type"]] = metrics["by_type"].get(rec["type"], 0) + 1
        metrics["by_scope"][rec["scope"]] = metrics["by_scope"].get(rec["scope"], 0) + 1
        sid = str(rec["session_id"])
        metrics["by_session"][sid] = metrics["by_session"].get(sid, 0) + 1
    return metrics


def audit_memory(store: Any, op: Optional[str] = None) -> List[Dict[str, Any]]:
    """返回审计流水，可按操作类型过滤；遗忘/覆盖均可追溯。"""
    store = _as_store(store)
    entries = list(store.get("audit", []))
    if op is not None:
        entries = [e for e in entries if e.get("op") == op]
    return entries


def fallback_memory(reason: Any = None, store: Any = None) -> Dict[str, Any]:
    """降级上下文：任何环节失败时返回空记忆上下文，保证主流程不崩、不注入脏数据。"""
    return {
        "degraded": True,
        "reason": str(reason) if reason is not None else None,
        "memories": [],
        "rendered": "",
        "store": _as_store(store),
    }


def apply_extracted(store: Any, user_id: Any, session_id: Any,
                    items: Any) -> Dict[str, Any]:
    """把一轮抽取项应用到 store：遗忘项按来源删除，其余按轮次更新。

    供上层对话循环与 :func:`replay_memory` 共用，保证线上写入与离线回放走同一逻辑。
    """
    store = _as_store(store)
    for item in _as_list(items):
        if not isinstance(item, dict):
            continue
        if item.get("kind") == "forget":
            apply_forget_item(store, user_id, item)
        else:
            mem_turn_update(store, user_id,
                            item.get("session_id", session_id),
                            item.get("turn", 0), [item])
    return store


def apply_forget_item(store: Dict[str, Any], user_id: Any, item: Dict[str, Any]) -> Dict[str, Any]:
    """执行一条遗忘意图：来源定位 + 主题键/关键词删除，并合并结果。"""
    sid = item.get("session_id")
    turn = item.get("turn")
    ids: List[str] = []
    # 先按"本轮来源"精确定位（用户说"忘记我刚才说的…"）
    ids += mem_forget_source(store, user_id,
                             {"session_id": sid, "turn": turn},
                             item.get("keyword") or None,
                             item.get("topic_keys"))["ids"]
    # 再按归一化主题键在全用户范围补删（遗忘目标可能在更早轮次）
    if item.get("topic_keys"):
        ids += mem_forget_source(store, user_id, None, None,
                                 item["topic_keys"])["ids"]
    # 最后按原始关键词子串兜底
    kw = item.get("keyword")
    if kw:
        ids += mem_forget_source(store, user_id, None, kw)["ids"]
    return {"forgotten": len(ids), "ids": sorted(set(ids))}


def replay_memory(transcript: Any,
                  user_id: Any = "u",
                  session_id: Any = "s",
                  store: Any = None) -> Dict[str, Any]:
    """从空 store 逐轮回放完整会话，重建最终记忆状态。

    每轮：抽取 -> 遗忘意图走 :func:`mem_forget_source`，其余走
    :func:`mem_turn_update`。ID 由内容哈希生成，回放结果与线上逐轮写入一致。
    """
    store = _as_store(store)
    items = mem_pref_extract(transcript, user_id=user_id, session_id=session_id)
    return apply_extracted(store, user_id, session_id, items)


def determinism_memory(transcript: Any,
                       user_id: Any = "u",
                       session_id: Any = "s") -> Dict[str, Any]:
    """同一份输入独立跑两次回放，比较结果是否逐字节一致。"""
    first = replay_memory(transcript, user_id, session_id)
    second = replay_memory(transcript, user_id, session_id)
    a = json.dumps(first, ensure_ascii=False, sort_keys=True)
    b = json.dumps(second, ensure_ascii=False, sort_keys=True)
    return {
        "deterministic": a == b,
        "user_id": user_id,
        "session_id": session_id,
        "memory_count": len(first["memories"]),
        "audit_count": len(first["audit"]),
    }
