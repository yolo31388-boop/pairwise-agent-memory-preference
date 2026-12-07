# pairwise-agent-memory-preference

## 领域

应用开发

## 主题

会话记忆与偏好注入

## 说明

针对六类线上故障实现的会话记忆系统，故障与对策一一对应：

| 故障 | 对策 | 入口 |
| --- | --- | --- |
| 偏好抽不出来 / 抽错会话 | 偏好按会话抽取，每条记忆带来源 `(session_id, turn, message_id)` | `mem_pref_extract` |
| 纠正的事实下一轮又忘 | 记忆按轮次 upsert，旧值置 `superseded`，新值立即生效 | `mem_turn_update` |
| 新会话带不过历史偏好 | 偏好为 `user` 作用域，按用户维度跨会话；事件留在 `session` 作用域 | `mem_user_scope` |
| 要求忘记后仍被引用 | 按来源/主题键/关键词墓碑化（`forgotten`），删除留审计 | `mem_forget_source` |
| 并行会话 A/B 串味 | 注入候选池按 `session_id` 过滤，会话事件严格隔离 | `mem_session_isolate` |
| 注入无关记忆 / 漏掉硬约束 | 相关度打分 + top_k；否定偏好与过敏是硬约束，无条件注入 | `mem_relevance_inject` |

### 数据模型

每条记忆：`id`（内容哈希，确定性）、`user_id`、`session_id`、`turn`、
`type`（preference/fact/event）、`scope`（user/session）、
`status`（active/superseded/forgotten）、`source`、`polarity`、`tags`。

### 其余入口

- `load_memory` / `build_memory`：JSON 持久化，损坏文件自动降级为空 store
- `render_memory`：把注入记忆渲染成 prompt 文本块（确定性排序）
- `validate_memory`：记录字段与枚举校验
- `metrics_memory` / `audit_memory`：度量与审计流水（add/supersede/forget）
- `fallback_memory`：失败降级，不注入脏数据、不阻断主流程
- `replay_memory` / `determinism_memory`：从转写逐轮回放，双跑逐字节比对
- `filter_by_preferences`：按负向偏好过滤候选（推荐菜场景）
- `apply_extracted` / `apply_forget_item`：线上写入与离线回放共用路径

## 目录

- `ai/__init__.py`
- `ai/memory.py`：全部函数实现
- `tests/test_memory.py`：15 个契约用例（非空返回）
- `tests/test_scenarios.py`：六类故障的端到端回归 + 持久化/确定性/边界用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

全部 28 个用例通过。
