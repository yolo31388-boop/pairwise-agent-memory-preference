# pairwise-agent-memory-preference

## 领域

应用开发

## 主题

会话记忆与偏好注入

## 说明

偏好按抽取、记忆按更新、隔离按会话。

## 目录

- `ai/__init__.py`
- `ai/memory.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_memory.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
