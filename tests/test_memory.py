import pytest
import ai.memory as mod

CASES = [
    ("mem_pref_extract", (1,)),
    ("mem_turn_update", (1,)),
    ("mem_user_scope", (1,)),
    ("mem_forget_source", (1,)),
    ("mem_session_isolate", (1,)),
    ("mem_relevance_inject", (1,)),
    ("load_memory", (1,)),
    ("build_memory", (1,)),
    ("render_memory", (1,)),
    ("validate_memory", (1,)),
    ("metrics_memory", (1,)),
    ("audit_memory", (1,)),
    ("fallback_memory", (1,)),
    ("determinism_memory", (1,)),
    ("replay_memory", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
