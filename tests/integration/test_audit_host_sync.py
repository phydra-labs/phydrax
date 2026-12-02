from pathlib import Path

from tools.audit_host_sync import audit


def test_transform_callback_slots_and_scope(tmp_path: Path) -> None:
    source = tmp_path / "kernel.py"
    source.write_text("""import jax as j
from jax.lax import fori_loop as iterate, cond, while_loop, switch
import numpy as np

def body(i, x):
    return float(x[x.shape[0] - 1])

def pred(x):
    return bool(x[0])

def unchanged(x):
    return int(x.shape[0])

branches = (body, unchanged)
iterate(0, 2, body_fun=body, init_val=0)
while_loop(pred, lambda x: j.device_get(x), 0)
cond(True, unchanged, pred, 1)
switch(0, branches, 2)
def shadow(iterate, x):
    def body(i, x):
        return float(x[0])
    return iterate(0, 2, body, x)
""")
    hits = audit(tmp_path)
    assert {
        (hit.function, hit.category)
        for hit in hits
        if hit.call in ("float", "int", "bool")
    } == {
        ("body", "traced-body"),
        ("pred", "traced-body"),
        ("unchanged", "static-shape"),
        ("shadow.body", "unclassified"),
    }
    transfers = [hit.category for hit in hits if hit.call == "j.device_get"]
    assert transfers == ["traced-body"]


def test_defaults_bases_and_shadowed_metadata_are_audited(tmp_path: Path) -> None:
    (tmp_path / "case.py").write_text("""import jax
import math as m
@jax.jit
def outer(data):
    def nested(limit=int(data[0])):
        pass
    class Model(factory(float(data[1]))):
        pass
    return int(m.prod(data.shape))
@jax.jit
def other(data, len):
    return int(len(data.shape))
""")
    assert [(hit.line, hit.category) for hit in audit(tmp_path)] == [
        (5, "traced-body"),
        (7, "traced-body"),
        (9, "static-shape"),
        (12, "traced-body"),
    ]
