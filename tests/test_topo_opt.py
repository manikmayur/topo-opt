"""topo_opt parts compose without any physics: a toy case, level and space through Study + mma / cobyla / coordinate /
enumerate."""
import numpy as np
import pytest

from topo_opt import Design, Level, Registry, Timer, parse_cap
from topo_opt.optim import Study, cobyla, coordinate, enumerate as enum_, mma


class ToyCase:
    def __init__(self):
        self.tm, self.log = Timer(), (lambda *_: None)

    def baseline(self):
        return Design("base", dict(a=np.array([0.5, 0.5])))

    def for_design(self, d):
        return self


class ToyLevel(Level):
    """f = (a0 - 0.3)^2 + (a1 - 0.7)^2, s = a0 + a1, both with field gradients."""

    def __init__(self):
        super().__init__("T", "toy", "-", "-", "-", "-", "-", metrics=dict(f=("-", "objective"), s=("-", "sum")),
                         gradient=("f", "s"))

    def score(self, case, design, *, grad=False, context="check"):
        a = design.fields["a"]
        out = dict(f=float((a[0] - 0.3) ** 2 + (a[1] - 0.7) ** 2), s=float(a.sum()))
        if grad:
            out["_grad"] = dict(f=dict(a=np.array([2 * (a[0] - 0.3), 2 * (a[1] - 0.7)])), s=dict(a=np.ones(2)))
        return out


class ToySpace:
    gradient, n, names = True, 2, ["a0", "a1"]
    x0 = np.array([0.5, 0.5])

    def to_design(self, x, name="d"):
        return Design(name, dict(a=np.asarray(x, float)))

    def start(self):
        return self.to_design(self.x0, "start")

    def jacobian(self, x):
        return dict(a=np.eye(2))

    def guardrails(self):
        return []


REG = Registry([ToyLevel()])


@pytest.fixture
def toy():
    return REG


def test_parse_cap():
    c = parse_cap("pressure_bar<=1.25*fit")
    assert (c.metric, c.factor, c.ref) == ("pressure_bar", 1.25, "start")
    c = parse_cap("volume_cm3<=asbuilt")
    assert (c.metric, c.factor, c.ref) == ("volume_cm3", 1.0, "baseline")
    c = parse_cap("spread<=0.05")
    assert (c.ref, c.value) == ("abs", 0.05)


@pytest.mark.parametrize("method,start", [("mma", (0.2, 0.2)), ("ccsaq", (0.2, 0.2)), ("slsqp", (0.5, 0.5)),
                                          ("slsqp", (0.2, 0.2)), ("cobyla", (0.5, 0.5))])
def test_continuous_search_respects_a_cap(toy, method, start):
    sp = ToySpace()
    sp.x0 = np.array(start)
    st = Study(ToyCase(), sp, "f", [parse_cap("s<=0.8")], registry=toy)
    st.resolve_caps()
    assert st.grad
    x, _ = (mma.run(st, 200, move=0.1, algorithm=method) if method != "cobyla" else cobyla.run(st, 200, step=0.1))
    # unconstrained min (0.3, 0.7) has s = 1.0; with s <= 0.8 the optimum is the projection (0.2, 0.6)
    assert np.allclose(x, [0.2, 0.6], atol=2e-2)
    assert st.best and st.hist[st.best["eval"] - 1]["feasible"]


def test_nlopt_mma_stalls_from_an_infeasible_start(toy):
    """Why a recipe should switch to slsqp when the start breaks a cap (optim/mma.py)."""
    st = Study(ToyCase(), ToySpace(), "f", [parse_cap("s<=0.8")], registry=toy)
    st.resolve_caps()
    x, _ = mma.run(st, 80, move=0.1, algorithm="mma")
    assert not np.allclose(x, [0.2, 0.6], atol=2e-2)


def test_mma_refuses_without_gradients(toy):
    sp = ToySpace()
    sp.gradient = False
    st = Study(ToyCase(), sp, "f", registry=toy)
    st.resolve_caps()
    with pytest.raises(ValueError):
        mma.run(st, 5)


class StepSpace(ToySpace):
    gradient = False
    x0 = {"a0": 0.5, "a1": 0.5}

    def to_design(self, x, name="d"):
        return Design(name, dict(a=np.array([x["a0"], x["a1"]])))

    def neighbours(self, x):
        out = []
        for k in ("a0", "a1"):
            for s in (0.1, -0.1):
                y = dict(x)
                y[k] = round(y[k] + s, 10)
                if 0 <= y[k] <= 1:
                    out.append((f"{k} {s:+g}", y))
        return out


def test_coordinate_search_walks_the_grid(toy):
    st = Study(ToyCase(), StepSpace(), "f", registry=toy)
    st.resolve_caps()
    x, stop = coordinate.run(st, 60)
    assert np.allclose([x["a0"], x["a1"]], [0.3, 0.7], atol=1e-9) and stop == "a sweep kept no move"


def test_registry_refuses_catalogue_and_experimental():
    cat = Level("C", "a model that cannot score yet", "-", "-", "-", "-", "-", status="catalogue", why_not="no solver")
    exp = Level("E", "a new model", "-", "-", "-", "-", "-", metrics=dict(e=("-", "x")), status="experimental",
                why_not="not validated")
    reg = Registry([ToyLevel(), exp, cat], order=["T", "E", "C"])
    assert list(reg) == ["T", "E", "C"] and reg.level_of("e") == "E"
    with pytest.raises(ValueError, match="cannot score"):
        reg.select(["C"])
    with pytest.raises(ValueError, match="experimental"):
        reg.select(["E"])
    assert reg.select(["E"], allow_experimental=True)[0].key == "E"
    with pytest.raises(ValueError, match="unknown metric"):
        reg.level_of("nope")


class SetSpace(ToySpace):
    gradient = False
    items = {"near": None, "far": None}

    def candidates(self):
        return [("near", Design("near", dict(a=np.array([0.3, 0.6]))), "-"),
                ("far", Design("far", dict(a=np.array([0.9, 0.1]))), "-")]


def test_enumerate_ranks_candidates(toy):
    st = Study(ToyCase(), SetSpace(), "f", registry=toy)
    out, ranked = enum_.run(st, ["T"], rank_by="f")
    assert ranked == ["near", "reference: base", "far"] and out["near"]["status"] == "scored"


def _scripted(values, caps):
    """A Study whose evaluations return the given metric dicts in turn."""
    import contextlib
    from types import SimpleNamespace as NS

    from topo_opt.optim.study import Study

    class TM:
        def __call__(self, *_):
            return contextlib.nullcontext()

        def snapshot(self):
            return {}

        def since(self, _):
            return {}
    it = iter(values)
    s = Study.__new__(Study)
    s.__dict__.update(_cache=(None, None), case=NS(tm=TM()), space=NS(to_design=lambda x, n: None), levels=["L"],
                      grad=False, metrics=["f", "a", "b"], registry=NS(level_of=lambda m: "L"), guardrails=[], hist=[],
                      best={}, objective="f", log=lambda *_: None, caps=[parse_cap(c) for c in caps])
    s.score = lambda *a, **k: ({"L": next(it)}, None, None)
    return s


def test_a_nan_metric_is_never_feasible_nor_the_best():
    nan = float("nan")
    s = _scripted([dict(f=nan, a=0, b=0), dict(f=1.0, a=0, b=nan), dict(f=2.0, a=0, b=0)], ["a<=1", "b<=1"])
    recs = [s.evaluate([float(i)])[0] for i in range(3)]
    assert [r["feasible"] for r in recs] == [False, False, True] and "not finite: f" in recs[0]["error"]
    assert s.best["f"] == 2.0


def test_a_cap_needs_a_finite_limit():
    for bad in ("a<=nan", "a<=inf"):
        with pytest.raises(ValueError, match="finite"):
            parse_cap(bad)


def test_enumerate_uses_the_spaces_own_reference(toy):
    sp = ToySpace()
    sp.candidates = lambda: []
    seen = Design("like for like", dict(ToyCase().baseline().fields))
    sp.reference = lambda: seen
    st = Study(ToyCase(), sp, "f", registry=toy)
    out, _ = enum_.run(st, list(st.levels), "f")
    assert list(out) == ["reference: like for like"]
