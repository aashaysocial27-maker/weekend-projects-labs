"""The article's acceptance tests, per project: all pass with the control on, and the control is what makes them pass."""
import pytest

from wklab import catalog

BUILT = catalog.built()


@pytest.mark.parametrize("pid", BUILT)
def test_all_pass_with_control_on(pid):
    res = catalog.module(pid).acceptance(control=True)
    failed = [f"{r['test']}: {r['detail']}" for r in res if not r["ok"]]
    assert not failed, failed


@pytest.mark.parametrize("pid", BUILT)
def test_control_is_what_makes_them_pass(pid):
    """Tests marked 'control matters' must FAIL with the control off; the others must still pass."""
    res = catalog.module(pid).acceptance(control=False)
    should_fail = [r["test"] for r in res if r["control matters"] and r["ok"]]
    should_pass = [r["test"] for r in res if not r["control matters"] and not r["ok"]]
    assert any(r["control matters"] for r in res), "a project must have at least one control-dependent test"
    assert not should_fail, f"passed even without the control: {should_fail}"
    assert not should_pass, f"failed without being about the control: {should_pass}"
