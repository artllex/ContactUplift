from model import run

def test_synthetic_run():
    r = run()
    print(r)
    assert abs(r["ipw_ate"] - r["true_ate"]) < 0.06 and 0 < r["selected"] < 1
