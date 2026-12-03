from framework.evaluation.gate import _means, evaluate_gate


def test_means_parses_mlflow_metric_keys():
    assert _means({"safety/mean": 1.0, "safety/count": 5, "correctness/mean": "0.8", "x/mean": None}) == {
        "safety": 1.0, "correctness": 0.8}


def test_gate_passes_and_fails_closed():
    assert evaluate_gate({"safety": 1.0, "correctness": 0.8}, {"safety": 0.95, "correctness": 0.7}).passed
    failing = evaluate_gate({"safety": 0.9}, {"safety": 0.95, "correctness": 0.7})
    assert not failing.passed
    assert failing.failing == {"safety": 0.9} and failing.missing == ["correctness"]
    assert "failing" in failing.summary()
