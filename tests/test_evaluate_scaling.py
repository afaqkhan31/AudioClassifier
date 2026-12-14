import json

import numpy as np
import pytest

from sns_audio.evaluate import confusion_matrix, evaluate
from sns_audio.scaling import Standardizer


def test_confusion_matrix_and_metrics_by_hand():
    y_true = [0, 0, 0, 1, 1, 2, 2, 2, 2]
    y_pred = [0, 0, 1, 1, 1, 2, 2, 0, 2]
    cm = confusion_matrix(y_true, y_pred)
    assert cm.tolist() == [[2, 1, 0], [0, 2, 0], [1, 0, 3]]
    m = evaluate(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(7 / 9)
    # class 0: P = 2/3, R = 2/3 -> F1 2/3 ; class 1: P = 2/3, R = 1 -> F1 0.8 ; class 2: P = 1, R = 3/4 -> F1 6/7
    assert m["per_class"]["speech"]["f1"] == pytest.approx(2 / 3)
    assert m["per_class"]["music"]["f1"] == pytest.approx(0.8)
    assert m["per_class"]["noise"]["f1"] == pytest.approx(6 / 7)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 6 / 7) / 3)


def test_metrics_handle_class_never_predicted():
    m = evaluate([0, 1, 2], [0, 0, 0])
    assert m["per_class"]["music"]["precision"] == 0.0 and np.isfinite(m["macro_f1"])


def test_standardizer_fit_on_train_only_and_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 3.0, size=(500, 4))
    x[:, 2] = 1.0                                   # constant feature must not blow up
    sc = Standardizer().fit(x)
    z = sc.transform(x)
    assert np.allclose(z.mean(0), 0, atol=1e-5) and np.allclose(z[:, [0, 1, 3]].std(0), 1, atol=1e-5)
    assert np.all(np.isfinite(z))
    p = tmp_path / "scaler.json"
    sc.save(str(p), ["a", "b", "c", "d"])
    sc2 = Standardizer.load(str(p))
    assert np.allclose(sc2.transform(x), z)
    assert json.load(open(p))["feature_names"] == ["a", "b", "c", "d"]
