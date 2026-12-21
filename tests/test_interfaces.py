"""The standalone interface comparison emits a JSON record for each map."""

import json

import numpy as np
from interfaces import scores


def test_interface_scores_json():
    reference = np.array([[True, True, False]])
    trial = np.array([[False, True, False]])
    valid = np.ones_like(reference)

    result = json.loads(json.dumps(scores(reference, trial, valid)))
    assert result["reference"] == 2
    assert result["predicted"] == 1
    # Each ratio needs just one floating-point division of integer counts.
    tol = 2 * np.finfo(float).eps
    np.testing.assert_allclose(result["recall"], [0.5, 1, 1], rtol=tol)
    np.testing.assert_allclose(result["precision"], [1, 1, 1], rtol=tol)

    empty = json.loads(json.dumps(scores(reference, np.zeros_like(trial), valid)))
    assert empty["predicted"] == 0
    assert empty["precision"] == [None, None, None]
