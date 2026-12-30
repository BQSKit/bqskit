from __future__ import annotations

import numpy as np
import pytest

from bqskit.ir.gate import Gate
from bqskit.ir.gates import CKMdgGate
from bqskit.ir.gates import CKMGate

PARAMS = [
    [0.0, 0.0, 0.0, 0.0],
    [np.pi / 2, np.pi / 2, 0.0, 0.0],
    [0.3, -1.1, 2.0, 0.7],
]


@pytest.mark.parametrize('params', PARAMS)
def test_ckmdg_is_adjoint_of_ckm(params: list[float]) -> None:
    ckm = CKMGate().get_unitary(params)
    ckmdg = CKMdgGate().get_unitary(params)
    assert np.allclose(ckmdg @ ckm, np.identity(3))


@pytest.mark.parametrize('gate', [CKMGate(), CKMdgGate()])
@pytest.mark.parametrize('params', PARAMS)
def test_grad(gate: Gate, params: list[float]) -> None:
    eps = 1e-6
    grad = gate.get_grad(params)
    for i in range(gate.num_params):
        step = np.zeros(gate.num_params)
        step[i] = eps
        plus = gate.get_unitary(np.array(params) + step).numpy
        minus = gate.get_unitary(np.array(params) - step).numpy
        assert np.allclose(grad[i], (plus - minus) / (2 * eps), atol=1e-8)
