"""This module implments the CKMDGate."""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

from bqskit.ir.gate import Gate
from bqskit.ir.gates.parameterized.ckm import CKMGate
from bqskit.qis.unitary.unitary import RealVector
from bqskit.qis.unitary.unitarymatrix import UnitaryMatrix
from bqskit.utils.cachedclass import CachedClass


class CKMdgGate(Gate, CachedClass):
    """
    The Cabibbo-Kobayashi-Maskawa dagger single qutrit gate.

    This is the conjugate transpose of the :class:`CKMGate` with the same
    parameters.

    References:
        - Particle Data Group review:
          https://pdg.lbl.gov/2023/reviews/rpp2022-rev-ckm-matrix.pdf

        - https://link.springer.com/article/10.1007/JHEP01(2019)106

    Notes:
        - Due to the current experimental searches for the exact values
          of the mixing parameters, and to allow for beyond standard
          model physics, we provide the user with the flexibility of
          setting each parameter.
    """

    _num_qudits = 1
    _radixes = (3,)
    _num_params = 4

    def get_unitary(self, params: RealVector = []) -> UnitaryMatrix:
        """Return the unitary for this gate, see :class:`Unitary` for more."""
        self.check_parameters(params)
        return CKMGate().get_unitary(params).dagger

    def get_grad(self, params: RealVector = []) -> npt.NDArray[np.complex128]:
        """
        Return the gradient for this gate.

        See :class:`~bqskit.ir.gate.Gate` for more info.
        """
        self.check_parameters(params)

        return np.transpose(CKMGate().get_grad(params).conj(), (0, 2, 1))
