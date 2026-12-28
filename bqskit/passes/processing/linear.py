"""This module implements the LinearResynthesisPass."""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from bqskit.compiler.basepass import BasePass
from bqskit.compiler.passdata import PassData
from bqskit.ir.circuit import Circuit
from bqskit.ir.gates.constant.cx import CNOTGate
from bqskit.ir.operation import Operation

_logger = logging.getLogger(__name__)

# The control and target of every CNOT.
CNOTList = list[tuple[int, int]]


class _Region:
    """A group of CNOTs that can be executed back-to-back."""

    def __init__(self) -> None:
        self.cnots: CNOTList = []
        self.active: set[int] = set()
        """Qudits on which no later operation outside of the region exists."""

        self.closed = False
        """True if an operation outside of the region depends on the region."""

        self.position = 0
        """The index of the region in the list built by `_collect`."""

    @property
    def qudits(self) -> list[int]:
        """The qudits that the region acts on."""
        return sorted({qudit for cnot in self.cnots for qudit in cnot})


class LinearResynthesisPass(BasePass):
    """
    Reduce CNOT-only regions by resynthesizing linear reversible functions.

    A group of CNOT gates implements a linear reversible function, which is
    an invertible matrix over GF(2). This pass collects groups of CNOTs
    greedily and synthesizes each matrix with Gaussian elimination. There is no
    limit on the number of qudits in a group, and the pass does not use
    numerical instantiation. It replaces a group only if

    - the result has fewer CNOTs,
    - the result uses each unordered pair of qudits at most as often, and
    - neither the depth nor the multi-qudit depth of the circuit increases.

    The pass preserves undirected connectivity on a mapped circuit.

    Note:
        This pass is meant to run at the end of a workflow. It does not
        increase the CNOT count or the depth of its input, but the passes that
        run after it, for example partitioning and mapping, can give a worse
        result for a circuit with fewer CNOTs.
    """

    async def run(self, circuit: Circuit, data: PassData) -> None:
        """Replace CNOT regions that admit a shorter implementation."""
        num_before = circuit.count(CNOTGate())
        if num_before < 2:
            return

        items = _collect(circuit)
        candidates = {
            i: _find_candidates(item.cnots)
            for i, item in enumerate(items) if isinstance(item, _Region)
        }
        if not any(candidates.values()):
            return

        _replace(items, candidates, circuit.num_qudits)

        new_circuit = Circuit(circuit.num_qudits, circuit.radixes)
        for item in items:
            if isinstance(item, Operation):
                new_circuit.append(item)
                continue
            for cnot in item.cnots:
                new_circuit.append_gate(CNOTGate(), cnot)

        num_after = new_circuit.count(CNOTGate())
        if num_after < num_before:
            _logger.debug(f'Reduced CNOTs from {num_before} to {num_after}.')
            circuit.become(new_circuit, False)


def _collect(circuit: Circuit) -> list[Operation | _Region]:
    """Split `circuit` into an ordered list of operations and regions."""
    items: list[Operation | _Region | None] = []
    region_of: dict[int, _Region] = {}

    def leave(qudit: int) -> None:
        region = region_of.pop(qudit, None)
        if region is not None:
            region.active.remove(qudit)
            region.closed = True

    for op in circuit:
        if not isinstance(op.gate, CNOTGate):
            for qudit in op.location:
                leave(qudit)
            items.append(op)
            continue

        control, target = op.location
        region = region_of.get(control)
        if region is not None and region is region_of.get(target):
            region.cnots.append((control, target))
            continue

        # Nothing depends on an open region, so it can move to the end of the
        # list and absorb a qudit or another open region. A closed region has
        # to stay where it is.
        merged = _Region()
        for qudit in (control, target):
            region = region_of.get(qudit)
            if region is None or region.closed:
                continue
            items[region.position] = None
            small, large = sorted((merged, region), key=lambda r: len(r.cnots))
            large.cnots.extend(small.cnots)
            large.active |= small.active
            merged = large

        merged.cnots.append((control, target))
        merged.active |= {control, target}
        for qudit in merged.active:
            region_of[qudit] = merged
        merged.position = len(items)
        items.append(merged)

    return [item for item in items if item is not None]


def _find_candidates(cnots: CNOTList) -> list[CNOTList]:
    """Return shorter CNOT lists for the function of `cnots`, best first."""
    qudits = sorted({qudit for cnot in cnots for qudit in cnot})
    if len(cnots) < len(qudits):
        # The CNOTs connect all qudits. If they form a tree, none is redundant.
        return []

    index = {qudit: i for i, qudit in enumerate(qudits)}
    matrix = np.eye(len(qudits), dtype=np.bool_)
    inverse = np.eye(len(qudits), dtype=np.bool_)
    for control, target in cnots:
        matrix[index[target]] ^= matrix[index[control]]
    for control, target in reversed(cnots):
        inverse[index[target]] ^= inverse[index[control]]

    # The inverse describes the reversed circuit, and the transposed matrix the
    # reversed circuit with control and target exchanged. All of them have the
    # same cost, but elimination gives different results.
    results = [
        _eliminate(matrix),
        _eliminate(inverse)[::-1],
        [(t, c) for c, t in reversed(_eliminate(matrix.T))],
        [(t, c) for c, t in _eliminate(inverse.T)],
    ]
    available = Counter(frozenset(cnot) for cnot in cnots)
    candidates = []
    for result in sorted(results, key=len):
        if len(result) >= len(cnots):
            break
        candidate = [(qudits[c], qudits[t]) for c, t in result]
        used = Counter(frozenset(cnot) for cnot in candidate)
        if all(n <= available[pair] for pair, n in used.items()):
            candidates.append(candidate)
    return candidates


def _eliminate(matrix: npt.NDArray[np.bool_]) -> CNOTList:
    """Synthesize an invertible GF(2) `matrix` with Gaussian elimination."""
    mat = matrix.copy()
    n = len(mat)
    row_ops: CNOTList = []

    def add_row(source: int, dest: int) -> None:
        mat[dest] ^= mat[source]
        row_ops.append((source, dest))

    for col in range(n):
        if not mat[col, col]:
            add_row(next(r for r in range(col + 1, n) if mat[r, col]), col)
        for row in range(col + 1, n):
            if mat[row, col]:
                add_row(col, row)

    for col in reversed(range(n)):
        for row in range(col):
            if mat[row, col]:
                add_row(col, row)

    # The row operations reduce the matrix to the identity, and each one is its
    # own inverse, so the reversed list builds the matrix.
    return row_ops[::-1]


class _Paths:
    """The lengths of the longest paths that end on each qudit."""

    def __init__(self, num_qudits: int) -> None:
        self.depth = [0] * num_qudits
        self.multi_qudit_depth = [0] * num_qudits

    def extend(self, location: Sequence[int]) -> None:
        """Add an operation at `location`."""
        depth = max(self.depth[q] for q in location) + 1
        multi_qudit_depth = max(self.multi_qudit_depth[q] for q in location)
        multi_qudit_depth += len(location) > 1
        for qudit in location:
            self.depth[qudit] = depth
            self.multi_qudit_depth[qudit] = multi_qudit_depth

    def get(self, qudits: Iterable[int]) -> list[tuple[int, int]]:
        """Return both lengths for each of the `qudits`."""
        return [(self.depth[q], self.multi_qudit_depth[q]) for q in qudits]

    def set(
        self,
        qudits: Iterable[int],
        lengths: list[tuple[int, int]],
    ) -> None:
        """Set both lengths for each of the `qudits`."""
        for q, length in zip(qudits, lengths):
            self.depth[q], self.multi_qudit_depth[q] = length


def _replace(
    items: list[Operation | _Region],
    candidates: dict[int, list[CNOTList]],
    num_qudits: int,
) -> None:
    """Replace regions if no path becomes longer than the critical path."""
    # The longest paths that start after each region.
    after: dict[int, list[tuple[int, int]]] = {}
    paths = _Paths(num_qudits)
    for i, item in reversed(list(enumerate(items))):
        if isinstance(item, Operation):
            paths.extend(item.location)
            continue
        if candidates[i]:
            after[i] = paths.get(item.qudits)
        for cnot in reversed(item.cnots):
            paths.extend(cnot)
    max_depth = max(paths.depth)
    max_multi_qudit_depth = max(paths.multi_qudit_depth)

    # Go forward through the new circuit, so the paths before a region already
    # include the replacements of earlier regions.
    paths = _Paths(num_qudits)
    for i, item in enumerate(items):
        if isinstance(item, Operation):
            paths.extend(item.location)
            continue
        qudits = item.qudits
        before = paths.get(qudits)
        for candidate in candidates[i]:
            for cnot in candidate:
                paths.extend(cnot)
            if all(
                d0 + d1 <= max_depth and m0 + m1 <= max_multi_qudit_depth
                for (d0, m0), (d1, m1) in zip(paths.get(qudits), after[i])
            ):
                item.cnots = candidate
                break
            paths.set(qudits, before)
        else:
            for cnot in item.cnots:
                paths.extend(cnot)
