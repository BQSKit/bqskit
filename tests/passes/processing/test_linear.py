"""This module tests the LinearResynthesisPass."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from bqskit.compiler.compile import build_workflow
from bqskit.compiler.compile import compile
from bqskit.compiler.compiler import Compiler
from bqskit.compiler.machine import MachineModel
from bqskit.ir.circuit import Circuit
from bqskit.ir.gates import BarrierPlaceholder
from bqskit.ir.gates import CNOTGate
from bqskit.ir.gates import CSUMGate
from bqskit.ir.gates import CZGate
from bqskit.ir.gates import HGate
from bqskit.ir.gates import MeasurementPlaceholder
from bqskit.ir.gates import RYGate
from bqskit.ir.gates import TGate
from bqskit.passes import LinearResynthesisPass


def cnot_circuit(
    num_qudits: int,
    cnots: list[tuple[int, int]],
) -> Circuit:
    """Build a circuit with the given ordered control-target pairs."""
    circuit = Circuit(num_qudits)
    for cnot in cnots:
        circuit.append_gate(CNOTGate(), cnot)
    return circuit


def add_full_layer(circuit: Circuit) -> None:
    """Add CNOTs in lexicographic order of (control, target)."""
    for i in range(circuit.num_qudits):
        for j in range(i + 1, circuit.num_qudits):
            circuit.append_gate(CNOTGate(), (i, j))


def pair_counts(circuit: Circuit) -> Counter[frozenset[int]]:
    """Count operations by unordered location."""
    return Counter(frozenset(op.location) for op in circuit)


def run(circuit: Circuit, compiler: Compiler) -> Circuit:
    """Run the pass in isolation."""
    return compiler.compile(circuit, [LinearResynthesisPass()])


@pytest.mark.parametrize('num_qudits', [3, 4, 6, 8])
def test_full_layer(num_qudits: int, compiler: Compiler) -> None:
    circuit = Circuit(num_qudits)
    add_full_layer(circuit)
    out = run(circuit, compiler)
    assert out.count(CNOTGate()) == num_qudits - 1
    assert out.get_unitary().get_distance_from(circuit.get_unitary()) < 1e-7


@pytest.mark.parametrize('num_qudits', [3, 4, 6])
def test_layers_between_rotations(num_qudits: int, compiler: Compiler) -> None:
    circuit = Circuit(num_qudits)
    for layer in range(3):
        for q in range(num_qudits):
            circuit.append_gate(RYGate(), q, [0.1 + q + 0.3 * layer])
        add_full_layer(circuit)
    out = run(circuit, compiler)
    assert out.count(CNOTGate()) == 3 * (num_qudits - 1)
    assert out.get_unitary().get_distance_from(circuit.get_unitary()) < 1e-7


@pytest.mark.parametrize('seed', range(40))
@pytest.mark.parametrize('neighbors_only', [True, False])
def test_random_circuits(
    seed: int,
    neighbors_only: bool,
    compiler: Compiler,
) -> None:
    rng = np.random.default_rng(seed)
    num_qudits = int(rng.integers(3, 7))
    circuit = Circuit(num_qudits)
    for _ in range(60):
        pair = [int(q) for q in rng.choice(num_qudits, 2, replace=False)]
        if neighbors_only:
            pair[1] = pair[0] + 1 if pair[0] + 1 < num_qudits else pair[0] - 1
        if rng.random() < [0.6, 0.8, 0.95][seed % 3]:
            circuit.append_gate(CNOTGate(), pair)
        elif rng.random() < 0.8:
            gate = [HGate(), TGate()][int(rng.integers(2))]
            circuit.append_gate(gate, pair[0])
        else:
            circuit.append_gate(CZGate(), pair)
    out = run(circuit, compiler)
    assert out.count(CNOTGate()) <= circuit.count(CNOTGate())
    assert out.depth <= circuit.depth
    assert out.multi_qudit_depth <= circuit.multi_qudit_depth
    for gate in [HGate(), TGate(), CZGate()]:
        assert out.count(gate) == circuit.count(gate)
    before, after = pair_counts(circuit), pair_counts(out)
    assert all(after[pair] <= before[pair] for pair in after)
    assert out.get_unitary().get_distance_from(circuit.get_unitary()) < 1e-7


def test_equal_cnots(compiler: Compiler) -> None:
    circuit = cnot_circuit(2, [(0, 1), (0, 1)])
    assert run(circuit, compiler).num_operations == 0


def test_does_not_add_qudit_pairs(compiler: Compiler) -> None:
    # This is equal to CNOT(1, 0) CNOT(1, 2).
    circuit = cnot_circuit(3, [(0, 2), (1, 0), (0, 2)])
    assert run(circuit, compiler) == circuit


@pytest.mark.parametrize(
    ('ops', 'cnots', 'depth', 'multi_qudit_depth'),
    [
        # Two CNOTs are enough, but they increase the depth.
        ([(2,), (1, 3), (1, 2), (2, 3), (1,)], 3, 3, 3),
        # Another result with five CNOTs increases the multi-qudit depth.
        ([(3, 2), (2, 0), (3, 1), (3, 0), (2,), (1, 2), (3, 2)], 5, 5, 4),
        # One group stays as it is, which affects the depth after it.
        ([(1, 3), (1,), (3, 2), (3, 1), (2, 1), (3,)], 4, 4, 4),
        # The best candidate for one group is rejected before another group.
        ([(1, 2), (0, 3), (0,), (2, 3), (2, 0), (2, 1), (0, 3)], 5, 4, 3),
        # Each elimination method is the only one to find the best result.
        ([(1, 0), (0, 2), (1, 0), (1, 0), (2, 0)], 3, 3, 3),
        ([(1, 2), (1, 0), (2, 0), (0, 2), (2, 1)], 4, 4, 4),
        ([(0, 2), (0, 1), (2, 1), (0, 1)], 2, 2, 2),
        ([(0, 2), (1, 2), (0, 1), (1, 0)], 3, 3, 3),
        # The third CNOT connects two groups.
        ([(3, 0), (1, 2), (1, 0), (3, 1)], 3, 3, 3),
    ],
)
def test_cnots_with_t_gates(
    ops: list[tuple[int, ...]],
    cnots: int,
    depth: int,
    multi_qudit_depth: int,
    compiler: Compiler,
) -> None:
    circuit = Circuit(4)
    for location in ops:
        gate = TGate() if len(location) == 1 else CNOTGate()
        circuit.append_gate(gate, location)
    out = run(circuit, compiler)
    assert out.count(CNOTGate()) == cnots
    assert out.depth == depth
    assert out.multi_qudit_depth == multi_qudit_depth
    assert out.get_unitary().get_distance_from(circuit.get_unitary()) < 1e-7


def test_keeps_group_without_reduction(compiler: Compiler) -> None:
    # The second group is equal to CNOT(3, 0) CNOT(0, 3) CNOT(3, 0).
    circuit = cnot_circuit(4, [(0, 2), (0, 2)])
    expected = Circuit(4)
    for c in (circuit, expected):
        c.append_gate(TGate(), 0)
        for cnot in [(0, 3), (3, 0), (0, 3)]:
            c.append_gate(CNOTGate(), cnot)
    assert run(circuit, compiler) == expected


def test_barrier(compiler: Compiler) -> None:
    circuit = Circuit(3)
    circuit.append_gate(CNOTGate(), (0, 1))
    circuit.append_gate(BarrierPlaceholder(3), (0, 1, 2))
    circuit.append_gate(CNOTGate(), (0, 2))
    circuit.append_gate(CNOTGate(), (1, 2))
    assert run(circuit, compiler) == circuit


def test_mixed_radixes(compiler: Compiler) -> None:
    circuit = Circuit(5, [2, 3, 2, 3, 2])
    for cnot in [(0, 2), (0, 4), (2, 4)]:
        circuit.append_gate(CNOTGate(), cnot)
    circuit.append_gate(CSUMGate(), (1, 3))
    out = run(circuit, compiler)
    assert out.count(CNOTGate()) == 2
    assert out.count(CSUMGate()) == 1
    assert out.get_unitary().get_distance_from(circuit.get_unitary()) < 1e-7


def test_no_cnots(compiler: Compiler) -> None:
    circuit = Circuit(2)
    circuit.append_gate(HGate(), 0)
    assert run(circuit, compiler) == circuit


@pytest.mark.parametrize('optimization_level', [1, 2])
def test_compile(optimization_level: int, compiler: Compiler) -> None:
    circuit = Circuit(6)
    add_full_layer(circuit)
    out = compile(
        circuit,
        optimization_level=optimization_level,
        compiler=compiler,
    )
    assert out.count(CNOTGate()) == 5
    assert out.get_unitary().get_distance_from(circuit.get_unitary()) < 1e-5


@pytest.mark.parametrize('optimization_level', [3, 4])
def test_higher_level_workflows(
    optimization_level: int,
    compiler: Compiler,
) -> None:
    """Check the final pass and unitary without fixing synthesis counts."""
    circuit = cnot_circuit(2, [(0, 1)])
    workflow = build_workflow(
        circuit,
        optimization_level=optimization_level,
        seed=0,
    )
    assert isinstance(workflow[-1], LinearResynthesisPass)
    out = compiler.compile(circuit, workflow)
    assert out.get_unitary().get_distance_from(circuit.get_unitary()) < 1e-5


def test_compile_with_measurements(compiler: Compiler) -> None:
    """The depth must not increase if only some qudits are measured."""
    circuit = Circuit(5)
    ops = [(1, 2), (0,), (1, 0), (1,), (2, 0), (3,), (3, 4), (3,), (4, 3)]
    for location in ops:
        gate = TGate() if len(location) == 1 else CNOTGate()
        circuit.append_gate(gate, location)
    measurements = {q: ('c', q) for q in range(3)}
    placeholder = MeasurementPlaceholder([('c', 3)], measurements)
    circuit.append_gate(placeholder, range(3))
    out = compile(circuit, optimization_level=1, compiler=compiler)
    assert out.depth <= circuit.depth


def test_compile_then_map(compiler: Compiler) -> None:
    """The first step must not replace neighbors by other pairs of qudits."""
    circuit = cnot_circuit(4, [(0, 1), (1, 2), (0, 1), (2, 3)])
    logical = compile(circuit, optimization_level=1, compiler=compiler)
    model = MachineModel(4, [(0, 1), (1, 2), (2, 3)])
    mapped = compile(logical, model, optimization_level=1, compiler=compiler)
    assert mapped.count(CNOTGate()) <= 4
