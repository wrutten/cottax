'''
Sellar declared for the tests of the distributed architectures, as the examples declared it
before their terms-only declaration (`docs/source/examples/distributed_architectures_i.ipynb`),
so the tests' outlines and partitions do not move with the examples: the optimiser at `opt`
over `z1, z2, x1` minimising `f`, or, with `terms`, a bare top and `min f1`, `min f2` stated
beside it, `F` gone (R3). The names are the example's, so a test reads as the recipes it was
pinned against.
'''

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import flat
from cottax.core import ConditionalNode, FunctionalNode
from cottax.core.realisation import implemented


@flat.function('y1')
def D1(z1, z2, x1, y2): return z1**2 + z2 + x1 - 0.2 * y2
@flat.function('y2')
def D2(z1, z2, y1): return abs(y1) ** 0.5 + z1 + z2
@flat.function('f1')
def F1(x1, y1): return x1**2 + y1
@flat.function('f2')
def F2(z2, y2): return z2 + 2.718281828 ** (-y2)
@flat.function('f')
def F(f1, f2): return f1 + f2
@flat.inequality_constraint('g1')
def G1(y1): return 1.0 - y1 / 3.16
@flat.inequality_constraint('g2')
def G2(y2): return y2 / 24.0 - 1.0


def bound(name, lo, hi):
    '''`lo <= x <= hi` as a requirement of its own, a side of zero no place.'''
    x = flat.place(name)
    side = lambda v, purpose: None if v == 0 else flat.place(purpose(name))
    low, high = side(lo, cx.lower), side(hi, cx.upper)
    return ConditionalNode(cx.RelationalCondition(
        (cx.Relation(low, x, cx.Le), cx.Relation(x, high, cx.Le)), (), (),
        tuple(p for p in (low, high) if p is not None)))


BOUNDS = {'z1': (-10.0, 10.0), 'z2': (0.0, 10.0), 'x1': (0.0, 10.0)}


def declared(*, terms: bool = False, restated: bool = False):
    '''Sellar with its optimiser at `opt` over `z1, z2, x1` minimising `f`; with `terms`, a
    bare top and `min f1`, `min f2` stated beside it, `F` gone (R3); with `restated`, `min f`
    stated beside the top as well, for ASO's part.'''
    bounds = {'bounds': {n: bound(n, *b) for n, b in BOUNDS.items()}}
    if terms:
        return flat.declare(D1, D2, F1, F2, G1, G2, {
            'opt': flat.satisfy(design=tuple(BOUNDS)),
            'min_f1': flat.optimise(design=(), minimise='f1'),
            'min_f2': flat.optimise(design=(), minimise='f2'), **bounds})
    extra = {'min_f': flat.optimise(design=(), minimise='f')} if restated else {}
    return flat.declare(D1, D2, F1, F2, F, G1, G2, {
        'opt': flat.optimise(minimise='f', design=tuple(BOUNDS)), **extra, **bounds})


def sellar():
    '''Sellar as declared, the optimiser minimising `f`.'''
    return declared()


def function_node(body, reads, owns):
    '''A function node's definition: `body` over `reads`, owning `owns`.'''
    return implemented(FunctionalNode(tuple(reads), tuple(owns)), body)


z1, z2, x1, y1, y2, f1, f2, f = map(flat.place, ('z1', 'z2', 'x1', 'y1', 'y2', 'f1', 'f2', 'f'))
D1_NODE, D2_NODE, F1_NODE, F2_NODE, F_NODE = map(flat.node, ('D1', 'D2', 'F1', 'F2', 'F'))
G1_NODE, G2_NODE = flat.node(cx.require('G1')), flat.node(cx.require('G2'))
BOUND_NODES = {k: flat.node(cx.N['bounds'][k]) for k in BOUNDS}
SYSTEM, SUBPROBLEM_1, SUBPROBLEM_2 = map(flat.node, ('opt', 'subproblem_1', 'subproblem_2'))
