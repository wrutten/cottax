'''
`Relax` (`relational/rewrites.py`): relations minimised instead of held, a penalty φ over
their pairs built in the graph; and the choices that build it and `Scalarise` for a preset,
`Penalising` and `WeightedScalarising` (`relational/consumers/architectures.py`).
'''

import jax.numpy as jnp
import pytest
from jax.tree_util import GetAttrKey

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import absolute, flat
from cottax.core import ConditionalNode, FunctionalNode
from cottax.core.frozen import OrderedMap, violations
from cottax.core.plan import Plan
from cottax.core.realisation import Implementation, implementation_of, implemented
from cottax.pytree.path import NodePath, VarPath
from cottax.relational import Eq, Le, Min, Objective, Relation, RelationalCondition, Relax
from cottax.relational.contracts import ConstrainedMinimisation
from cottax.relational.mints import Discrepancy, Weighted, Weights
from cottax.relational.consumers.architectures import Penalising, WeightedScalarising
from cottax.relational.rewrites import (
    NotAPair, NothingRelaxed, NotRelationalProblem, PairNotStated, RelaxesDriven, Scalarise,
)
from graphs import graph_of, refusals


def V(*keys) -> VarPath:
    return VarPath(tuple(GetAttrKey(k) for k in keys))


def N(*keys) -> NodePath:
    return NodePath(tuple(GetAttrKey(k) for k in keys))


X, Y, YC, Z, ZC, F, T, W, PHI = (V(s) for s in 'x y yc z zc f t w phi'.split())


def call(reads, owns):
    return implemented(FunctionalNode(tuple(reads), tuple(owns)), lambda *a: None)


def linked():
    '''`sub` over `x` and its copy `yc` of `y`, holding `yc = y` and minimising `f`; `top`
    over `z` and `zc`, holding `zc = z`.'''
    return graph_of(OrderedMap({
        N('d'):   call([X, YC], [Y]),
        N('obj'): call([X, Y], [F]),
        N('e'):   call([ZC], [V('g')]),
        N('sub'): RelationalCondition((Relation(YC, Y, Eq),), (Objective(F, Min),), (X, YC), ()),
        N('top'): RelationalCondition((Relation(ZC, Z, Eq), Relation(V('g'), None, Le)), (),
                                      (Z, ZC), ()),
    }))


def test_relax_takes_the_relation_off_and_has_into_minimise_phi_over_the_pair():
    g = (Plan(linked()) + Relax(N('sub'), ((YC, Y),), N('phi'), PHI, sources=(N('sub'),))).graph
    sub = g[N('sub')].condition
    assert sub.relations == () and sub.objectives == (Objective(F, Min), Objective(PHI, Min))
    assert sub.unknowns == (X, YC)
    assert g[N('phi')].reads == (YC, Y) and g[N('phi')].owns == (PHI,)


def test_phi_reads_the_parameters_then_the_pairs_and_into_need_not_be_a_source():
    '''A pair may be held by another problem than the one minimising φ (CO's targets, held
    by the top, priced in a subproblem); either way round, `y = yc` or `yc = y`.'''
    op = Relax(N('sub'), ((YC, Y), (Z, ZC)), N('phi'), PHI, parameters=(W,),
               sources=(N('sub'), N('top')))
    g = (Plan(linked()) + op).graph
    assert g[N('phi')].reads == (W, YC, Y, Z, ZC)
    assert g[N('top')].condition.relations == (Relation(V('g'), None, Le),)
    assert g[N('sub')].condition.relations == ()


def test_with_no_source_phi_only_reads_the_pairs():
    '''ATC's system prices every pair its subproblems were relaxed off already.'''
    g = (Plan(linked()) + Relax(N('top'), ((YC, Y),), N('phi'), PHI)).graph
    assert g[N('sub')].condition.relations == (Relation(YC, Y, Eq),)
    assert g[N('top')].condition.objectives == (Objective(PHI, Min),)


def test_relax_refuses_no_pair_an_odd_pair_a_driver_an_unstated_pair_and_a_function():
    kinds = lambda op, g: [type(v) for v in refusals(op, g)]
    relax = lambda into, pairs, sources=(N('sub'),): Relax(into, pairs, N('phi'), PHI, sources=sources)
    assert [type(v) for v in violations(Relax, N('sub'), (), N('phi'), PHI)] == [NothingRelaxed]
    assert [type(v) for v in violations(Relax, N('sub'), ((YC, Y, X),), N('phi'), PHI)] == [NotAPair]
    assert kinds(relax(N('sub'), ((Z, ZC),)), linked()) == [PairNotStated]
    assert kinds(relax(N('d'), ((YC, Y),)), linked()) == [NotRelationalProblem]
    driven = (Plan(linked()) + absolute.assign(N('sub'), ConstrainedMinimisation)).graph
    assert kinds(relax(N('sub'), ((YC, Y),)), driven) == [RelaxesDriven]
    for v in (*violations(Relax, N('sub'), (), N('phi'), PHI),
              *violations(Relax, N('sub'), ((YC, Y, X),), N('phi'), PHI)):
        v.message
    for op, g in ((relax(N('sub'), ((Z, ZC),)), linked()),
                  (relax(N('d'), ((YC, Y),)), linked()), (relax(N('sub'), ((YC, Y),)), driven)):
        for v in refusals(op, g):
            v.message
    assert repr(relax(N('sub'), ((YC, Y),))) == 'relax(1 pairs off .sub -> min .phi in .sub @ .phi)'


def squared_norm(*pairs):
    '''Σ (a − b)² over the pairs, each pair's two places in turn.'''
    return sum((a - b) ** 2 for a, b in zip(pairs[0::2], pairs[1::2]))


def weighted_sum(weights, *objectives):
    return jnp.dot(weights, jnp.stack(objectives))


def test_penalising_builds_relax_at_the_discrepancy_with_its_body():
    place = absolute.derived.place_at(N('sub'))
    op = Penalising(squared_norm, (W,))(N('sub'), place, ((YC, Y),), (N('sub'),))
    assert (op.at, op.discrepancy, op.parameters) == (Discrepancy()(N('sub')), Discrepancy()(place), (W,))
    assert implementation_of((Plan(linked()) + op).graph[op.at]) is squared_norm
    fold = WeightedScalarising(weighted_sum)(N('sub'), place)
    assert (fold.at, fold.weights, fold.weighted) == (Weighted()(N('sub')), Weights()(place), Weighted()(place))


def test_relax_then_scalarise_minimises_the_objective_plus_the_penalty():
    '''`x = t` held, then relaxed: `min (x − 1)² + w (x − t)²`, folded by the weights `(1, w)`,
    is `x = (1 + w t) / (1 + w)`: 2 for `t = 3`, `w = 1`, and towards `t` as `w` grows.'''
    @flat.function('f')
    def bowl(x):
        return (x - 1.0) ** 2

    p = flat.node('p')
    held = RelationalCondition((Relation(flat.place('x'), flat.place('t'), Eq),),
                               (Objective(flat.place('f'), Min),), (flat.place('x'),), (flat.place('t'),))
    model = cx.absolute.declare(bowl, {'p': ConditionalNode(held)})
    relax = Penalising(squared_norm)(p, flat.derived.place_at(p),
                                     ((flat.place('x'), flat.place('t')),), (p,))
    folded = model + relax + WeightedScalarising(weighted_sum)(p, flat.derived.place_at(p))
    assert folded.graph[p].condition.reads_outside == ()          # `t` read by φ now
    ran = folded + flat.drive(cx.ScipyMinimize())
    for w, at in ((1.0, 2.0), (3.0, 2.5)):
        out = flat.run(ran, {cx.Start: {'x': 0.0},
                             cx.Inputs: {'t': 3.0, cx.weights('p'): jnp.array([1.0, w])}})
        assert float(out['x']) == pytest.approx(at, abs=1e-5), w
