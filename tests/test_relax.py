'''
`Relax` (`relational/rewrites.py`): relations minimised instead of held, a penalty φ over
their pairs built in the graph; `Hold`, relations held besides; `OuterLoop`, what was fixed
iterated around a problem; and the choices that build them and `Scalarise` for a preset,
`Penalising`, `MultiplierUpdating`, `WeightedScalarising`, and the `RelationalReading` a
preset asks (`relational/consumers/architectures.py`).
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
from cottax.relational.mints import Discrepancy, Updated, Weighted, Weights
from cottax.relational.consumers.architectures import (
    MultiplierUpdating, Penalising, RelationalReading, WeightedScalarising,
)
from cottax.relational.rewrites import (
    Hold, HoldsDriven, NotAPair, NothingHeld, NothingRelaxed, NotOnePerUnknown,
    NotRelationalProblem, OuterLoop, PairNotStated, RelaxesDriven, Scalarise,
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


# ---------------------------------------------------------------- held besides, and an outer loop

def test_hold_appends_each_pair_as_an_equality_and_a_lone_place_at_zero():
    '''What CO's top holds of what its parts relax: the pairs, or each discrepancy at zero.'''
    g = (Plan(linked()) + Hold(N('top'), ((YC, Y), (PHI, None)))).graph
    assert g[N('top')].condition.relations[-2:] == (Relation(YC, Y, Eq), Relation(PHI, None, Eq))
    assert g[N('top')].condition.unknowns == (Z, ZC)
    assert repr(Hold(N('top'), ((YC, Y),))) == 'hold(1 in .top)'


def test_hold_refuses_nothing_held_a_lone_zero_a_function_and_a_driver():
    kinds = lambda op, g: [type(v) for v in refusals(op, g)]
    assert [type(v) for v in violations(Hold, N('top'), ())] == [NothingHeld]
    assert [type(v) for v in violations(Hold, N('top'), ((None, Y),))] == [NotAPair]
    assert kinds(Hold(N('d'), ((YC, Y),)), linked()) == [NotRelationalProblem]
    driven = (Plan(linked()) + absolute.assign(N('sub'), ConstrainedMinimisation)).graph
    assert kinds(Hold(N('sub'), ((YC, Y),)), driven) == [HoldsDriven]
    for v in (*violations(Hold, N('top'), ()), *refusals(Hold(N('sub'), ((YC, Y),)), driven)):
        v.message


def test_an_outer_loop_owns_what_was_fixed_and_holds_it_at_its_update():
    '''ALC's method of multipliers: `w` was read as fixed by `sub`'s φ; the loop owns it,
    holds `w = w⁺`, the update reading the pair, and nests `sub`.'''
    relaxed = (Plan(linked()) + Relax(N('sub'), ((YC, Y),), N('phi'), PHI, (W,), (N('sub'),))).graph
    op = MultiplierUpdating(squared_norm, (W,), N('loop'))(N('sub'), ((YC, Y),))
    g = (Plan(relaxed) + op).graph
    assert isinstance(op, OuterLoop) and op.update_at == Updated()(N('loop'))
    assert g[N('loop')].owns == (W,) and g.within[N('sub')] == N('loop')
    assert g[N('loop')].condition.relations == (Relation(W, Updated()(W), Eq),)
    assert g[op.update_at].reads == (W, YC, Y) and g[op.update_at].owns == (Updated()(W),)
    assert implementation_of(g[op.update_at]) is squared_norm
    assert [type(v) for v in violations(OuterLoop, N('sub'), N('loop'), (W,), (), (), N('u'))] \
        == [NotOnePerUnknown]
    assert repr(op) == 'outer_loop(.w around .sub @ .loop, updated @ ^updated.loop)'


def test_an_outer_loop_updates_every_unknown_it_is_handed_one_node_for_all():
    '''Tosserams et al.'s outer loop: the multipliers `m`, the weights `w` and the last
    inconsistencies `q` the weight update compares against, all three the loop's, updated
    by one node reading them after its parameters and before the pairs.'''
    M, Q = V('m'), V('q')
    relaxed = (Plan(linked()) + Relax(N('sub'), ((YC, Y),), N('phi'), PHI, (W, M), (N('sub'),))).graph
    op = MultiplierUpdating(squared_norm, (M, W, Q), N('loop'), (T,))(N('sub'), ((YC, Y),))
    g = (Plan(relaxed) + op).graph
    assert g[N('loop')].owns == (M, W, Q) and g.within[N('sub')] == N('loop')
    assert g[N('loop')].condition.relations == tuple(
        Relation(u, Updated()(u), Eq) for u in (M, W, Q))
    assert g[op.update_at].reads == (T, M, W, Q, YC, Y)
    assert g[op.update_at].owns == (Updated()(M), Updated()(W), Updated()(Q))


def test_the_relational_reading_answers_a_relational_condition_and_nothing_else():
    sub = linked()[N('sub')].condition
    assert RelationalReading().objectives(sub) == (F,)
    assert RelationalReading().relations(sub) == ((Relation(YC, Y, Eq), (YC, Y)),)
    assert RelationalReading().objectives(object()) == () == RelationalReading().relations(object())
