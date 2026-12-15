'''
`Relax` (`relational/rewrites.py`): a constraint minimised instead of held, a penalty φ over
its equalities built in the graph; `Duplicate`, a condition copied, owning nothing, to relax
one consistency in several problems; `Hold`, relations held besides; `OuterLoop`, what was fixed
iterated around a problem; and the choices that build them and `Scalarise` for a preset,
`Penalising`, `MultiplierUpdating`, `WeightedScalarising`, and the `RelationalReading` a
preset asks (`relational/consumers/architectures.py`).
'''

import jax.numpy as jnp
import pytest
from jax.tree_util import GetAttrKey

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import absolute, flat
from cottax.core import ConditionalNode, FunctionalNode, Insert
from cottax.core.frozen import OrderedMap, violations
from cottax.core.plan import Plan
from cottax.core.realisation import Implementation, implementation_of, implemented
from cottax.pytree.path import NodePath, VarPath
from cottax.consumers.architectures import Combine
from cottax.relational import (
    Duplicate, Eq, Le, Min, Objective, Relation, RelationalCondition, Relax,
)
from cottax.relational.contracts import ConstrainedMinimisation
from cottax.relational.mints import Discrepancy, Updated, Weighted, Weights
from cottax.relational.consumers.architectures import (
    MultiplierUpdating, Penalising, RelationalReading, WeightedScalarising,
)
from cottax.relational.rewrites import (
    Hold, HoldsDriven, NotAPair, NotEqualitiesAlone, NothingDuplicated, NothingHeld,
    NothingRelaxed, NotOnePerUnknown, NotRelationalProblem, OuterLoop, PairNotStated,
    RelaxesDriven, Scalarise,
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


def stated():
    '''`linked`, its consistency stated apart: `sub` over `x` and `yc` minimising `f`; `link`
    stating `yc = y` and `z = zc`, owning nothing; `top` over `z` and `zc`, holding `g <= 0`.'''
    return graph_of(OrderedMap({
        N('d'):    call([X, YC], [Y]),
        N('obj'):  call([X, Y], [F]),
        N('e'):    call([ZC], [V('g')]),
        N('sub'):  RelationalCondition((), (Objective(F, Min),), (X, YC), ()),
        N('link'): RelationalCondition((Relation(YC, Y, Eq), Relation(Z, ZC, Eq)), (), (), ()),
        N('top'):  RelationalCondition((Relation(V('g'), None, Le),), (), (Z, ZC), ()),
    }))


def relaxed_into_sub(parameters=()):
    '''`link` relaxed in place, φ reading `parameters`, and combined into `sub`.'''
    return (Plan(stated()) + Relax(N('link'), N('phi'), PHI, parameters)
            + Combine(N('sub'), (N('sub'), N('link')), RelationalCondition)).graph


def test_relax_replaces_a_constraint_by_min_phi_over_its_equalities():
    '''The link holds nothing now, minimises φ and reads nothing from outside; φ reads each
    equality's two sides, in the order the condition states them, either way round.'''
    g = (Plan(stated()) + Relax(N('link'), N('phi'), PHI, (W,))).graph
    link = g[N('link')].condition
    assert link.relations == () and link.objectives == (Objective(PHI, Min),)
    assert link.unknowns == () and link.reads_outside == ()
    assert g[N('phi')].reads == (W, YC, Y, Z, ZC) and g[N('phi')].owns == (PHI,)


def test_a_relaxed_constraint_combined_into_a_problem_is_minimised_beside_its_objective():
    g = relaxed_into_sub()
    sub = g[N('sub')].condition
    assert sub.relations == () and sub.objectives == (Objective(F, Min), Objective(PHI, Min))
    assert sub.unknowns == (X, YC) and N('link') not in g


def test_relax_refuses_a_node_stating_more_than_equalities_a_function_and_a_driver():
    '''One constraint of equalities alone: not a problem minimising an objective (relax its
    constraint before combining it in), not an inequality, nor nothing at all.'''
    kinds = lambda op, g: [type(v) for v in refusals(op, g)]               # noqa: E731
    relax = lambda node: Relax(node, N('phi'), PHI)                         # noqa: E731
    assert kinds(relax(N('sub')), stated()) == [NotEqualitiesAlone]
    assert kinds(relax(N('top')), stated()) == [NotEqualitiesAlone]
    assert kinds(relax(N('d')), stated()) == [NotRelationalProblem]
    bare = ConditionalNode(RelationalCondition((), (), (V('u'),), ()))          # a bare top (R9)
    bare = (Plan(stated()) + Insert(OrderedMap({N('bare'): bare}))).graph
    assert kinds(relax(N('bare')), bare) == [NothingRelaxed]
    driven = (Plan(linked()) + absolute.assign(N('sub'), ConstrainedMinimisation)).graph
    assert kinds(relax(N('sub')), driven) == [RelaxesDriven]
    for op, g in ((relax(N('sub')), stated()), (relax(N('d')), stated()), (relax(N('sub')), driven),
                  (relax(N('bare')), bare)):
        for v in refusals(op, g):
            v.message
    assert repr(relax(N('link'))) == 'relax(.link -> min .phi @ .phi)'


# ---------------------------------------------------------------- a condition, duplicated

def test_duplicate_copies_a_condition_each_copy_determining_nothing():
    '''`sub` copied twice: the same condition, but what it owns, so no place has two owners.'''
    g = (Plan(linked()) + Duplicate(N('sub'), (N('one'), N('two')))).graph
    for copy in (N('one'), N('two')):
        assert g[copy].condition.relations == g[N('sub')].condition.relations
        assert g[copy].condition.objectives == (Objective(F, Min),)
        assert g[copy].owns_inside == ()
    assert g[N('sub')].owns_inside == (X, YC)


def test_duplicate_with_pairs_states_only_theirs_in_their_order_either_way_round():
    '''The part of a consistency one problem prices: `zc = z` asked for as `(zc, z)`, first.'''
    g = (Plan(stated()) + Duplicate(N('link'), (N('mine'),), ((ZC, Z), (Y, YC)))).graph
    assert g[N('mine')].condition.relations == (Relation(Z, ZC, Eq), Relation(YC, Y, Eq))
    g = (Plan(stated()) + Duplicate(N('link'), (N('mine'),), ((YC, Y),))).graph
    assert g[N('mine')].condition.relations == (Relation(YC, Y, Eq),)


def test_duplicate_refuses_no_copy_an_odd_pair_an_unstated_pair_a_function_and_a_driver():
    kinds = lambda op, g: [type(v) for v in refusals(op, g)]               # noqa: E731
    assert [type(v) for v in violations(Duplicate, N('link'), ())] == [NothingDuplicated]
    assert [type(v) for v in violations(Duplicate, N('link'), (N('c'),), ((YC, Y, X),))] \
        == [NotAPair]
    assert kinds(Duplicate(N('link'), (N('c'),), ((X, Y),)), stated()) == [PairNotStated]
    assert kinds(Duplicate(N('d'), (N('c'),)), stated()) == [NotRelationalProblem]
    driven = (Plan(linked()) + absolute.assign(N('sub'), ConstrainedMinimisation)).graph
    assert kinds(Duplicate(N('sub'), (N('c'),)), driven) == [RelaxesDriven]
    for v in (*violations(Duplicate, N('link'), ()),
              *refusals(Duplicate(N('link'), (N('c'),), ((X, Y),)), stated()),
              *refusals(Duplicate(N('sub'), (N('c'),)), driven)):
        v.message
    assert repr(Duplicate(N('link'), (N('a'), N('b')), ((YC, Y),))) == \
        'duplicate(.link -> .a, .b, 1 pairs)'


def squared_norm(*pairs):
    '''Σ (a − b)² over the pairs, each pair's two places in turn.'''
    return sum((a - b) ** 2 for a, b in zip(pairs[0::2], pairs[1::2]))


def weighted_sum(weights, *objectives):
    return jnp.dot(weights, jnp.stack(objectives))


def test_penalising_builds_relax_at_the_discrepancy_with_its_body_and_duplicate():
    '''φ named after the problem it goes into, not the node it relaxes.'''
    place = absolute.derived.place_at(N('sub'))
    op = Penalising(squared_norm, (W,))(N('link'), N('sub'), place)
    assert (op.node, op.at, op.discrepancy, op.parameters) == \
        (N('link'), Discrepancy()(N('sub')), Discrepancy()(place), (W,))
    assert implementation_of((Plan(stated()) + op).graph[op.at]) is squared_norm
    copy = Penalising(squared_norm).duplicated(N('link'), (N('c'),), [(YC, Y)])
    assert copy == Duplicate(N('link'), (N('c'),), ((YC, Y),))
    fold = WeightedScalarising(weighted_sum)(N('sub'), place)
    assert (fold.at, fold.weights, fold.weighted) == (Weighted()(N('sub')), Weights()(place), Weighted()(place))


def test_relax_then_scalarise_minimises_the_objective_plus_the_penalty():
    '''`x = t` stated beside `min (x − 1)²`, relaxed and combined in: `min (x − 1)² + w (x − t)²`,
    folded by the weights `(1, w)`, is `x = (1 + w t) / (1 + w)`: 2 for `t = 3`, `w = 1`, and
    towards `t` as `w` grows.'''
    @flat.function('f')
    def bowl(x):
        return (x - 1.0) ** 2

    p, c = flat.node('p'), flat.node('c')
    x, t = flat.place('x'), flat.place('t')
    problem = RelationalCondition((), (Objective(flat.place('f'), Min),), (x,), ())
    stated = RelationalCondition((Relation(x, t, Eq),), (), (), (t,))
    model = cx.absolute.declare(bowl, {'p': ConditionalNode(problem), 'c': ConditionalNode(stated)})
    relax = Penalising(squared_norm)(c, p, flat.derived.place_at(p))
    folded = (model + relax + Combine(p, (p, c), RelationalCondition)
              + WeightedScalarising(weighted_sum)(p, flat.derived.place_at(p)))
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
    relaxed = relaxed_into_sub((W,))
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
    relaxed = relaxed_into_sub((W, M))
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
