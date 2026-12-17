'''
`Split` on relational conditions: a relation moves whole, with the places it relates, and
an objective with its place; and a problem declared merged, its bounds and constraints
inside it, split back into the form a distributed architecture takes them in.
'''

import re

import pytest

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import flat
from cottax.relational import Determine, Undetermine
from cottax.relational.relational_condition import (
    Eq, Le, Min, Objective, Relation, RelationalCondition, Straddles,
)

from sellar_declared import (
    BOUND_NODES, BOUNDS, D1, D2, F, F1, F2, G1, G1_NODE, G2, G2_NODE, SYSTEM, declared,
)

x, ux, z, lz, g, h, y, f = map(flat.place, ('x', 'ux', 'z', 'lz', 'g', 'h', 'y', 'f'))


def condition(unknowns=()):
    '''`0 <= x <= ux`, `lz <= z`, `g <= 0`, `h = y`, minimising `f`.'''
    return RelationalCondition(
        (Relation(None, x, Le), Relation(lz, z, Le), Relation(x, ux, Le), Relation(g, None, Le),
         Relation(h, y, Eq)),
        (Objective(f, Min),), unknowns, (lz, ux))


def test_a_relation_moves_whole_with_the_parameters_it_uses():
    '''Taken over `x` and `g`: both bounds of `x` and `g <= 0`, holding `ux` fixed; the rest
    holds `lz` fixed and keeps the objective.'''
    taken, left = condition().split((x, g))
    assert taken == RelationalCondition(
        (Relation(None, x, Le), Relation(x, ux, Le), Relation(g, None, Le)), (), (), (ux,))
    assert left == RelationalCondition(
        (Relation(lz, z, Le), Relation(h, y, Eq)), (Objective(f, Min),), (), (lz,))


def test_an_objective_moves_with_its_place_and_the_unknowns_stay():
    taken, left = condition(unknowns=(x, z)).split((f,))
    assert (taken.objectives, taken.relations, taken.unknowns) == ((Objective(f, Min),), (), ())
    assert (left.objectives, left.unknowns) == ((), (x, z))


def test_a_split_undoes_a_join_with_what_was_joined_last():
    '''A join split over what its second side relates is the two sides again; a join of the
    two sides of a split states what the condition does, in another order.'''
    taken, left = condition().split((x, g))
    assert left.join(taken).split((x, g)) == (taken, left)
    joined = left.join(taken)
    assert (set(joined.relations), joined.objectives, set(joined.parameters)) == (
        set(condition().relations), condition().objectives, set(condition().parameters))


def test_a_relation_over_both_sides_is_refused():
    with pytest.raises(ValueError, match=re.escape(Straddles(Relation(h, y, Eq), (h,), (y,)).message)):
        condition().split((h,))


def test_a_merged_declaration_splits_into_the_form_declared_apart():
    '''Sellar's optimiser declared merged, its bounds and `G1`, `G2` held in it, is
    undetermined, split per bound and per constraint at the names the distributed tests
    declare them at, and determined again: the graph those tests declare apart.'''
    merged = flat.declare(D1, D2, F1, F2, F, G1, G2, {
        'opt': flat.optimise(minimise='f', design=BOUNDS, subject_to=(G1, G2))})
    kind = RelationalCondition
    plan = merged + Undetermine(SYSTEM)
    for name in BOUNDS:
        plan = plan + cx.Split(SYSTEM, BOUND_NODES[name], (flat.place(name),), kind)
    plan = (plan + cx.Split(SYSTEM, G1_NODE, (flat.place('g1'),), kind)
                 + cx.Split(SYSTEM, G2_NODE, (flat.place('g2'),), kind)
                 + Determine(SYSTEM, tuple(map(flat.place, BOUNDS))))
    assert dict(plan.graph.definitions) == dict(declared().graph.definitions)
