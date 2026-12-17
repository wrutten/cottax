'''
Relational conditions taken apart: the atoms are each relation alone, with the parameters it
uses, and each objective alone; `Extract` moves the atoms over its places, and `Split` all of
them. A problem declared merged, its bounds and constraints inside it, taken back into the
form a distributed architecture takes them in.
'''

from functools import reduce

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import flat
from cottax.consumers.architectures.refusals import Straddles
from cottax.core import ConditionalNode
from cottax.relational import Determine, Undetermine
from cottax.relational.relational_condition import (
    Eq, Le, Min, Objective, Relation, RelationalCondition,
)

from graphs import graph_of, refusals
from sellar_declared import (
    BOUND_NODES, BOUNDS, D1, D2, F, F1, F2, G1, G1_NODE, G2, G2_NODE, SYSTEM, declared,
)

x, ux, z, lz, g, h, y, f = map(flat.place, ('x', 'ux', 'z', 'lz', 'g', 'h', 'y', 'f'))
s, b = flat.node('s'), flat.node('b')

LO_X, LZ_Z, X_UX, G_0, H_Y = (Relation(None, x, Le), Relation(lz, z, Le), Relation(x, ux, Le),
                              Relation(g, None, Le), Relation(h, y, Eq))


def condition(unknowns=()):
    '''`0 <= x <= ux`, `lz <= z`, `g <= 0`, `h = y`, minimising `f`.'''
    return RelationalCondition((LO_X, LZ_Z, X_UX, G_0, H_Y), (Objective(f, Min),), unknowns, (lz, ux))


def bare(relations, objectives=(), parameters=()):
    return RelationalCondition(relations, objectives, (), parameters)


def test_the_atoms_are_each_relation_then_each_objective_and_join_to_the_condition():
    atoms = condition().atoms()
    assert atoms == (bare((LO_X,)), bare((LZ_Z,), (), (lz,)), bare((X_UX,), (), (ux,)),
                     bare((G_0,)), bare((H_Y,)), bare((), (Objective(f, Min),)))
    assert reduce(RelationalCondition.join, atoms) == condition()


def test_an_extract_moves_each_relation_whole_with_the_parameters_it_uses():
    '''Taken over `x` and `g`: both bounds of `x` and `g <= 0`, holding `ux` fixed; the rest
    holds `lz` fixed and keeps the objective. Combined back, it states what it did.'''
    graph = graph_of({s: condition()})
    taken = cx.Extract(s, b, (x, g)).apply(graph)
    assert taken[b] == ConditionalNode(bare((LO_X, X_UX, G_0), (), (ux,)))
    assert taken[s] == ConditionalNode(bare((LZ_Z, H_Y), (Objective(f, Min),), (lz,)))
    back = cx.Combine(s, (s, b), RelationalCondition).apply(taken)[s].condition
    assert (set(back.relations), back.objectives, set(back.parameters)) == (
        set(condition().relations), condition().objectives, set(condition().parameters))


def test_an_objective_is_extracted_with_its_place():
    taken = cx.Extract(s, b, (f,)).apply(graph_of({s: condition()}))
    assert taken[b] == ConditionalNode(bare((), (Objective(f, Min),)))


def test_a_relation_over_both_sides_is_refused():
    assert refusals(cx.Extract(s, b, (h,)), graph_of({s: condition()})) == (
        Straddles(s, repr(bare((H_Y,))), (h,), (y,)),)


def test_what_one_extract_cannot_tell_apart_a_split_does():
    '''Both bounds of `x` relate `x` alone, so one `Extract` takes them together; a `Split`
    of what it took gives one node each.'''
    taken = cx.Extract(s, b, (x,)).apply(graph_of({s: condition()}))
    apart = cx.Split(b).apply(taken)
    lo, hi = cx.Atom(0)(b), cx.Atom(1)(b)
    assert tuple(apart.definitions) == (s, lo, hi)
    assert (apart[lo], apart[hi]) == (ConditionalNode(bare((LO_X,))), ConditionalNode(bare((X_UX,), (), (ux,))))
    assert cx.Combine(b, (lo, hi), RelationalCondition).apply(apart) == taken


def test_a_merged_declaration_is_taken_apart_into_the_form_declared_apart():
    '''Sellar's optimiser declared merged, its bounds and `G1`, `G2` held in it, is
    undetermined, extracted per bound and per constraint at the names the distributed tests
    declare them at, and determined again: the graph those tests declare apart.'''
    merged = flat.declare(D1, D2, F1, F2, F, G1, G2, {
        'opt': flat.optimise(minimise='f', design=BOUNDS, subject_to=(G1, G2))})
    plan = merged + Undetermine(SYSTEM)
    for name in BOUNDS:
        plan = plan + cx.Extract(SYSTEM, BOUND_NODES[name], (flat.place(name),))
    plan = (plan + cx.Extract(SYSTEM, G1_NODE, (flat.place('g1'),))
                 + cx.Extract(SYSTEM, G2_NODE, (flat.place('g2'),))
                 + Determine(SYSTEM, tuple(map(flat.place, BOUNDS))))
    assert dict(plan.graph.definitions) == dict(declared().graph.definitions)
