'''
The parts of a distributed architecture (`consumers/architectures/parts.py`, plan C5): the
remainder, the checks (R21, R24, R32, R37, R38, R39, `LocalInTop`), stage 1's ops, and a
part's box named after the part.

The partitions are the recipes' (`docs/source/examples/distributed_architectures.py`), on
Sellar as the tests declare it (`sellar_declared.py`), with ASO's part objective stated beside
the top, or with the objective as terms (a bare top, `F` gone, `min f1` and `min f2` beside
it).
'''

import pytest

import cottax.assemblies.jax as cx                                     # noqa: E402
from cottax.assemblies.jax import flat                                 # noqa: E402
from cottax.core import (                                              # noqa: E402
    ConditionalNode, Delete, Insert, Replace, SetOwnsInside, in_turn,
)
from cottax.core.plan import Nest                                      # noqa: E402
from cottax.consumers.architectures import Part, Parts                 # noqa: E402
from cottax.consumers.architectures.architectures import cuts_per_cycle_boxed  # noqa: E402
from cottax.consumers.architectures.cut_rules import GaussSeidelOrdered  # noqa: E402
from cottax.consumers.architectures.links import targets              # noqa: E402
from cottax.consumers.architectures.parts import (                     # noqa: E402
    built, check_parts, copies, members, moved_to_first, remainder,
)
from cottax.consumers.architectures import refusals as R               # noqa: E402
from sellar_declared import (                                           # noqa: E402
    BOUND_NODES, D1_NODE, D2_NODE, F1_NODE, F2_NODE, F_NODE, G1_NODE, G2_NODE,
    SUBPROBLEM_1, SUBPROBLEM_2, SYSTEM, f, f1, f2, function_node, sellar, x1, y1, y2, z1, z2,
)

G1_FN, G2_FN = flat.node('G1'), flat.node('G2')
BZ1, BZ2, BX1 = BOUND_NODES['z1'], BOUND_NODES['z2'], BOUND_NODES['x1']
MIN_F, MIN_F1, MIN_F2 = flat.node('min_f'), flat.node('min_f1'), flat.node('min_f2')
S1, S2 = SUBPROBLEM_1, SUBPROBLEM_2

OBJECTIVE = lambda c: bool(c.objectives)                               # noqa: E731
'''R39's hook, as CO's preset hands it in from the relational side.'''
RELATIONS = lambda c: ((r, r.terms) for r in c.relations)              # noqa: E731
'''`LocalInTop`'s hook: each relation with the places it reads.'''


def minimising(place):
    return ConditionalNode(cx.RelationalCondition(
        relations=(), objectives=(cx.Objective(place, cx.Min),), owns_inside=(), reads_outside=()))


def declared():
    return sellar()


def restated():
    '''ASO's part objective, `min f`, stated beside the top.'''
    return sellar() + Insert({MIN_F: minimising(f)})


def terms():
    '''The objective as terms (R3): a bare top over z1, z2, x1, `F` gone, `min f1` and
    `min f2` beside it.'''
    bare = ConditionalNode(cx.RelationalCondition(
        relations=(), objectives=(), owns_inside=(z1, z2, x1), reads_outside=()))
    return (sellar() + Replace({SYSTEM: bare}) + Delete((F_NODE,))
            + Insert({MIN_F1: minimising(f1)}) + Insert({MIN_F2: minimising(f2)}))


CO   = (Part(S1, (D1_NODE, G1_FN), (x1,), (G1_NODE, BX1)),
        Part(S2, (D2_NODE, G2_FN), (), (G2_NODE,)))
ATC  = (Part(S1, (D1_NODE, F1_NODE, G1_FN), (x1,), (G1_NODE, BX1, MIN_F1)),
        Part(S2, (D2_NODE, F2_NODE, G2_FN), (), (G2_NODE, MIN_F2)))
ALC  = (Part(S1, (D1_NODE, F1_NODE, G1_FN), (z1, z2, x1), (G1_NODE, BZ1, BZ2, BX1, MIN_F1)),
        Part(S2, (D2_NODE, F2_NODE, G2_FN), (), (G2_NODE, MIN_F2)))
ALC_Z_UNCLAIMED = (Part(S1, (D1_NODE, F1_NODE, G1_FN), (x1,), (G1_NODE, BZ1, BZ2, BX1, MIN_F1)),
                   ALC[1])
ASO  = (Part(S1, (D1_NODE, F1_NODE, G1_FN, F_NODE), (x1,), (G1_NODE, BX1, MIN_F)),)
ASO_WITHOUT_F = (Part(S1, (D1_NODE, F1_NODE, G1_FN), (x1,), (G1_NODE, BX1, MIN_F)),)


def applied(model, ops):
    for op in ops:
        model = model + op
    return model.graph


def kinds(found):
    return [type(v).__name__ for v in found]


# ---------------------------------------------------------------- the recipes' partitions

RECIPES = {
    'CO':  (declared, CO,  dict(linked='local', objective=OBJECTIVE, relations=RELATIONS)),
    'ATC': (terms,    ATC, dict(linked='local', relations=RELATIONS)),
    'ALC': (terms,    ALC, dict(linked='reader', master=False, relations=RELATIONS)),
    'ALC, z unclaimed': (terms, ALC_Z_UNCLAIMED, dict(linked='reader', master=False)),
    'ASO': (restated, ASO, dict(relations=RELATIONS)),
}


@pytest.mark.parametrize('name', RECIPES)
def test_each_recipe_partition_passes_r38_and_builds(name):
    '''Every recipe's partition passes the checks, core's E2 on each part as stage 1 builds
    it (R38, [T7]); stage 1 applies, and each part's problem owns what it takes.'''
    declaration, parts, options = RECIPES[name]
    model = declaration()
    if options.get('master') is False:
        parts = moved_to_first(model.graph, parts, SYSTEM)
    assert check_parts(model.graph, parts, SYSTEM, **options) == ()
    after = applied(model, built(model.graph, parts, SYSTEM))
    for p in parts:
        assert set(p.unknowns) <= set(after[p.name].owns_inside)
        assert not set(p.conditions) - {p.name} & set(after.nodes)    # all combined: no implicit model here


def test_co_stage_one_s_ops():
    '''CO's: part 1's requirements combined at its name and given `x1`; part 2's one
    requirement moved to its name, owning nothing until its link cut; the top keeps `z`.'''
    g = declared().graph
    assert [repr(op) for op in built(g, CO, SYSTEM)] == [
        "combine(['subproblem_1'] <- ^require['G1'], ['bounds']['x1'])",
        "set_owns_inside(['subproblem_1'] <- ['x1'])",
        "delete(^require['G2'])",
        "insert(['subproblem_2'])",
        "set_owns_inside(['opt'] <- ['z1'], ['z2'])",
    ]


def test_the_copies_each_part_s_link_cut_makes():
    '''What R38 owns besides the listed unknowns, read off the built graph by `links`: CO's
    parts their copies of `z`; ALC's every linking place they read (R21 first).'''
    g = declared().graph
    after, _ = in_turn(built(g, CO, SYSTEM), g)
    assert copies(after, CO, SYSTEM, 'local') == {S1: (z1, z2), S2: (z1, z2)}
    g = terms().graph
    parts = moved_to_first(g, ALC_Z_UNCLAIMED, SYSTEM)
    after, _ = in_turn(built(g, parts, SYSTEM), g)
    assert copies(after, parts, SYSTEM, 'reader') == {S1: (y2,), S2: (z1, z2, y1)}
    assert copies(after, parts, SYSTEM, None) == {S1: (), S2: ()}


def test_aso_without_f_is_refused_naming_f():
    '''[T4]: the part's `min f` reads `f`, which `F`, outside it, produces.'''
    found = check_parts(restated().graph, ASO_WITHOUT_F, SYSTEM)
    assert kinds(found) == ['PartReadsOutside']
    assert found[0].places == (str(f),) and str(F_NODE) in found[0].producers
    assert str(F_NODE) in found[0].message


# ---------------------------------------------------------------- the remainder

def test_aso_s_remainder_is_the_recipe_s_system_owning_z():
    '''[T5]: what no part claims, the top owning what no part takes.'''
    rest = remainder(restated().graph, ASO, SYSTEM)
    assert (rest.name, rest.models, rest.unknowns, rest.conditions) == (
        SYSTEM, (D2_NODE, F2_NODE, G2_FN), (z1, z2), (G2_NODE, BZ1, BZ2))


def test_alc_s_remainder_is_z_alone_and_goes_to_the_first_part():
    '''[T5], R21: with terms, ALC's remainder holds `z` only; moved to part 1, nothing is
    left, and stage 1 deletes the top.'''
    g = terms().graph
    rest = remainder(g, ALC_Z_UNCLAIMED, SYSTEM)
    assert (rest.models, rest.unknowns, rest.conditions) == ((), (z1, z2), ())
    parts = moved_to_first(g, ALC_Z_UNCLAIMED, SYSTEM)
    assert parts[0].unknowns == (x1, z1, z2) and parts[1] == ALC_Z_UNCLAIMED[1]
    rest = remainder(g, parts, SYSTEM)
    assert (rest.models, rest.unknowns, rest.conditions) == ((), (), ())
    assert repr(built(g, parts, SYSTEM)[-1]) == "delete(['opt'])"


def test_an_unknown_listed_by_two_parts_stays_with_the_top():
    '''R24: listed by two parts, `z1` is a linking variable: the top keeps it, and each part
    is given its own copy.'''
    g = declared().graph
    parts = (Part(S1, CO[0].models, (x1, z1), CO[0].conditions),
             Part(S2, CO[1].models, (z1,), CO[1].conditions))
    assert remainder(g, parts, SYSTEM).unknowns == (z1, z2)
    assert check_parts(g, parts, SYSTEM, linked='local') == ()
    after = applied(declared(), built(g, parts, SYSTEM))
    assert after[S1].owns_inside == (x1,) and after[SYSTEM].owns_inside == (z1, z2)


def test_alc_on_the_objective_as_a_sum_is_refused():
    '''R21: with `min f` left to the remainder, there is a master: refused, naming the top.
    `F` is not named: reading the parts and read by no part, it may run after them.'''
    g = declared().graph
    parts = moved_to_first(g, (Part(S1, (D1_NODE, F1_NODE, G1_FN), (x1,), (G1_NODE, BZ1, BZ2, BX1)),
                               Part(S2, (D2_NODE, F2_NODE, G2_FN), (), (G2_NODE,))), SYSTEM)
    found = check_parts(g, parts, SYSTEM, linked='reader', master=False)
    assert kinds(found) == ['RemainderNotEmpty']
    assert found[0].left == (str(SYSTEM),)


def test_alc_refuses_a_model_on_a_cycle_no_part_holds():
    '''R21: `D2`, on the disciplines' cycle, cannot run before or after the parts: listed by
    no part, it is refused, on the parts as built.'''
    g = terms().graph
    parts = moved_to_first(g, (ALC_Z_UNCLAIMED[0], Part(S2, (F2_NODE, G2_FN), (), (G2_NODE, MIN_F2))),
                           SYSTEM)
    found = check_parts(g, parts, SYSTEM, linked='reader', master=False)
    assert kinds(found) == ['RemainderNotEmpty'] and found[0].left == (str(D2_NODE),)


def test_alc_refuses_an_unbuildable_partition_with_a_model_left_as_data():
    '''R21's models are checked on the parts as built, so only once they can be: a part
    stating nothing, beside a model no part lists, is refused for what the listing leaves,
    not raised mid-check by building it.'''
    g = declared().graph
    parts = moved_to_first(g, (Part(S1, (D1_NODE, F1_NODE, G1_FN), (x1,), (G1_NODE, BZ1, BZ2, BX1)),
                               Part(S2, (D2_NODE, F2_NODE, G2_FN), (), ())), SYSTEM)
    found = check_parts(g, parts, SYSTEM, linked='reader', master=False)
    assert kinds(found) == ['RemainderNotEmpty'] and found[0].left == (str(G2_NODE), str(SYSTEM))


# ---------------------------------------------------------------- determined parts (R37, R38)

def test_a_part_whose_problem_is_determined_already():
    '''`x1`'s bound owns `x1` already: the part's problem is combined from it and the
    requirement, owning `x1`, and the top, owning `z` alone, is left as it is.'''
    model = declared() + SetOwnsInside(SYSTEM, (z1, z2)) + SetOwnsInside(BX1, (x1,))
    g = model.graph
    assert check_parts(g, CO, SYSTEM, linked='local') == ()
    assert [repr(op) for op in built(g, CO, SYSTEM)] == [
        "combine(['subproblem_1'] <- ^require['G1'], ['bounds']['x1'])",
        "delete(^require['G2'])",
        "insert(['subproblem_2'])",
    ]
    assert applied(model, built(g, CO, SYSTEM))[S1].owns_inside == (x1,)


R1, SOLVE_D1, r1 = flat.node('R1'), flat.node('solve_D1'), flat.place('r1')


def implicit_d1():
    '''Sellar with `D1` as an implicit model: a residual `R1` and an equality owning `y1`.'''
    residual = function_node(lambda z1, z2, x1, y2, y1: y1 - (z1 ** 2 + z2 + x1 - 0.2 * y2),
                             (z1, z2, x1, y2, y1), (r1,))
    solve = ConditionalNode(cx.RelationalCondition(
        relations=(cx.Relation(r1, None, cx.Eq),), objectives=(), owns_inside=(y1,),
        reads_outside=()))
    return declared() + Delete((D1_NODE,)) + Insert({R1: residual}) + Insert({SOLVE_D1: solve})


def test_a_part_holding_an_implicit_model_keeps_it_as_its_own_problem():
    '''An equality owning only `y1`, not the part's: left out of the part's problem, and E2
    checks it on its own cycle (R37, R38). As a box it is asked of its reading.'''
    model = implicit_d1()
    g = model.graph
    parts = (Part(S1, (R1, G1_FN), (x1,), (G1_NODE, BX1, SOLVE_D1)), CO[1])
    assert check_parts(g, parts, SYSTEM, linked='local') == ()
    ops = built(g, parts, SYSTEM)
    assert repr(ops[0]) == "combine(['subproblem_1'] <- ^require['G1'], ['bounds']['x1'])"
    after = applied(model, ops)
    assert after[SOLVE_D1].owns_inside == (y1,) and after[S1].owns_inside == (x1,)
    assert members(after, parts[0]) == (G1_FN, R1, SOLVE_D1, S1)            # binding order
    boxes = Parts(parts)
    assert boxes.body(after, S1) == (G1_FN, R1)
    assert boxes.not_implicit(after, S1) == () and boxes.not_implicit(after, SOLVE_D1) == ()


# ---------------------------------------------------------------- CO's parts (R39)

def test_under_co_a_part_listing_an_objective_is_refused_naming_it():
    '''A CO part minimises its discrepancy alone: `min f1` listed with part 1 is refused,
    the remedy naming the remainder.'''
    parts = (Part(S1, (D1_NODE, F1_NODE, G1_FN), (x1,), (G1_NODE, BX1, MIN_F1)), CO[1])
    found = check_parts(terms().graph, parts, SYSTEM, linked='local', objective=OBJECTIVE)
    assert kinds(found) == ['PartHasObjective']
    assert found[0].condition == str(MIN_F1) and str(SYSTEM) in found[0].message


def test_under_co_a_part_may_hold_the_objective_s_models_its_output_a_target():
    '''`F1` in part 1 passes; `f1`, read by `F` in the remainder, is a linking variable the
    top gets a target of (R24, Kroo et al.'s second form).'''
    g = declared().graph
    parts = (Part(S1, (D1_NODE, F1_NODE, G1_FN), (x1,), (G1_NODE, BX1)), CO[1])
    assert check_parts(g, parts, SYSTEM, linked='local', objective=OBJECTIVE) == ()
    after, _ = in_turn(built(g, parts, SYSTEM), g)
    assert set(targets(after, members(after, parts[0]))) == {y1, f1}


# ---------------------------------------------------------------- the boxes

def test_a_part_s_box_is_named_after_the_part():
    '''ASO's cycle over the part's box, keyed by the part's name: the recipe's order
    (Algorithm 11) with the part in place of `D1`, cutting `y1` at `D2`.'''
    g = restated().graph
    after, _ = in_turn(built(g, ASO, SYSTEM), g)
    free = after.subgraph(n for n in after.nodes if n != SYSTEM)
    boxes = Parts(ASO)
    assert boxes.named(free, (D1_NODE, S1)) == S1 and boxes.named(free, (D1_NODE, D2_NODE)) == D1_NODE
    [(cycle, groups)] = cuts_per_cycle_boxed(free, boxes, GaussSeidelOrdered((D2_NODE, F2_NODE, S1)))
    assert groups == ({y1: (D2_NODE,)},)


# ---------------------------------------------------------------- each refusal

def _top_relating_x1():
    '''The top stating `x1 <= ^upper.x1` itself, over the unknown part 1 takes.'''
    top = declared().graph[SYSTEM].condition
    upper = flat.place(cx.upper('x1'))
    return declared() + Replace({SYSTEM: ConditionalNode(cx.RelationalCondition(
        relations=(cx.Relation(x1, upper, cx.Le),), objectives=top.objectives,
        owns_inside=top.owns_inside, reads_outside=(upper,)))})


REFUSED = {
    'TopUnbound':        (declared, CO, flat.node('nowhere'), {}),
    'TopNotAProblem':    (declared, CO, G1_NODE, {}),
    'NotInGraph':        (declared, (Part(S1, (flat.node('D9'),), (flat.place('w'),), ()),), SYSTEM, {}),
    'TopClaimed':        (declared, (Part(S1, (D1_NODE,), (x1,), (G1_NODE, SYSTEM)),), SYSTEM, {}),
    'ClaimedTwice':      (declared, (CO[0], Part(S2, (D2_NODE, D1_NODE), (), (G2_NODE,))), SYSTEM, {}),
    'ListedAsWrongKind': (declared, (Part(S1, (D1_NODE, G1_NODE), (x1,), (BX1,)),), SYSTEM, {}),
    'PartNameTaken':     (declared, (Part(D2_NODE, (D1_NODE, G1_FN), (x1,), (G1_NODE, BX1)),), SYSTEM, {}),
    'PartNested':        (lambda: declared() + Nest(G1_NODE, SYSTEM), CO, SYSTEM, {}),
    'UnknownOwnedElsewhere': (declared, (Part(S1, (D2_NODE, G2_FN), (y1,), (G2_NODE,)),), SYSTEM, {}),
    'PartHasObjective':  (restated, ASO, SYSTEM, dict(objective=OBJECTIVE)),
    'LocalInTop':        (_top_relating_x1, CO, SYSTEM, dict(linked='local', relations=RELATIONS)),
    'RemainderNotEmpty': (terms, ALC[:1], SYSTEM, dict(master=False)),
    'PartStatesNothing': (declared, (Part(S1, (D1_NODE, G1_FN), (x1,), ()),), SYSTEM, {}),
    'PartOwnsNothing':   (declared, CO, SYSTEM, {}),
    'PartReadsOutside':  (restated, ASO_WITHOUT_F, SYSTEM, {}),
    'PartOffCycle':      (declared, (Part(S1, (G1_FN,), (x1,), (G1_NODE,)),), SYSTEM, {}),
}


@pytest.mark.parametrize('kind', REFUSED)
def test_each_refusal_formats_and_raises_its_error(kind):
    declaration, parts, top, options = REFUSED[kind]
    found = check_parts(declaration().graph, parts, top, **options)
    assert kind in kinds(found)
    v = next(v for v in found if type(v).__name__ == kind)
    assert ' -- ' in v.message or kind in ('TopUnbound', 'TopNotAProblem')   # a remedy
    assert isinstance(v.raised, type(v).error) and v.raised.violation is v
    assert type(v).__name__ in R.__all__


def test_stage_one_refuses_a_part_with_nothing_to_build_it_from():
    '''`built` raises what the check refuses, for a caller that did not check.'''
    with pytest.raises(ValueError, match='lists no condition'):
        built(declared().graph, (Part(S1, (D1_NODE, G1_FN), (x1,), ()),), SYSTEM)
