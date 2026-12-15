'''
`consumers/architectures/distributed.py`: the distributed presets on Sellar, each on the
partition its recipe in `docs/source/examples/distributed_architectures.py` writes (R20).

The outlines are the recipes' (R8), pinned here in the presets' names, so they outlive the
recipes: per problem, what it owns, what it holds (an equality as its two sides, either way
round), how many objectives it minimises, and what it is nested in. Checked equal, at the time
of pinning, to `co` (`:128`, both versions), `aso` (`:427`), `atc` (`:243`) and `alc`
(`:318`), with `Copy1`/`Copy2`/the targets' `Copy` read as `Local`, ALC's `Previous` as `Copy`,
CO's `Inconsistency` as `Discrepancy`, and the recipes' `top` and `mda` as the closure. ATC's
and ALC's parts minimise their term and φ folded by the scalarising, where the recipes build
one node `f_i + φ_i`.

Sellar is declared for the tests (`sellar_declared.py`), as the examples declared it before
their terms-only declaration, so the outlines do not move with the examples.
'''

import pytest

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import flat
from cottax.core import AbstractConditionalNode, ConditionalNode, Copy, Executable, Local, violations
from cottax.consumers.architectures import MDF, SAND, Part
from cottax.consumers.architectures.cut_rules import GaussSeidel, GaussSeidelOrdered, Jacobi
from cottax.consumers.architectures.distributed import ALC, ASO, ATC, CO
from cottax.consumers.visualization.lookup import spell_plain
from cottax.relational.consumers.architectures import (
    LocalLinking, MultiplierUpdating, Penalising, RelationalReading, WeightedScalarising,
)
from cottax.relational.mints import Discrepancy
from graphs import refusals


# ---------------------------------------------------------------- Sellar, declared for the tests

from sellar_declared import declared                                  # noqa: E402

z1, z2, x1, y1, y2, f1, f2, W, V = map(flat.place, ('z1', 'z2', 'x1', 'y1', 'y2', 'f1', 'f2', 'w', 'v'))
OPT, SUB1, SUB2 = map(flat.node, ('opt', 'subproblem_1', 'subproblem_2'))
D1_, D2_, F1_, F2_, G1_, G2_ = map(flat.node, ('D1', 'D2', 'F1', 'F2', 'G1', 'G2'))
REQ_G1, REQ_G2 = flat.node(cx.require('G1')), flat.node(cx.require('G2'))
BZ1, BZ2, BX1 = (flat.node(cx.N['bounds'][k]) for k in ('z1', 'z2', 'x1'))
MIN_F, MIN_F1, MIN_F2 = map(flat.node, ('min_f', 'min_f1', 'min_f2'))

CO_PARTS = (Part(SUB1, (D1_, G1_), (x1,), (REQ_G1, BX1)), Part(SUB2, (D2_, G2_), (), (REQ_G2,)))
'''`co`: each part its discipline and constraint, `F1`, `F2`, `F` with the top (R39).'''
ASO_PARTS = (Part(SUB1, (D1_, F1_, G1_, F_ := flat.node('F')), (x1,), (REQ_G1, BX1, MIN_F)),)
'''`aso`: one part, the objective it minimises restated beside the top.'''
SPLIT = (Part(SUB1, (D1_, F1_, G1_), (x1,), (REQ_G1, BX1, MIN_F1)),
         Part(SUB2, (D2_, F2_, G2_), (), (REQ_G2, MIN_F2)))
'''`atc`: each part its discipline, its term and its constraint.'''
ALC_PARTS = (Part(SUB1, (D1_, F1_, G1_), (x1,), (REQ_G1, BX1, BZ1, BZ2, MIN_F1)),
             Part(SUB2, (D2_, F2_, G2_), (), (REQ_G2, MIN_F2)))
'''`alc`: as ATC's, `z`'s bounds with part 1, which takes `z` (R21).'''
COUPLED_MODELS = (D1_, D2_, F1_, G1_, G2_)
COUPLED_CONDITIONS = (REQ_G1, REQ_G2, BX1, BZ1, BZ2, MIN_F1)
'''One part over both disciplines, coupled (R16), with `z`'s bounds.'''


def phi(*args): return 0.0
def weighted_sum(weights, *objectives): return 0.0
def multiplier_update(w, v, *pairs): return v


CHOSEN = dict(closing=flat.closing, linking=LocalLinking(), reading=RelationalReading(),
              names=flat.derived)
FOLD = WeightedScalarising(weighted_sum)
UPDATE = MultiplierUpdating(multiplier_update, (V,), flat.node('multipliers'), (W,))


def co(version=2, parts=CO_PARTS, **kw):
    return CO(parts, OPT, **CHOSEN, relaxing=Penalising(phi), version=version, **kw)


def aso(parts=ASO_PARTS, **kw):
    return ASO(parts, OPT, **CHOSEN, rule=GaussSeidelOrdered((D2_, F2_, SUB1)), **kw)


def atc(parts=SPLIT, **kw):
    return ATC(parts, OPT, **CHOSEN, relaxing=Penalising(phi, (W,)), scalarising=FOLD, **kw)


def alc(parts=ALC_PARTS, **kw):
    return ALC(parts, OPT, **CHOSEN, relaxing=Penalising(phi, (W, V)), scalarising=FOLD, **kw)


BUILT = {
    'CO2': lambda: declared() + co(2),
    'CO1': lambda: declared() + co(1),
    'ASO': lambda: declared(restated=True) + aso(),
    'ATC': lambda: declared(terms=True) + atc(),
    'ALC': lambda: declared(terms=True) + alc(),
}


def outline(model) -> dict:
    '''Per problem: owned, held (an equality orientation-free), objective count, nested in.'''
    g, sp = model.graph, spell_plain
    def held(r):
        if r.op is cx.Eq:
            return 'Eq ' + ' | '.join(sorted(sp(t) for t in r.terms))
        return 'Le ' + ' <= '.join('0' if s is None else sp(s) for s in (r.lhs, r.rhs))
    return {sp(n): (tuple(sorted(sp(u) for u in d.owns_inside)),
                    tuple(sorted(held(r) for r in d.condition.relations)),
                    len(d.condition.objectives),
                    None if n not in g.within else sp(g.within[n]))
            for n, d in g.definitions.items()
            if isinstance(d, AbstractConditionalNode) and d.owns_inside}


# ---------------------------------------------------------------- the recipes' outlines

BOUNDS_Z = ('Le 0 <= z2', 'Le ^lower.z1 <= z1', 'Le z1 <= ^upper.z1', 'Le z2 <= ^upper.z2')
BOUNDS_X = ('Le 0 <= x1', 'Le g1 <= 0', 'Le x1 <= ^upper.x1')
LOCAL_1, LOCAL_2 = ('^local[subproblem_1].z1', '^local[subproblem_1].z2'), ('^local[subproblem_2].z1', '^local[subproblem_2].z2')
CO_PARTS_OUTLINE = {
    'subproblem_1': ((*LOCAL_1, 'x1'), BOUNDS_X, 1, 'opt'),
    'subproblem_2': (LOCAL_2, ('Le g2 <= 0',), 1, 'opt'),
}
TARGETS = ('^local[opt].x1', '^local[opt].y1', '^local[opt].y2', 'z1', 'z2')

OUTLINES = {
    'CO2': {'opt': (TARGETS, ('Eq ^discrepancy.subproblem_1', 'Eq ^discrepancy.subproblem_2',
                              *BOUNDS_Z), 1, None),
            **CO_PARTS_OUTLINE},
    'CO1': {'opt': (TARGETS, ('Eq ^local[opt].x1 | x1', 'Eq ^local[opt].y1 | y1',
                              'Eq ^local[opt].y2 | y2',
                              'Eq ^local[subproblem_1].z1 | z1', 'Eq ^local[subproblem_1].z2 | z2',
                              'Eq ^local[subproblem_2].z1 | z1', 'Eq ^local[subproblem_2].z2 | z2',
                              *BOUNDS_Z), 1, None),
            **CO_PARTS_OUTLINE},
    'ASO': {'opt': (('z1', 'z2'), tuple(sorted((*BOUNDS_Z, 'Le g2 <= 0'))), 1, None),
            'subproblem_1': (('x1',), BOUNDS_X, 1, '^closure.D1'),
            '^closure.D1': (('^copy.y1',), ('Eq ^copy.y1 | y1',), 0, 'opt')},
    'ATC': {'opt': (('^local[opt].y1', '^local[opt].y2', 'z1', 'z2'), BOUNDS_Z, 1, '^closure.D1'),
            'subproblem_1': ((*LOCAL_1, 'x1'), BOUNDS_X, 1, '^closure.D1'),
            'subproblem_2': (LOCAL_2, ('Le g2 <= 0',), 1, '^closure.D1'),
            '^closure.D1': (('^copy.^local[opt].y1', '^copy.^local[opt].y2', '^copy.z1', '^copy.z2'),
                            ('Eq ^copy.^local[opt].y1 | ^local[opt].y1',
                             'Eq ^copy.^local[opt].y2 | ^local[opt].y2',
                             'Eq ^copy.z1 | z1', 'Eq ^copy.z2 | z2'), 0, None)},
    'ALC': {'subproblem_1': (('^local[subproblem_1].y2', 'x1', 'z1', 'z2'),
                             tuple(sorted((*BOUNDS_X, *BOUNDS_Z))), 1, '^closure.D1'),
            'subproblem_2': (('^local[subproblem_2].y1', '^local[subproblem_2].z1',
                              '^local[subproblem_2].z2'), ('Le g2 <= 0',), 1, '^closure.D1'),
            '^closure.D1': (('^copy.^local[subproblem_2].y1', '^copy.^local[subproblem_2].z1',
                             '^copy.^local[subproblem_2].z2', '^copy.y2'),
                            ('Eq ^copy.^local[subproblem_2].y1 | ^local[subproblem_2].y1',
                             'Eq ^copy.^local[subproblem_2].z1 | ^local[subproblem_2].z1',
                             'Eq ^copy.^local[subproblem_2].z2 | ^local[subproblem_2].z2',
                             'Eq ^copy.y2 | y2'), 0, '^local[opt].opt'),
            '^local[opt].opt': (('v', 'w'), ('Eq ^local[subproblem_1].y2 | y2',
                                             'Eq ^local[subproblem_2].y1 | y1',
                                             'Eq ^local[subproblem_2].z1 | z1',
                                             'Eq ^local[subproblem_2].z2 | z2'), 0, None)},
}


@pytest.mark.parametrize('name', OUTLINES)
def test_a_preset_builds_its_recipe_s_outline(name):
    assert outline(BUILT[name]()) == OUTLINES[name]


@pytest.mark.parametrize('name', OUTLINES)
def test_a_preset_s_graph_is_proved(name):
    assert tuple(Executable.check(BUILT[name]().graph)) == ()


def test_co_s_discrepancies_read_its_own_copies_and_the_top_s_targets_of_its_outputs():
    '''`J_d`, as `co` (`:148`-`:152`) computes it: each copy beside what it copies.'''
    g = BUILT['CO2']().graph
    reads = {d: g[Discrepancy()(d)].reads for d in (SUB1, SUB2)}
    t = lambda v: Local(OPT)(v)
    assert reads[SUB1] == (Local(SUB1)(z1), z1, Local(SUB1)(z2), z2, t(y1), y1, t(x1), x1)
    assert reads[SUB2] == (Local(SUB2)(z1), z1, Local(SUB2)(z2), z2, t(y2), y2)


def test_atc_and_alc_fold_each_part_s_term_and_its_phi():
    for name in ('ATC', 'ALC'):
        g = BUILT[name]().graph
        for d, term in ((SUB1, f1), (SUB2, f2)):
            (objective,) = g[d].condition.objectives
            node = next(g[n] for n in g.nodes if objective.place in g[n].owns)
            assert node.reads[1:] == (term, Discrepancy()(flat.derived.place_at(d)))


def test_the_stages_come_in_the_recipes_order():
    '''R10: parts before any cut, the relaxing before the structure, the fold last.'''
    names = lambda op, model: [repr(s) for s in op._ops(model.graph)]
    linked = ['parts', 'links', 'owning', 'consistency', 'relaxing']
    assert names(co(), declared()) == [*linked, 'holding', 'structure']
    assert names(aso(), declared(restated=True)) == ['parts', 'structure']
    assert names(atc(), declared(terms=True)) == [*linked, 'structure', 'fold']
    assert names(alc(), declared(terms=True)) == [*linked, 'structure', 'outer', 'fold']


# ---------------------------------------------------------------- monolithic: no parts

@pytest.mark.parametrize('inside, rule', ((cx.MDF, GaussSeidel()), (cx.IDF, Jacobi()),
                                          (cx.SAND, Jacobi())), ids=('MDF', 'IDF', 'SAND'))
def test_with_no_parts_a_preset_is_its_monolithic_placing(inside, rule):
    '''R13: the no-parts case of a distributed architecture is the monolithic one.'''
    mine = declared() + CO((), OPT, **CHOSEN, inside=inside, inside_rule=rule)
    assert mine.graph == (declared() + inside(rule, flat.closing, OPT)).graph


# ---------------------------------------------------------------- refusals

def kinds(found) -> list[str]:
    return [type(v).__name__ for v in found]


def test_a_preset_refuses_what_its_architecture_cannot_take():
    assert kinds(violations(ASO, (), OPT, **CHOSEN)) == ['NoPart']
    assert kinds(violations(CO, CO_PARTS, OPT, **CHOSEN)) == ['ChoiceMissing']
    assert kinds(violations(CO, CO_PARTS, OPT, **CHOSEN, relaxing=Penalising(phi),
                            update=UPDATE)) == ['ChoiceNotTaken']


def test_alc_s_parts_price_the_pairs_touching_them_alone():
    '''Eq. 20: φ_j over part j's own copies and the other's copies of what it produces, in
    the order the consistency holds them -- for Sellar, all four, in one order for both.'''
    g = BUILT['ALC']().graph
    one, two = Local(SUB1), Local(SUB2)
    assert g[Discrepancy()(SUB2)].reads == (W, V, one(y2), y2, two(z1), z1, two(z2), z2,
                                             two(y1), y1)


def test_alc_refuses_a_relaxing_holding_nothing_fixed():
    '''The outer problem determines the relaxing's parameters: there are some.'''
    assert kinds(violations(ALC, ALC_PARTS, OPT, **CHOSEN, relaxing=Penalising(phi))) == [
        'NoParameters']


def test_alc_refuses_a_remainder_beyond_linking_unknowns():
    '''R21: declared as a sum, the top minimising `F`'s sum is claimed by no part. `F` itself,
    reading the parts and read by none, could run after them.'''
    parts = (Part(SUB1, (D1_, F1_, G1_), (x1,), (REQ_G1, BX1, BZ1, BZ2)),
             Part(SUB2, (D2_, F2_, G2_), (), (REQ_G2,)))
    found = refusals(alc(parts=parts), declared().graph)
    assert kinds(found) == ['RemainderNotEmpty'] and found[0].left == ("['opt']",)


def test_alc_runs_a_model_no_part_needs_after_the_parts():
    '''R21: a model on no cycle and between no two parts -- `F`, the sum read by nothing --
    stays outside every part, unnested, read as it stands.'''
    import sellar_declared as s
    bounds = {'bounds': {n: s.bound(n, *b) for n, b in s.BOUNDS.items()}}
    model = flat.declare(s.D1, s.D2, s.F1, s.F2, s.F, s.G1, s.G2, {
        'opt': flat.satisfy(design=tuple(s.BOUNDS)),
        'min_f1': flat.optimise(design=(), minimise='f1'),
        'min_f2': flat.optimise(design=(), minimise='f2'), **bounds})
    built = model + alc()
    g = built.graph
    assert F_ in g and F_ not in g.within
    assert tuple(Executable.check(g)) == ()
    assert outline(built) == OUTLINES['ALC']


def test_alc_runs_a_model_reading_no_part_before_the_parts():
    '''R21: `C0`, reading a fixed input `p` and read by discipline 2, reads no part: it stays
    outside every part, unnested, and `c` is read as it stands -- no part is given a copy of
    it, and no φ or update reads it as a pair.'''
    import sellar_declared as s

    @flat.function('c')
    def C0(p): return 2.0 * p

    @flat.function('y2')
    def D2c(z1, z2, y1, c): return abs(y1) ** 0.5 + z1 + z2 + c

    bounds = {'bounds': {n: s.bound(n, *b) for n, b in s.BOUNDS.items()}}
    model = flat.declare(C0, s.D1, D2c, s.F1, s.F2, s.G1, s.G2, {
        'opt': flat.satisfy(design=tuple(s.BOUNDS)),
        'min_f1': flat.optimise(design=(), minimise='f1'),
        'min_f2': flat.optimise(design=(), minimise='f2'), **bounds})
    D2C_ = flat.node('D2c')
    parts = (ALC_PARTS[0], Part(SUB2, (D2C_, F2_, G2_), (), (REQ_G2, MIN_F2)))
    built = model + alc(parts=parts)
    g = built.graph
    assert flat.node('C0') in g and flat.node('C0') not in g.within
    assert g.readers[flat.place('c')] == (D2C_,)
    assert tuple(Executable.check(g)) == ()
    assert outline(built) == OUTLINES['ALC']


def test_alc_places_a_part_whose_own_models_couple_by_the_architecture_it_is_listed_with():
    '''R16: discipline 1 and 2's models in one part, coupled; SAND inside the part cuts
    their cycle, the copy named after the part, and its consistency is the part's own,
    nothing nested in the part.'''
    parts = (Part(SUB1, COUPLED_MODELS, (x1,), COUPLED_CONDITIONS), Part(SUB2, (F2_,), (), (MIN_F2,)))
    assert kinds(refusals(alc(parts=parts), declared(terms=True).graph)) == ['PartCoupledInside']
    parts = (Part(SUB1, COUPLED_MODELS, (x1,), COUPLED_CONDITIONS, SAND), parts[1])
    g = (declared(terms=True) + alc(parts=parts)).graph
    copy = Copy(SUB1)(y2)
    assert any(r.op is cx.Eq and copy in r.terms for r in g[SUB1].condition.relations)
    assert SUB1 not in g.within.values()
    assert tuple(Executable.check(g)) == ()


def test_alc_places_a_coupled_part_after_one_reading_its_cycle():
    '''R16: the coupled part second, so the loop between the parts also cuts `y2`, which part
    2's φ reads before part 1 produces it: the copy SAND makes inside the part is named after
    the part, the loop's is not, and the two do not collide.'''
    parts = (Part(SUB2, (F2_,), (), (MIN_F2, BZ1, BZ2)),
             Part(SUB1, COUPLED_MODELS, (x1,), (REQ_G1, REQ_G2, BX1, MIN_F1), SAND))
    g = (declared(terms=True) + alc(parts=parts)).graph
    assert {Copy(SUB1)(y2), Copy()(y2)} <= set(g.variables)
    assert tuple(Executable.check(g)) == ()


def test_alc_refuses_a_part_placed_by_an_architecture_that_nests():
    '''R36: MDF inside a part nests its MDA in the part, which the preset cannot yet place
    among the parts: refused, naming the part.'''
    parts = (Part(SUB1, COUPLED_MODELS, (x1,), COUPLED_CONDITIONS, MDF), Part(SUB2, (F2_,), (), (MIN_F2,)))
    found = refusals(alc(parts=parts), declared(terms=True).graph)
    assert kinds(found) == ['PartNestsInside'] and found[0].part == str(SUB1)


def test_co_refuses_a_part_listing_an_objective():
    '''R39: ATC's partition under CO.'''
    found = refusals(co(parts=SPLIT), declared(terms=True).graph)
    assert set(kinds(found)) == {'PartHasObjective'}


def test_a_part_whose_own_models_couple_is_refused_for_now():
    '''R36: placing a part inside nests, which the structure cannot yet place among parts.'''
    both = (Part(SUB1, (D1_, D2_, F1_, F2_, G1_, G2_), (x1,),
                 (REQ_G1, REQ_G2, BX1, MIN_F1, MIN_F2)),)
    found = refusals(atc(parts=both), declared(terms=True).graph)
    assert kinds(found) == ['PartCoupledInside'] and set(found[0].cycle) == {"['D1']", "['D2']"}


# ---------------------------------------------------------------- the surface

def test_the_surface_writes_each_preset_with_its_own_closing_linking_and_reading():
    '''`flat.part` reads names as the surface does; each preset method hands in the surface's
    closing, linking, condition reading and derived names.'''
    one = flat.part('subproblem_1', ('D1', 'G1'), ('x1',), (cx.require('G1'), cx.N['bounds']['x1']))
    two = flat.part('subproblem_2', ('D2', 'G2'), (), (cx.require('G2'),))
    assert (one, two) == CO_PARTS
    assert flat.co((one, two), 'opt', relaxing=Penalising(phi)) == co()
    assert flat.aso(ASO_PARTS, 'opt', GaussSeidelOrdered((D2_, F2_, SUB1))) == aso()
    assert flat.atc(SPLIT, 'opt', relaxing=Penalising(phi, (W,)), scalarising=FOLD) == atc()
    assert flat.alc(ALC_PARTS, 'opt', relaxing=Penalising(phi, (W, V)), scalarising=FOLD) == alc()
    assert repr(co()) == "co(parts(['subproblem_1'], ['subproblem_2']), ['opt'], penalising('phi'), co2)"


def test_a_problems_own_copy_starts_where_what_it_copies_is_read():
    '''`read_from` reads a `Local` copy's start at what it copies, as a `^copy`'s.'''
    model = declared() + co(2) + flat.drive(cx.ScipyMinimize(), cx.Picard(), cx.Newton())
    state = {'z1': 5.0, 'z2': 2.0, 'x1': 1.0, 'y1': 1.5, 'y2': 2.5}
    sources = flat.assess(model, read_from={cx.Start: state}).sources
    for owner, v in ((SUB1, 'z1'), (SUB2, 'z2'), (OPT, 'x1'), (OPT, 'y2')):
        copy = flat.place(cx.Purpose(Local(owner))(v))
        assert sources[flat.place(cx.start(copy))] == (
            f"read_from[Start] at VarPath(['{v}']), for {copy!r}")


def test_a_copy_of_a_problems_own_copy_starts_where_the_original_is_read():
    '''ATC's closure copies the top's targets: `^copy.^local[opt].y1` starts at `y1`.'''
    model = declared(terms=True) + atc() + flat.drive(cx.ScipyMinimize(), cx.Picard(), cx.Newton())
    state = {'z1': 5.0, 'z2': 2.0, 'x1': 1.0, 'y1': 1.5, 'y2': 2.5}
    sources = flat.assess(model, read_from={cx.Start: state}).sources
    copy = flat.place(cx.copy(flat.place(cx.Purpose(Local(OPT))('y1'))))
    assert sources[flat.place(cx.start(copy))] == f"read_from[Start] at VarPath(['y1']), for {copy!r}"


def test_a_copys_start_given_by_name_is_taken_over_the_one_at_what_it_copies():
    '''A warm start: the copy's own value given by name, its original's in the structure.'''
    model = declared() + co(2) + flat.drive(cx.ScipyMinimize(), cx.Picard(), cx.Newton())
    state = {'z1': 5.0, 'z2': 2.0, 'x1': 1.0, 'y1': 1.5, 'y2': 2.5}
    copy, z1 = flat.place(cx.Purpose(Local(SUB1))('z1')), flat.place('z1')
    assessed = flat.assess(model, {cx.Start: {copy: 4.0}}, read_from={cx.Start: state})
    assert assessed.sources[flat.place(cx.start(copy))] == f'values[Start][{copy!r}]'
    assert flat.place(cx.start(copy)) not in assessed.twice
    assessed = flat.assess(model, {cx.Start: {'z1': 4.0}}, read_from={cx.Start: state})
    assert flat.place(cx.start(z1)) in assessed.twice                      # not so for an original
