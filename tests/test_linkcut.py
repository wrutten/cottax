'''
`StatedCut` (`relational/rewrites.py`), `LocalLinking` (`relational/consumers/architectures.py`)
and the groups a distributed architecture links (`consumers/architectures/links.py`).

The groups are asked of Sellar after the parts are built, each part built here by hand as the
recipes in `docs/source/examples/distributed_architectures.py` build their subproblems; the cut
sets they give are the recipes' own (CO `:138`-`:142`, ATC `:261`-`:264`, ALC `:335`-`:337`),
with `^local[<owner>]` in place of `Copy`, `Copy1` and `Copy2`, on Sellar as the tests declare it
(`sellar_declared.py`).
'''

import pytest

import cottax.assemblies.jax as cx                                     # noqa: E402
from cottax.core import Dependencies, Local, SetOwnsInside, violations  # noqa: E402
from cottax.core.plan import Cut, Delete                               # noqa: E402
from cottax.consumers.architectures import Combine                     # noqa: E402
from cottax.consumers.architectures.links import (                     # noqa: E402
    not_produced, reads_of, targets,
)
from cottax.relational import (                                        # noqa: E402
    Determine, Eq, FixedPointCut, Relation, StatedCut, Undetermine,
)
from cottax.relational.consumers.architectures import LocalLinking     # noqa: E402
from cottax.relational.rewrites import CutTwice, NothingCut            # noqa: E402
from sellar_declared import (                                           # noqa: E402
    BOUND_NODES, D1_NODE, D2_NODE, F1_NODE, F2_NODE, F_NODE, G1_NODE, G2_NODE,
    SUBPROBLEM_1, SUBPROBLEM_2, SYSTEM, sellar, x1, y1, y2, z1, z2,
)
from graphs import refusals                                              # noqa: E402
from cottax.assemblies.jax import flat                                 # noqa: E402

G1_FN, G2_FN = flat.node('G1'), flat.node('G2')
LINK = LocalLinking()


def part(name, *requirements, unknowns=()):
    '''A subproblem as R38 builds one: its requirements combined at `name`, then given its
    unknowns. A part of one requirement and no unknowns is that requirement, as it stands.'''
    ops = (Combine(name, requirements, cx.RelationalCondition),) if len(requirements) > 1 else ()
    return ops + ((Determine(name, tuple(unknowns)),) if unknowns else ())


def built(*ops):
    model = sellar()
    for op in ops:
        model = model + op
    return model.graph


def as_sets(group):
    return {v: set(readers) for v, readers in group.items()}


# ---------------------------------------------------------------- the op

def test_a_stated_cut_is_a_fixed_point_cut_s_graph_but_for_who_owns_the_copies():
    '''The same cuts and the same relations, `copy = place`; the stated one owns nothing, so
    the copies are no node's until they are handed on.'''
    cuts = (Cut(y2, (D1_NODE, F2_NODE), Local(SYSTEM)), Cut(y1, (D2_NODE, F1_NODE), Local(SYSTEM)))
    at = Local(SYSTEM)(SYSTEM)
    stated, closure = (op(cuts, at).apply(sellar().graph) for op in (StatedCut, FixedPointCut))
    assert stated[at].condition.relations == closure[at].condition.relations
    copies = (Local(SYSTEM)(y2), Local(SYSTEM)(y1))
    assert stated[at].owns_inside == () and closure[at].owns_inside == copies
    rest = lambda g: {v: r for v, r in g.readers.items() if v not in copies}     # noqa: E731
    assert rest(stated) == rest(closure)
    assert all(set(stated.readers[c]) == {*closure.readers[c], at} for c in copies)   # it reads them
    spelled = repr(FixedPointCut(cuts, at)).replace('fixed_point_cut', 'stated_cut')
    assert repr(StatedCut(cuts, at)) == spelled


def test_a_stated_cut_refuses_as_a_closure_does_in_its_own_words():
    cut = Cut(y2, (D1_NODE,), Local(SYSTEM))
    (nothing,) = violations(StatedCut, (), SYSTEM)
    (twice,)   = violations(StatedCut, (cut, cut), SYSTEM)
    assert isinstance(nothing, NothingCut) and nothing.message == 'stated_cut(): nothing cut'
    assert isinstance(twice, CutTwice) and 'cut twice in one statement' in twice.message
    with pytest.raises(ValueError, match='cut twice in one closure'):
        FixedPointCut((cut, cut), SYSTEM)


def test_a_stated_cut_cuts_a_free_input_and_a_closure_does_not():
    '''`z1` free once `opt` determines nothing. The stated cut ties its copy to it by its
    condition, so the two may be determined by two problems after (the paper's ALC cuts the
    shared variables before `Opt_1` determines them); a bare cut leaves two unknowns with
    nothing tying them, and a closure has no loop to close: both refused.'''
    free = built(Undetermine(SYSTEM))
    assert z1 not in Dependencies.of(free).owner
    copy, at = Local(SUBPROBLEM_2)(z1), Local(SUBPROBLEM_2)(SUBPROBLEM_2)
    cut = Cut(z1, (D2_NODE,), Local(SUBPROBLEM_2))
    g = StatedCut((cut,), at).apply(free)
    assert copy in g[D2_NODE].reads and z1 not in g[D2_NODE].reads
    assert g[at].condition.relations == (Relation(copy, z1, Eq),) and g[at].owns == ()
    g = SetOwnsInside(G2_NODE, (copy,)).apply(Determine(SYSTEM, (z1, z2, x1)).apply(g))
    owner = Dependencies.of(g).owner
    assert owner[z1] == SYSTEM and owner[copy] == G2_NODE
    kinds = lambda op, graph: [type(v).__name__ for v in refusals(op, graph)]  # noqa: E731
    assert kinds(FixedPointCut((cut,), at), free) == ['NotProduced']
    assert kinds(cut, free) == ['NotProduced']
    assert kinds(StatedCut((cut,), at), StatedCut((cut,), at).apply(free)) == ['AlreadyCut',
                                                                             'DoesNotRead']


# ---------------------------------------------------------------- the linking

def test_local_linking_names_the_copies_and_the_link_after_the_owner():
    '''Two owners' copies of one place are two names, and so are their links.'''
    graph = built(Undetermine(SYSTEM), Determine(SYSTEM, (z1, z2, x1)))
    one = LINK(SUBPROBLEM_1, {z1: (D1_NODE,)})
    two = LINK(SUBPROBLEM_2, {z1: (D2_NODE,)})
    g = two.apply(one.apply(graph))
    assert one.copies == (Local(SUBPROBLEM_1)(z1),) and two.copies == (Local(SUBPROBLEM_2)(z1),)
    assert one.at == LINK.bound_at(SUBPROBLEM_1, {}) == Local(SUBPROBLEM_1)(SUBPROBLEM_1)
    assert str(one.copies[0]) != str(two.copies[0]) and one.at != two.at
    assert g[one.at].condition.relations == (Relation(Local(SUBPROBLEM_1)(z1), z1, Eq),)
    assert g[one.at].owns == ()
    assert Local(SUBPROBLEM_2)(z1) not in Dependencies.of(g).owner        # no node's, yet
    assert set(g.readers[Local(SUBPROBLEM_1)(z1)]) == {D1_NODE, one.at}
    assert repr(LINK) == 'local_linking()'


# ---------------------------------------------------------------- the groups, per preset

CO_PARTS = {SUBPROBLEM_1: (D1_NODE, G1_FN, SUBPROBLEM_1), SUBPROBLEM_2: (D2_NODE, G2_FN, G2_NODE)}
SPLIT_PARTS = {SUBPROBLEM_1: (D1_NODE, F1_NODE, G1_FN, SUBPROBLEM_1),
               SUBPROBLEM_2: (D2_NODE, F2_NODE, G2_FN, G2_NODE)}
'''Each part's members: its problem, and what it holds. Part 2 is its one requirement.'''


@pytest.fixture
def co_parts():
    '''CO: the top keeps `z` and `F1`, `F2`, `F`; part 1 owns `x1`.'''
    return built(Undetermine(SYSTEM), Determine(SYSTEM, (z1, z2)),
                 *part(SUBPROBLEM_1, G1_NODE, BOUND_NODES['x1'], unknowns=(x1,)),
                 *part(SUBPROBLEM_2, G2_NODE))


@pytest.fixture
def atc_parts():
    '''ATC: the top keeps `z` alone, each part its discipline, term and constraint.'''
    return built(Undetermine(SYSTEM), Determine(SYSTEM, (z1, z2)), Delete((F_NODE,)),
                 *part(SUBPROBLEM_1, G1_NODE, BOUND_NODES['x1'], unknowns=(x1,)),
                 *part(SUBPROBLEM_2, G2_NODE))


@pytest.fixture
def alc_parts():
    '''ALC: no top; `z` goes to part 1 with `x1` (R21).'''
    return built(Undetermine(SYSTEM), Delete((SYSTEM, F_NODE)),
                 *part(SUBPROBLEM_1, G1_NODE, BOUND_NODES['z1'], BOUND_NODES['z2'],
                       BOUND_NODES['x1'], unknowns=(z1, z2, x1)),
                 *part(SUBPROBLEM_2, G2_NODE))


def test_co_links_the_recipe_s_cuts(co_parts):
    '''`co`, `:138`-`:142`: the top's targets of `y1`, `y2` and `x1`, each part's `z`.'''
    top = {**targets(co_parts, CO_PARTS[SUBPROBLEM_1]), **targets(co_parts, CO_PARTS[SUBPROBLEM_2])}
    assert as_sets(top) == {y2: {D1_NODE, F2_NODE}, y1: {D2_NODE, F1_NODE}, x1: {F1_NODE}}
    own = {p: reads_of(co_parts, members, (z1, z2)) for p, members in CO_PARTS.items()}
    assert as_sets(own[SUBPROBLEM_1]) == {z1: {D1_NODE}, z2: {D1_NODE}}
    assert as_sets(own[SUBPROBLEM_2]) == {z1: {D2_NODE}, z2: {D2_NODE}}
    g = co_parts
    for owner, group in ((SYSTEM, top), *own.items()):
        g = LINK(owner, group).apply(g)
    for owner, group in ((SYSTEM, top), *own.items()):
        for v, readers in group.items():       # and the link stating the copy, which owns nothing
            assert set(g.readers[Local(owner)(v)]) == {*readers, LINK.bound_at(owner, group)}


def test_atc_links_the_recipe_s_cuts(atc_parts):
    '''`atc`, `:261`-`:264`: the top's targets of `y1` and `y2`, each part's `z`.'''
    top = {**targets(atc_parts, SPLIT_PARTS[SUBPROBLEM_1]),
           **targets(atc_parts, SPLIT_PARTS[SUBPROBLEM_2])}
    assert as_sets(top) == {y2: {D1_NODE}, y1: {D2_NODE}}
    own = {p: reads_of(atc_parts, members, (z1, z2)) for p, members in SPLIT_PARTS.items()}
    assert as_sets(own[SUBPROBLEM_1]) == {z1: {D1_NODE}, z2: {D1_NODE}}
    assert as_sets(own[SUBPROBLEM_2]) == {z1: {D2_NODE}, z2: {D2_NODE, F2_NODE}}


def test_alc_links_the_recipe_s_cuts(alc_parts):
    '''`alc`, `:335`-`:337`: each part's copy of every linking place it reads.'''
    others = {SUBPROBLEM_1: SPLIT_PARTS[SUBPROBLEM_2], SUBPROBLEM_2: SPLIT_PARTS[SUBPROBLEM_1]}
    copies = {p: not_produced(alc_parts, members, others[p]) for p, members in SPLIT_PARTS.items()}
    assert as_sets(copies[SUBPROBLEM_1]) == {y2: {D1_NODE}}
    assert as_sets(copies[SUBPROBLEM_2]) == {y1: {D2_NODE}, z1: {D2_NODE}, z2: {D2_NODE, F2_NODE}}
    g = alc_parts
    for owner, group in copies.items():
        g = LINK(owner, group).apply(g)
    # with its link, part 2 reads the linking places only where it holds its copies to them
    link = LINK.bound_at(SUBPROBLEM_2, {})
    left = not_produced(g, (*SPLIT_PARTS[SUBPROBLEM_2], link), others[SUBPROBLEM_2])
    assert left.keys() == copies[SUBPROBLEM_2].keys() and set(left.values()) == {(link,)}
