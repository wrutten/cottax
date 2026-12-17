'''
`Combine`, the architectures' fold: condition nodes folded into one by the join their
condition's kind answers (`ModelReading.join`), and `Split` and `Extract`, its inverses by
the pieces the kind takes a condition apart into (`ModelReading.atoms`). Not core's, since
what joins two conditions is said by the language stating them -- so a toy kind in a toy
place answers its own join and atoms here, and the ops read nothing else of it.
'''

from toy_places import Segmented
from cottax.core import Place

import dataclasses
from dataclasses import dataclass

import pytest
from graphs import refusals

from cottax.consumers.architectures import Atom, Combine, Extract, Split
from cottax.consumers.architectures.interface import ModelReading
from cottax.consumers.architectures.refusals import (
    CarriesAttributes, FoldsDriven, LeavesNothing, NestedInFold, NodeTwice, NotAddable,
    NotOfKind, NotReadInside, NotSplittable, NothingExtracted, NothingToCombine, NothingToSplit,
    ParentsDiffer, PlaceTwice, SplitsCarrying, SplitsDetermined, SplitsNested, SplitsNoCondition,
    Straddles,
)
from cottax.core import (
    Condition, ConditionalNode, Delete, Executable,
    Graph, Mint, Minting, NodeDefinition, violations,
)
from cottax.core.conditional import Driver, DriverFamily
from cottax.core.frozen import OrderedMap, answers
from cottax.core.maths.definition import ReadsOwn
from cottax.core.plan.edit import NameTaken


# ---------------------------------------------------------------- a toy place and kind

@dataclass(frozen=True)
class Word(Segmented):
    '''A place as a word of plain strings: the whole of `Place`.'''

    segments : tuple[str, ...]

    def __init__(self, segments):
        object.__setattr__(self, 'segments',
                           tuple(segments.split('.')) if isinstance(segments, str)
                           else tuple(segments))

    def __str__(self) -> str:
        return '.'.join(str(k) for k in self.segments)


@answers(Word)
class WordMinting(Minting):
    '''A word wears a purpose as its first segment.'''

    def minted(self, m, word):  return Word((m, *word.segments))
    def mint_of(self, word):    return next((k for k in word.segments[:1] if isinstance(k, Mint)), None)
    def unminted(self, word):   return Word(word.segments[1:]) if self.mint_of(word) else word


class Toy(NodeDefinition):
    '''A definition as two tuples of `Word`s.'''
    reads : tuple = ()
    owns  : tuple = ()
    def relabel(self, renaming): return self


class States(Condition):
    '''A bare condition: two bare tuples, no relation anywhere.'''
    reads_inside  : tuple = ()
    owns_inside   : tuple = ()
    reads_outside = ()
    owns_outside  = ()
    def relabel(self, renaming): return self


class Unjoined(States):
    '''A kind no reading joins.'''


@answers(States)
class StatesReading(ModelReading):
    '''The whole of what `Combine`, `Split` and `Extract` ask of a kind: its join and its
    atoms, one per place read inside -- no relation anywhere.'''

    def not_implicit(self, graph, problem): return ()
    def body(self, graph, problem):         return ()
    def combines_as(self, condition):       return States

    def join(self, condition, other):
        return States(condition.reads_inside + other.reads_inside,
                      condition.owns_inside + other.owns_inside)

    def atoms(self, condition):
        return tuple(States((p,), ()) for p in condition.reads_inside)


@answers(Unjoined)
class UnjoinedReading(ModelReading):
    def not_implicit(self, graph, problem): return ()
    def body(self, graph, problem):         return ()
    def combines_as(self, condition):       return None


class Anything(DriverFamily):
    '''A family answering any condition, taking and offering nothing.'''
    accepts = staticmethod(lambda condition: True)
    requires = ()


class Note:
    '''An attribute with no opinion on the node carrying it.'''


def places(names):          return tuple(Word(n) for n in names)
def toy(reads, owns):       return Toy(places(reads), places(owns))
def condition(reads, owns): return States(places(reads), places(owns))
def states(reads, owns):    return ConditionalNode(condition(reads, owns))


def G(definitions, within=None):
    return Graph(OrderedMap(definitions), OrderedMap(within or {}))


# ---------------------------------------------------------------- the fold

def test_a_fold_is_generic_in_the_place_and_in_the_kind():
    '''The fold reads no relation: it folds by the join the kind's reading answers, and
    knows nothing else about it. Here a toy condition in a toy place: the fold still binds,
    keeps a binding and refuses a kind that is not it.'''
    a, b, t = Word('a'), Word('b'), Word('t')
    g = G({a: states(['y'], ['x']), b: states(['z'], ['w']), t: toy([], ['k'])})

    fresh = Combine(Word('both'), (a, b), States).apply(g)
    assert tuple(fresh.definitions) == (t, Word('both'))          # bound at the end
    assert fresh[Word('both')].reads_inside == places(['y', 'z'])
    assert fresh[Word('both')].owns_inside == places(['x', 'w'])

    kept = Combine(a, (a, b), States).apply(g)
    assert tuple(kept.definitions) == (a, t)                      # `a` where it was
    assert kept[a] == states(['y', 'z'], ['x', 'w'])

    with pytest.raises(TypeError, match='one kind only'):
        Combine(a, (a, t), States).apply(g)


def test_a_fold_keeps_the_nesting_it_finds_and_decides_none():
    """What was nested in a folded node is nested in the fold, and the fold sits where the
    folded nodes all sit. Folded nodes nested apart, or one nested in another, are refused:
    each would be a nesting decided by the fold -- `Nest` or `Unnest` them first."""
    a, b, s, p, q, t = map(Word, ('a', 'b', 's', 'p', 'q', 't'))
    defs = {a: states(['y'], ['x']), b: states(['z'], ['w']), s: states(['u'], ['v']),
            p: states(['m'], ['n']), q: states(['k'], ['l'])}
    def within(at, nodes, nesting):
        return dict(Combine(at, nodes, States).apply(G(defs, nesting)).within)
    def refused(at, nodes, nesting):
        return [type(v) for v in refusals(Combine(at, nodes, States), G(defs, nesting))]

    assert within(a, (a, b), {}) == {}
    assert within(a, (a, b), {s: b}) == {s: a}                    # a child is carried
    assert within(t, (a, b), {s: b}) == {s: t}
    assert within(a, (a, b), {a: p, b: p}) == {a: p}              # one parent: the fold's
    assert within(t, (a, b), {a: p, b: p}) == {t: p}
    assert within(a, (a, b), {a: p, b: p, s: b}) == {a: p, s: a}

    assert refused(a, (a, b), {b: p}) == [ParentsDiffer]          # nesting `a` in `p` is a decision
    assert refused(a, (a, b), {a: p}) == [ParentsDiffer]          # ... and so is nesting `b`
    assert refused(t, (a, b), {a: p}) == [ParentsDiffer]
    assert refused(a, (a, b), {a: p, b: q}) == [ParentsDiffer]
    assert refused(a, (a, b), {b: a}) == [NestedInFold]           # the fold inside itself
    assert refused(a, (a, b), {a: b}) == [NestedInFold]
    assert refused(t, (a, b, s), {s: b}) == [NestedInFold]        # not dropped quietly either


def test_a_fold_is_asked_of_its_result_and_never_of_a_step_toward_it():
    """`P -> h -> Q -> k -> R -> f -> P`, `Q` nested in `P`. Removing `R` alone would take
    `Q` off `P`'s cycle; folding `R` into `P` keeps it on, and the result is the graph
    written directly."""
    P, h, Q, k, R, f = map(Word, ('P', 'h', 'Q', 'k', 'R', 'f'))
    defs = {P: states(['c'], ['p']), h: toy(['p'], ['x1']), Q: states(['x1'], ['q']),
            k: toy(['q'], ['x2']), R: states(['x2'], ['r']), f: toy(['r'], ['c'])}
    g = G(defs, {Q: P})
    folded = Combine(P, (P, R), States).apply(g)
    direct = G({P: states(['c', 'x2'], ['p', 'r']), h: defs[h], Q: defs[Q], k: defs[k],
                f: defs[f]}, {Q: P})
    assert folded == direct
    assert tuple(folded.definitions) == (P, h, Q, k, f)
    alone = Delete((R,)).apply(g)                               # the step alone is carried ...
    assert dict(alone.within) == {Q: P}
    with pytest.raises(ValueError, match='not on one cycle'):
        Executable.prove(alone)                                  # ... and refused as executable


def test_a_fold_joins_conditions_and_neither_what_they_carry_nor_what_drives_them():
    '''What two nodes carry has no join, and which algorithm answers a join is not read off
    the two: a fold is of bare conditions, implemented and driven after.'''
    a, b = Word('a'), Word('b')
    noted = G({a: dataclasses.replace(states(['y'], ['u']), attributes=OrderedMap({Note: 'n'})),
               b: states(['z'], ['v'])})
    assert [type(v) for v in refusals(Combine(a, (a, b), States), noted)] == [CarriesAttributes]
    driven = G({a: dataclasses.replace(states(['y'], ['u']), driver=Driver(Anything)),
                b: states(['z'], ['v'])})
    assert list(refusals(Combine(a, (a, b), States), driven)) == [FoldsDriven((a,))]


def test_every_refusal_of_a_fold_has_wording():
    '''Each refusal kind `Combine` can name, produced and formatted.'''
    a, b, c, t = Word('a'), Word('b'), Word('c'), Word('t')
    def kinds(found):
        found = list(found)
        for v in found:
            v.message                                   # formats, so the roles match the template
        return [type(v) for v in found]
    assert kinds(violations(Combine, a, (b,), States)) == [NothingToCombine]
    assert kinds(violations(Combine, a, (b, b), States)) == [NodeTwice]
    assert kinds(violations(Combine, a, (a, b), Unjoined)) == [NotAddable]
    assert kinds(violations(Combine, a, (a, b), Toy)) == [NotAddable]
    g = G({a: states(['y'], ['u']), b: toy([], ['x']), t: states(['w'], ['s'])})
    assert kinds(refusals(Combine(a, (a, b), States), g)) == [NotOfKind]
    assert kinds(refusals(Combine(b, (a, t), States), g)) == [NameTaken]
    cyc = G({a: states(['y'], ['x']), b: toy(['x'], ['y']), c: states(['x'], ['z'])}, {a: c})
    assert kinds(refusals(Combine(t, (a, b), States), cyc)) == [NotOfKind, ParentsDiffer]
    assert kinds(refusals(Combine(t, (c, a), States), cyc)) == [NestedInFold]
    assert kinds(refusals(Combine(t, (c, a), States), G(dict(cyc.definitions)))) == [ReadsOwn]   # the join's own refusal


# ---------------------------------------------------------------- the inverses: taken apart

def test_a_split_is_a_node_per_piece_and_folding_them_is_the_node_again():
    """Each piece at `^atom[<i>].<node>`, the node gone; the pieces folded, in order, state
    what it did."""
    a, t = Word('a'), Word('t')
    g = G({a: states(['y', 'z'], []), t: toy([], ['k'])})
    split = Split(a).apply(g)
    y, z = Atom(0)(a), Atom(1)(a)
    assert tuple(split.definitions) == (t, y, z)
    assert (split[y], split[z]) == (states(['y'], []), states(['z'], []))
    assert Combine(a, (y, z), States).apply(split)[a] == g[a]
    assert repr(Split(a)) == 'split(a)'


def test_an_extract_takes_the_pieces_over_its_places_and_undoes_a_fold():
    """The pieces over the places, joined, to a node of their own, appended; the rest stays
    where the node was. Extracting what a fold joined last is the graph before the fold."""
    a, b, t = Word('a'), Word('b'), Word('t')
    g = G({a: states(['y', 'z'], []), t: toy([], ['k'])})
    taken = Extract(a, b, places(['z'])).apply(g)
    assert tuple(taken.definitions) == (a, t, b)
    assert (taken[a], taken[b]) == (states(['y'], []), states(['z'], []))
    assert Combine(a, (a, b), States).apply(taken) == g
    apart = G({a: states(['y'], []), t: toy([], ['k']), b: states(['z'], [])})
    assert Extract(a, b, places(['z'])).apply(Combine(a, (a, b), States).apply(apart)) == apart


def test_taking_apart_moves_no_unknown_and_decides_no_nesting():
    """A problem is taken apart undetermined (`Undetermine` it first), and a node at either
    end of a nesting not at all (`Unnest` it first), by either op."""
    a, b, p = Word('a'), Word('b'), Word('p')
    for op in (Split(a), Extract(a, b, places(['z']))):
        def refused(defs, within=None):
            return [type(v) for v in refusals(op, G(defs, within))]
        assert refused({a: states(['y', 'z'], ['x'])}) == [SplitsDetermined]
        assert refused({a: states(['y', 'z'], []), p: states(['m'], ['n'])}, {a: p}) == [SplitsNested]
        assert refused({a: states(['y', 'z'], []), p: states(['m'], ['n'])}, {p: a}) == [SplitsNested]


def test_every_refusal_of_taking_apart_has_wording():
    '''Each refusal kind `Split` and `Extract` can name, produced and formatted.'''
    a, b, t = Word('a'), Word('b'), Word('t')
    def kinds(found):
        found = list(found)
        for v in found:
            v.message
        return [type(v) for v in found]
    z = places(['z'])
    assert kinds(violations(Extract, a, b, ())) == [NothingExtracted]
    assert kinds(violations(Extract, a, b, z + z)) == [PlaceTwice]
    g = G({a: states(['y', 'z'], []), t: toy([], ['k']), b: ConditionalNode(Unjoined((Word('u'),), ()))})
    assert kinds(refusals(Split(t), g)) == [SplitsNoCondition]
    assert kinds(refusals(Split(b), g)) == [NotSplittable]
    assert kinds(refusals(Split(a), G({a: states(['y'], [])}))) == [NothingToSplit]
    assert kinds(refusals(Split(a), G({a: states(['y', 'z'], []), Atom(1)(a): toy([], ['k'])}))) == [NameTaken]
    assert kinds(refusals(Extract(a, t, z), g)) == [NameTaken]
    assert kinds(refusals(Extract(a, Word('c'), places(['w'])), g)) == [NotReadInside]
    assert kinds(refusals(Extract(a, Word('c'), places(['y', 'z'])), g)) == [LeavesNothing]
    noted = G({a: dataclasses.replace(states(['y', 'z'], []), attributes=OrderedMap({Note: 'n'}))})
    assert list(refusals(Split(a), noted)) == [SplitsCarrying(a, ('Note',))]
    driven = G({a: dataclasses.replace(states(['y', 'z'], []), driver=Driver(Anything))})
    assert list(refusals(Split(a), driven)) == [SplitsCarrying(a, ('a driver',))]
