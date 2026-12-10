'''The rewrites on a relational condition: `Determine` and `Undetermine`, which name and drop
its unknowns; `FixedPointCut`, cuts closed by a problem on their copies; `Relax`, relations
minimised instead of held; and `Scalarise`, a problem's objectives folded into one.'''

import dataclasses
from collections.abc import Iterator, Sequence

from ..core import (
    Composite, ConditionalNode, Cut, FunctionalNode, GraphOp, Insert, Label, Graph, Place,
    Replace, SetOwnsInside, Violation,
)
from ..core.conditional.ops import chooses_unknowns
from ..core.frozen import OrderedMap, as_ordered_map, converted
from .relational_condition import Eq, Min, Objective, Relation, RelationalCondition


# ---------------------------------------------------------------- the unknowns

def check_unknowns(op: 'Determine') -> Iterator[Violation]:
    """Something is determined."""
    if not op.owns_inside:
        yield NoUnknowns()


def check_determines_nothing_yet(op: 'Determine', graph: Graph) -> Iterator[Violation]:
    """The node determines nothing yet: unknowns are set, never added to."""
    node = graph[op.node]
    if chooses_unknowns(node) and node.driver is None and node.owns_inside:   # else `SetOwnsInside` refuses it
        yield AlreadyDetermined(op.node, node.owns_inside)


def check_determines_something(op: 'Undetermine', graph: Graph) -> Iterator[Violation]:
    """There is something to drop."""
    node = graph[op.node]
    if chooses_unknowns(node) and node.driver is None and not node.owns_inside:   # else `SetOwnsInside` refuses it
        yield AlreadyUndetermined(op.node)


class Determine[N: Label, V: Place](SetOwnsInside[N, V]):
    """Name the unknowns a requirement determines: `SetOwnsInside` in the words of a
    relation, on a node that determines nothing yet."""

    checks = (check_unknowns,)
    checks_graph = (check_determines_nothing_yet,)

    def __repr__(self) -> str:
        return f'determine({self.node} <- {", ".join(str(u) for u in self.owns_inside)})'


class Undetermine[N: Label, V: Place](SetOwnsInside[N, V]):
    """The inverse of `Determine`: the unknowns dropped, the condition node kept."""

    owns_inside : tuple[V, ...] = ()

    checks_graph = (check_determines_something,)

    def __repr__(self) -> str:
        return f'undetermine({self.node})'


# ---------------------------------------------------------------- cut, closed

def check_cuts(op: 'FixedPointCut') -> Iterator[Violation]:
    '''Something is cut, and no variable twice: two copies of one place would assume two
    values for it.'''
    if not op.cuts:
        yield NothingCut(op.spelled)
        return
    if dupes := tuple(dict.fromkeys(v for v in op.vars if op.vars.count(v) > 1)):
        yield CutTwice(dupes, op.made)


class FixedPointCut[N: Label, V: Place](Composite[N, V]):
    '''
    Several cuts and the problem that determines every copy they mint: `^copy.x = x` per
    cut, so the condition *is* the next iterate and the loop is re-closed through it.
    '''

    cuts : tuple[Cut[N, V], ...]
    at   : N
    '''Where the problem closing the cuts is bound -- a binding of its own.'''

    checks = (check_cuts,)
    spelled, made = 'fixed_point_cut', 'closure'     # how a refusal names the op and its node

    @property
    def vars(self) -> tuple[V, ...]:
        '''What was cut, in the order the cuts were given.'''
        return tuple(c.var for c in self.cuts)

    @property
    def copies(self) -> tuple[V, ...]:
        '''The copies the readers end up reading, one per cut.'''
        return tuple(c.copy for c in self.cuts)

    @property
    def definition(self) -> ConditionalNode[V]:
        '''One relation per cut, paired by the order the cuts were given.'''
        return ConditionalNode(RelationalCondition(
            relations  = tuple(Relation(m, v, Eq) for m, v in zip(self.copies, self.vars)),
            objectives = (),
            owns_inside = self.copies, reads_outside=(),
        ))

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        return (*self.cuts, Insert({self.at: self.definition}))

    def __repr__(self) -> str:
        cut = ', '.join(f'{v}->{m}' for v, m in zip(self.vars, self.copies))
        return f'{self.spelled}({cut} @ {self.at})'


class LinkCut[N: Label, V: Place](FixedPointCut[N, V]):
    '''
    Several cuts linking problems: the readers given read a copy of each place, and a
    condition at `at` holds `copy = place` per cut, owning the copies -- `FixedPointCut`'s
    graph, read as a link. The condition is no closure: the preset combines it into the
    problem the copies belong to, where it is held (a target, CO1) or relaxed by `Relax`
    (CO2, ATC, ALC). Its own name, so a plan says which of the two it records.
    '''

    spelled, made = 'link_cut', 'link'


# ---------------------------------------------------------------- relations, relaxed

def _states(relation: Relation, pair: tuple) -> bool:
    '''Whether `relation` is the equality of the pair's two places, either way round.'''
    return relation.op is Eq and {relation.lhs, relation.rhs} == set(pair)


def check_pairs(op: 'Relax') -> Iterator[Violation]:
    '''Something is relaxed, each pair two places.'''
    if not op.pairs:
        yield NothingRelaxed()
    if odd := tuple(p for p in op.pairs if not (isinstance(p, tuple) and len(p) == 2)):
        yield NotAPair(odd)


def check_relaxes_undriven_and_stated(op: 'Relax', graph: Graph) -> Iterator[Violation]:
    '''`into` and every source are undriven relational problems, and where sources are named
    each pair is stated by one of them.'''
    for at in dict.fromkeys((op.into, *op.sources)):
        node = graph[at] if at in graph else None
        if not isinstance(node, ConditionalNode) or not isinstance(node.condition, RelationalCondition):
            yield NotRelationalProblem(at)
            return
        if node.driver is not None:
            yield RelaxesDriven(at)
    if op.sources and (unstated := tuple(
            p for p in op.pairs
            if not any(_states(r, p) for s in op.sources for r in graph[s].condition.relations))):
        yield PairNotStated(unstated, op.sources)


class Relax[N: Label, V: Place](Composite[N, V]):
    '''
    Relations minimised instead of held: a node at `at` reads `parameters`, then each pair's
    two places in order, and owns `discrepancy`, φ over the pairs, which `into` minimises
    beside its other objectives. Each pair's relation, `a = b` either way round, is taken off
    whichever of `sources` states it, and a parameter no relation left uses with it (φ reads
    it now); with no source, φ only reads the pairs, held or relaxed elsewhere. No sum is
    built: `into`'s objectives and φ are folded by `Scalarise`.
    '''

    into        : N
    pairs       : tuple[tuple[V, V], ...]
    at          : N
    '''Where φ binds -- a binding of its own.'''
    discrepancy : V
    '''What φ owns, and `into` minimises.'''
    parameters  : tuple[V, ...] = ()
    '''What φ reads before the pairs, held fixed by `into`: a weight, the multipliers.'''
    sources     : tuple[N, ...] = ()
    attributes  : OrderedMap = converted(as_ordered_map, default={})
    '''What φ's node carries, its implementation among them: `body(*parameters, *pairs)`,
    handed in by a consumer.'''

    checks = (check_pairs,)
    checks_graph = (check_relaxes_undriven_and_stated,)

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        phi = FunctionalNode((*self.parameters, *(v for p in self.pairs for v in p)),
                             (self.discrepancy,), attributes=self.attributes)
        replaced: dict = {}
        for s in self.sources:
            c = graph[s].condition
            kept = tuple(r for r in c.relations if not any(_states(r, p) for p in self.pairs))
            if len(kept) != len(c.relations):
                fixed = tuple(q for q in c.parameters if any(q in r.terms for r in kept))
                replaced[s] = dataclasses.replace(graph[s], condition=dataclasses.replace(
                    c, relations=kept, reads_outside=fixed))
        node = replaced.get(self.into, graph[self.into])
        replaced[self.into] = dataclasses.replace(node, condition=dataclasses.replace(
            node.condition, objectives=(*node.condition.objectives, Objective(self.discrepancy, Min))))
        return (Insert({self.at: phi}), Replace(OrderedMap(replaced)))

    def __repr__(self) -> str:
        off = f' off {", ".join(map(str, self.sources))}' if self.sources else ''
        return f'relax({len(self.pairs)} pairs{off} -> min {self.discrepancy} in {self.into} @ {self.at})'


# ---------------------------------------------------------------- objectives, folded

def check_folds_several(op: 'Scalarise', graph: Graph) -> Iterator[Violation]:
    '''The problem is an undriven relational condition minimising several objectives.'''
    node = graph[op.problem]
    condition = getattr(node, 'condition', None)
    if not isinstance(node, ConditionalNode) or not isinstance(condition, RelationalCondition):
        yield NotRelationalProblem(op.problem)
        return
    if node.driver is not None:
        yield FoldsDriven(op.problem)
    if len(condition.objectives) < 2:
        yield NothingToFold(op.problem, len(condition.objectives))
    if maximised := tuple(o.place for o in condition.objectives if o.sense is not Min):
        yield FoldsMaximised(op.problem, maximised)


class Scalarise[N: Label, V: Place](Composite[N, V]):
    '''
    A problem's objectives folded into one: a node at `at` reads `weights` and the objectives,
    in the order the condition holds them, and owns `weighted`, which the problem then
    minimises alone. What a `WeightedMinimisation` driver does inside, written in the graph,
    so a single-objective driver answers the problem.
    '''

    problem  : N
    at       : N
    '''Where the fold binds -- a binding of its own.'''
    weights  : V
    '''What the fold reads first: one vector, an entry per objective in the condition's order,
    as the `Weights` a weighted driver takes.'''
    weighted : V
    '''What the fold owns, and the problem minimises.'''
    attributes : OrderedMap = converted(as_ordered_map, default={})
    '''What the fold node carries, its implementation among them: `body(weights,
    *objectives)`, handed in by a consumer, since the language says nothing of how a node
    runs.'''

    checks_graph = (check_folds_several,)

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        node = graph[self.problem]
        objectives = tuple(o.place for o in node.condition.objectives)
        fold = FunctionalNode((self.weights, *objectives), (self.weighted,),
                              attributes=self.attributes)
        folded = dataclasses.replace(node, condition=dataclasses.replace(
            node.condition, objectives=(Objective(self.weighted, Min),)))
        return (Insert({self.at: fold}), Replace({self.problem: folded}))

    def __repr__(self) -> str:
        return f'scalarise({self.problem} -> min {self.weighted} @ {self.at})'


# ----------------------------------------------------------------- violation finals

class NotRelationalProblem(Violation):
    problem : Label
    error    = TypeError
    template = '{problem!r} is not a condition node stating relations and objectives'

class NothingRelaxed(Violation):
    error    = ValueError
    template = 'relax(): no pair -- nothing is relaxed'

class NotAPair(Violation):
    pairs : tuple
    error    = TypeError
    template = '{pairs!r}: a pair is two places, the two sides of a relation `a = b`'

class RelaxesDriven(Violation):
    problem : Label
    error    = ValueError
    template = ('{problem!r} is driven: its driver answers the condition as it stands -- '
                '`Undrive` it before relaxing into it or off it')

class PairNotStated(Violation):
    pairs   : tuple
    sources : tuple
    error    = ValueError
    template = ('{pairs!r}: no relation of {sources!r} states it -- relax a relation off the '
                'problem holding it, or name no source to only penalise the pair')

class FoldsDriven(Violation):
    problem : Label
    error    = ValueError
    template = ('{problem!r} is driven: its driver answers the objectives it holds -- `Undrive` '
                'it before folding them')

class NothingToFold(Violation):
    problem : Label
    count   : int
    error    = ValueError
    template = ('{problem!r} has {count} objective(s): scalarise folds several into one, so '
                'there is nothing to fold')

class FoldsMaximised(Violation):
    problem : Label
    places  : tuple
    error    = ValueError
    template = ('{problem!r} maximises {places!r}: the fold is minimised -- state `min` of '
                'what you maximise, negated')


class NothingCut(Violation):
    op : str
    error    = ValueError
    template = '{op}(): nothing cut'

class CutTwice(Violation):
    places : tuple
    made   : str
    error    = ValueError
    template = ('{places!r} is cut twice in one {made} -- two copies of one place would '
                'assume two values for it')


class NoUnknowns(Violation):
    error    = ValueError
    template = 'determine(): no unknowns -- a condition node that determines nothing is what it already is'


class AlreadyDetermined(Violation):
    requirement : Label
    unknowns    : tuple[Place, ...]
    error    = TypeError
    template = ('{requirement!r} already determines {unknowns!r} -- `Undetermine` it first, so '
                'the earlier choice is dropped deliberately rather than silently replaced')


class AlreadyUndetermined(Violation):
    problem : Label
    error    = TypeError
    template = '{problem!r} already determines nothing, so there is nothing to take off'
