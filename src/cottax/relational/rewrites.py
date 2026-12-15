'''The rewrites on a relational condition: `Determine` and `Undetermine`, which name and drop
its unknowns; `FixedPointCut`, cuts closed by a problem on their copies, and `StatedCut`, cuts
stated by a condition determining nothing; `Duplicate`, a condition copied, determining
nothing; `Relax`, a constraint minimised instead of held, and `Hold`, relations a problem
holds besides; `Scalarise`, a problem's objectives folded into one; and `OuterLoop`, places
held fixed made the unknowns of a fixed point around a problem.'''

import dataclasses
from abc import abstractmethod
from collections.abc import Iterator, Sequence
from typing import ClassVar

from ..core import (
    Composite, ConditionalNode, Cut, FunctionalNode, GraphOp, Insert, Label, Graph, Nest, Place,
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

def check_cuts(op: '_Cuts') -> Iterator[Violation]:
    '''Something is cut, and no variable twice: two copies of one place would assume two
    values for it.'''
    if not op.cuts:
        yield NothingCut(op.spelled)
        return
    if dupes := tuple(dict.fromkeys(v for v in op.vars if op.vars.count(v) > 1)):
        yield CutTwice(dupes, op.made)


class _Cuts[N: Label, V: Place](Composite[N, V]):
    '''Several cuts and the condition at `at` stating `copy = place` per cut: what the two
    finals say of the copies is the condition's `definition`.'''

    cuts : tuple[Cut[N, V], ...]
    at   : N
    '''Where the condition stating the cuts is bound -- a binding of its own.'''

    checks = (check_cuts,)
    spelled : ClassVar[str]
    made    : ClassVar[str]
    '''How a refusal names the op, and its node.'''

    @property
    def vars(self) -> tuple[V, ...]:
        '''What was cut, in the order the cuts were given.'''
        return tuple(c.var for c in self.cuts)

    @property
    def copies(self) -> tuple[V, ...]:
        '''The copies the readers end up reading, one per cut.'''
        return tuple(c.copy for c in self.cuts)

    @property
    def relations(self) -> tuple[Relation[V], ...]:
        '''One relation per cut, `copy = place`, paired by the order the cuts were given.'''
        return tuple(Relation(m, v, Eq) for m, v in zip(self.copies, self.vars))

    @property
    @abstractmethod
    def definition(self) -> ConditionalNode[V]:
        '''The condition node stating the cuts.'''

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        return (*self.cuts, Insert({self.at: self.definition}))

    def __repr__(self) -> str:
        cut = ', '.join(f'{v}->{m}' for v, m in zip(self.vars, self.copies))
        return f'{self.spelled}({cut} @ {self.at})'


class FixedPointCut[N: Label, V: Place](_Cuts[N, V]):
    '''
    Several cuts and the problem that determines every copy they mint: `^copy.x = x` per
    cut, so the condition *is* the next iterate and the loop is re-closed through it.
    '''

    spelled, made = 'fixed_point_cut', 'closure'

    @property
    def definition(self) -> ConditionalNode[V]:
        return ConditionalNode(RelationalCondition(relations=self.relations, objectives=(),
                                                   owns_inside=self.copies, reads_outside=()))


class StatedCut[N: Label, V: Place](_Cuts[N, V]):
    '''
    Several cuts, stated: the readers given read a copy of each place, and a condition at
    `at` states `copy = place` per cut, determining nothing -- the paper's `Cut`. What the
    copies belong to is said after (`SetOwnsInside`); the condition is held there or relaxed
    (`Relax`). A distributed preset's links (CO, ATC, ALC).
    '''

    spelled, made = 'stated_cut', 'statement'

    @property
    def definition(self) -> ConditionalNode[V]:
        return ConditionalNode(RelationalCondition(relations=self.relations, objectives=(),
                                                   owns_inside=(), reads_outside=()))


# ---------------------------------------------------------------- relations, relaxed

def _states(relation: Relation, pair: tuple) -> bool:
    '''Whether `relation` is the equality of the pair's two places, either way round.'''
    return relation.op is Eq and {relation.lhs, relation.rhs} == set(pair)


def _undriven_relational(at: Label, graph: Graph) -> Iterator[Violation]:
    '''`at` is an undriven relational condition node.'''
    node = graph[at] if at in graph else None
    if not isinstance(node, ConditionalNode) or not isinstance(node.condition, RelationalCondition):
        yield NotRelationalProblem(at)
    elif node.driver is not None:
        yield RelaxesDriven(at)


def _reads_outside(condition: RelationalCondition, relations: tuple, objectives: tuple) -> tuple:
    '''What `condition` reads from outside that `relations` and `objectives` still use.'''
    used = {t for r in relations for t in r.terms} | {o.place for o in objectives}
    return tuple(q for q in condition.parameters if q in used)


# ---------------------------------------------------------------- a condition, duplicated

def check_duplicates(op: 'Duplicate') -> Iterator[Violation]:
    '''Something is copied, each pair two places.'''
    if not op.copies:
        yield NothingDuplicated()
    if op.pairs is not None and (odd := tuple(
            p for p in op.pairs if not (isinstance(p, tuple) and len(p) == 2))):
        yield NotAPair(odd)


def check_duplicated_undriven_and_stated(op: 'Duplicate', graph: Graph) -> Iterator[Violation]:
    '''`node` is an undriven relational condition node, stating each pair asked for.'''
    if found := tuple(_undriven_relational(op.node, graph)):
        yield from found
        return
    relations = graph[op.node].condition.relations
    if op.pairs is not None and (unstated := tuple(
            p for p in op.pairs if not any(_states(r, p) for r in relations))):
        yield PairNotStated(unstated, (op.node,))


class Duplicate[N: Label, V: Place](Composite[N, V]):
    '''
    A condition node copied to each of `copies`, every copy determining nothing, so no place
    gets two owners: the condition held in one place and relaxed in others (ALC's `C`).
    With `pairs`, a copy states only the equalities of those pairs, in their order, and its
    objectives: the part of a consistency one problem prices (ATC's parts, Tosserams et al.
    2008, Eq. 20).
    '''

    node   : N
    copies : tuple[N, ...] = converted(tuple)
    pairs  : tuple[tuple[V, V], ...] | None = None
    '''The pairs whose equalities each copy states; `None` for every relation.'''

    checks = (check_duplicates,)
    checks_graph = (check_duplicated_undriven_and_stated,)

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        node = graph[self.node]
        c = node.condition
        relations = c.relations if self.pairs is None else tuple(
            next(r for r in c.relations if _states(r, p)) for p in self.pairs)
        copy = dataclasses.replace(node, condition=dataclasses.replace(
            c, relations=relations, owns_inside=(),
            reads_outside=_reads_outside(c, relations, c.objectives)))
        return (Insert(OrderedMap({at: copy for at in self.copies})),)

    def __repr__(self) -> str:
        some = '' if self.pairs is None else f', {len(self.pairs)} pairs'
        return f'duplicate({self.node} -> {", ".join(map(str, self.copies))}{some})'


# ---------------------------------------------------------------- a constraint, relaxed

def check_relaxes_equalities_alone(op: 'Relax', graph: Graph) -> Iterator[Violation]:
    '''`node` is an undriven relational condition node stating equalities and nothing else:
    one constraint, replaced whole by its penalty.'''
    if found := tuple(_undriven_relational(op.node, graph)):
        yield from found
        return
    c = graph[op.node].condition
    if c.objectives or any(r.op is not Eq for r in c.relations):
        yield NotEqualitiesAlone(op.node, tuple(str(r) for r in c.relations if r.op is not Eq),
                                 len(c.objectives))
    elif not c.relations:
        yield NothingRelaxed()


class Relax[N: Label, V: Place](Composite[N, V]):
    '''
    A constraint replaced by an objective: `node`, stating equalities alone, minimises φ over
    them instead of holding them. A node at `at` reads `parameters`, then each equality's two
    sides in order, and owns `discrepancy`, φ; `node` keeps what it owns, holds nothing and
    minimises `discrepancy`, reading from outside nothing but φ. What the penalty goes into is
    said after: `Combine` it into a problem, beside that problem's objectives, folded by
    `Scalarise`; `Duplicate` it first to relax one consistency in several problems.
    '''

    # TODO(inequalities): relax `g <= 0` too, through a slack: φ over `g + s**2` (Tosserams
    # et al. 2008, Eq. 23), the slack `s` an unknown the relaxed problem determines, or one
    # handed in among `parameters`. Only equalities are relaxed now (`NotEqualitiesAlone`).

    node        : N
    at          : N
    '''Where φ binds -- a binding of its own.'''
    discrepancy : V
    '''What φ owns, and `node` minimises.'''
    parameters  : tuple[V, ...] = converted(tuple, default=())
    '''What φ reads before the pairs, held fixed by the problem minimising it: a weight,
    the multipliers.'''
    attributes  : OrderedMap = converted(as_ordered_map, default={})
    '''What φ's node carries, its implementation among them: `body(*parameters, *pairs)`,
    handed in by a consumer.'''

    checks_graph = (check_relaxes_equalities_alone,)

    def pairs(self, graph: Graph[N, V]) -> tuple[tuple[V, V], ...]:
        '''Each equality of `node` in `graph` as the pair φ reads, its two sides in order.'''
        return tuple((r.lhs, r.rhs) for r in graph[self.node].condition.relations)

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        phi = FunctionalNode((*self.parameters, *(v for p in self.pairs(graph) for v in p)),
                             (self.discrepancy,), attributes=self.attributes)
        node = graph[self.node]
        relaxed = dataclasses.replace(node.condition, relations=(),
                                      objectives=(Objective(self.discrepancy, Min),),
                                      reads_outside=())
        return (Insert({self.at: phi}),
                Replace(OrderedMap({self.node: dataclasses.replace(node, condition=relaxed)})))

    def __repr__(self) -> str:
        return f'relax({self.node} -> min {self.discrepancy} @ {self.at})'


def check_held(op: 'Hold') -> Iterator[Violation]:
    '''Something is held, each pair a place and a place or zero.'''
    if not op.pairs:
        yield NothingHeld()
    if odd := tuple(p for p in op.pairs if not (isinstance(p, tuple) and len(p) == 2
                                                and p[0] is not None)):
        yield NotAPair(odd)


def check_holds_undriven(op: 'Hold', graph: Graph) -> Iterator[Violation]:
    '''`into` is an undriven relational problem.'''
    node = graph[op.into] if op.into in graph else None
    if not isinstance(node, ConditionalNode) or not isinstance(node.condition, RelationalCondition):
        yield NotRelationalProblem(op.into)
    elif node.driver is not None:
        yield HoldsDriven(op.into)


class Hold[N: Label, V: Place](Composite[N, V]):
    '''
    Relations a problem holds besides its own: `a = b` for each pair, `a = 0` where `b` is
    `None`, after its relations. What a problem holds of what others minimise (CO's top: each
    part's discrepancy at zero, or the pairs the parts relax).
    '''

    into  : N
    pairs : tuple[tuple[V, V | None], ...]

    checks = (check_held,)
    checks_graph = (check_holds_undriven,)

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        node = graph[self.into]
        relations = (*node.condition.relations, *(Relation(a, b, Eq) for a, b in self.pairs))
        return (Replace({self.into: dataclasses.replace(node, condition=dataclasses.replace(
            node.condition, relations=relations))}),)

    def __repr__(self) -> str:
        return f'hold({len(self.pairs)} in {self.into})'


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


# ---------------------------------------------------------------- an outer loop

def check_loop(op: 'OuterLoop') -> Iterator[Violation]:
    '''Something is updated, one update per unknown.'''
    if not op.unknowns or len(op.unknowns) != len(op.updated):
        yield NotOnePerUnknown(op.unknowns, op.updated)


class OuterLoop[N: Label, V: Place](Composite[N, V]):
    '''
    Places the problems inside read as fixed, made the unknowns of a fixed point around them:
    a node at `update_at` reads `reads` and owns `updated`, one per unknown; a condition at
    `at` owns `unknowns` and holds `u = u⁺` for each; `inner` is nested in it, so every
    iteration solves `inner` at the unknowns and updates them from its answer. ALC's method
    of multipliers, the update a body handed in.
    '''

    inner     : N
    at        : N
    '''Where the fixed point binds.'''
    unknowns  : tuple[V, ...]
    updated   : tuple[V, ...]
    reads     : tuple[V, ...]
    '''What the update reads, in order: its parameters, the unknowns, what it is computed from.'''
    update_at : N
    '''Where the update binds.'''
    attributes : OrderedMap = converted(as_ordered_map, default={})
    '''What the update's node carries, its implementation among them, handed in by a consumer.'''

    checks = (check_loop,)

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        update = FunctionalNode(self.reads, self.updated, attributes=self.attributes)
        loop = ConditionalNode(RelationalCondition(
            relations=tuple(Relation(u, n, Eq) for u, n in zip(self.unknowns, self.updated)),
            objectives=(), owns_inside=self.unknowns, reads_outside=()))
        return (Insert({self.update_at: update}), Insert({self.at: loop}), Nest(self.inner, self.at))

    def __repr__(self) -> str:
        return (f'outer_loop({", ".join(map(str, self.unknowns))} around {self.inner} @ {self.at}, '
                f'updated @ {self.update_at})')


# ----------------------------------------------------------------- violation finals

class NotRelationalProblem(Violation):
    problem : Label
    error    = TypeError
    template = '{problem!r} is not a condition node stating relations and objectives'

class NothingDuplicated(Violation):
    error    = ValueError
    template = 'duplicate(): no copy named'

class NotEqualitiesAlone(Violation):
    node       : Label
    others     : tuple
    objectives : int
    error    = ValueError
    template = ('{node!r} states {others!r} and {objectives} objectives besides its equalities: '
                'Relax replaces a constraint of equalities alone by its penalty -- relax it '
                'before combining it into a problem')

class NothingRelaxed(Violation):
    error    = ValueError
    template = 'relax(): the node states no equality -- nothing is relaxed'

class NotAPair(Violation):
    pairs : tuple
    error    = TypeError
    template = '{pairs!r}: a pair is two places, the two sides of a relation `a = b`'

class NothingHeld(Violation):
    error    = ValueError
    template = 'hold(): nothing held'

class HoldsDriven(Violation):
    problem : Label
    error    = ValueError
    template = ('{problem!r} is driven: a relation added to it would change what its driver '
                'answers -- hold it before the problem is assigned')

class NotOnePerUnknown(Violation):
    unknowns : tuple
    updated  : tuple
    error    = ValueError
    template = ('outer_loop: unknowns {unknowns!r} and updates {updated!r} -- one update per '
                'unknown, and at least one')

class RelaxesDriven(Violation):
    problem : Label
    error    = ValueError
    template = ('{problem!r} is driven: its driver answers the condition as it stands -- '
                '`Undrive` it before relaxing or duplicating it')

class PairNotStated(Violation):
    pairs   : tuple
    sources : tuple
    error    = ValueError
    template = ('{pairs!r}: no relation of {sources!r} states it -- name pairs the condition '
                'states, either way round')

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
