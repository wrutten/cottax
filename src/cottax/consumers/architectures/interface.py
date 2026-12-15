'''
Interface for the architectures.

1. How a problem is placed: `ModelReading`, three questions, registered per condition class
2. How a group of cuts is closed: `Closing`, chosen
3. How a problem is linked to places it does not own: `Linking`, chosen
4. How relations are relaxed into an objective: `Relaxing`, chosen
5. How what a problem holds fixed is updated around it: `Updating`, chosen
6. How a problem's objectives become one: `Scalarising`, chosen
7. What a distributed preset reads of a condition: `ConditionReading`, chosen

```
ModelReading  not_implicit(graph, problem)      why it is not an implicit model: refusals, none if it is
              body(graph, problem)              the function nodes that are its own: boxed with it, never cut
              combines_as(condition)            the kind an architecture folds it as, or None
              join(condition, other)            the one condition stating both: what `Combine` folds by
Closing       __call__(cycle, group)            the op closing a group of cuts on a cycle
              bound_at(cycle, group)            the node name of the problem that op binds
Linking       __call__(owner, group)            the op giving `owner` a copy of each place in a group
              bound_at(owner, group)            the node name of the condition holding the copies
Relaxing      __call__(into, place, pairs,      the op minimising a penalty over the pairs in
                       sources)                 `into`, their relations taken off `sources`
              held(into, pairs)                 the op having `into` hold `a = b` (or `a = 0`) besides
Updating      __call__(inner, pairs)            the op iterating what `inner` holds fixed around it
Scalarising   __call__(problem, place)          the op folding the problem's objectives into one
ConditionReading objectives(condition)          the places a condition minimises
              relations(condition)              each relation, with the places it reads
```

A problem's `place` is the place its node name reads as, which the surface derives: where a
name minted after the problem goes.

A problem is asked by its node name in the graph handed; the answer is found by its
condition's class, driven or not.
'''

from abc import abstractmethod
from collections.abc import Iterable
from typing import Any

from ...core import AbstractConditionalNode, Condition, GraphOp, Label, Graph, Place, Violation
from .cut_rules import ToCut
from ...core.frozen import AbstractVar, Answer, Choice, Frozen

# ============================================================================ registered

class ModelReading(Answer):
    '''
    How a problem reads as a model:

    1. Whether it is an implicit model
    2. Its body, the function nodes that are its own
    3. How it combines with other problems, and how two are joined
    '''

    about = (Condition, AbstractConditionalNode)
    '''A condition node is answered by its condition's class; a node kind with no
    condition by its own.'''

    @abstractmethod
    def not_implicit[N: Label, V: Place](self, graph: Graph[N, V], problem: N
                                         ) -> Iterable[Violation]:
        '''Why the problem bound at `problem` is no implicit model in its language; nothing
        if it is.'''

    @abstractmethod
    def body[N: Label, V: Place](self, graph: Graph[N, V], problem: N) -> tuple[N, ...]:
        '''The function nodes that are its own, in binding order: what an architecture boxes
        with it, and never cuts inside.'''

    @abstractmethod
    def combines_as(self, condition: Any) -> type | None:
        '''The kind an architecture folds it as (`Combine`'s `kind`), or `None`: an
        architecture folds it into nothing.'''

    join = None
    '''`join(condition, other) -> Condition`: the one condition stating both, this side
    first -- what `Combine` folds by. `None` for a kind no fold joins.'''


# ============================================================================ chosen

class Closing[N: Label, V: Place](Frozen, Choice):
    '''
    How a group of cuts is closed: the op closing it, and the name of the problem that op
    binds. (i.e. conventionally a fixed point cut)

    Handed in as:

    MDF(GaussSeidel(), cx.closing, top), an architecture's second argument; or
    CloseFunctionalCycles(GaussSeidel(), cx.closing).
    '''

    @abstractmethod
    def __call__(self, cycle: tuple[N, ...], group: ToCut[N, V]) -> GraphOp[N, V]:
        '''The op closing `group`, cut on `cycle` (its members in binding order).'''

    @abstractmethod
    def bound_at(self, cycle: tuple[N, ...], group: ToCut[N, V]) -> N:
        '''Where that op binds the problem closing `group`.'''

    @abstractmethod
    def within(self, problem: N) -> 'Closing[N, V]':
        '''The closing for cuts made inside `problem` alone, its copies named after it, so a
        cut of the same place outside it takes another name; itself, where it names nothing
        per problem (a second cut of one place is then refused).'''


class Linking[N: Label, V: Place](Frozen, Choice):
    '''
    How a problem is linked to what it does not own: the op giving `owner` its own copy of
    each place in a group, read in place of the place by the readers the group names, and a
    condition stating each copy equal to its place, determining nothing. The preset hands the
    copies to `owner` and combines the condition into it, to be held or relaxed. (i.e.
    conventionally a stated cut, the copies named after `owner`)

    Handed in as:

    a distributed preset's `linking`, e.g. `cx.flat.co(parts, linking=cx.linking)`.
    '''

    @abstractmethod
    def __call__(self, owner: N, group: ToCut[N, V]) -> GraphOp[N, V]:
        '''The op linking `owner` to `group`: a copy per place, read by its readers.'''

    @abstractmethod
    def bound_at(self, owner: N, group: ToCut[N, V]) -> N:
        '''Where that op binds the condition stating the copies equal to their places.'''


class Relaxing[N: Label, V: Place](Frozen, Choice):
    '''
    How relations are relaxed: the op that has a problem minimise a penalty over pairs of
    places, built in the graph, in place of holding `a = b` for each. A driver's own penalty
    cannot do what an architecture asks of it: put the term in a problem other than the one
    holding the relation, or in several; expose its weights or multipliers to an outer loop.

    Handed in as:

    a distributed preset's `relaxing`, e.g. `cx.flat.co(parts, relaxing=Penalising(phi))`.
    '''

    parameters : AbstractVar[tuple[V, ...]]
    '''The places the penalty reads and holds fixed (a weight, the multipliers): what an
    outer problem determines around the problems minimising it (ALC's).'''

    @abstractmethod
    def __call__(self, node: N, into: N, place: V) -> GraphOp[N, V]:
        '''The op relaxing `node`, a constraint of equalities alone, in place: it minimises a
        penalty over them instead of holding them, the penalty named after `into` (its name
        read as the place `place`), the problem it is then combined into.'''

    @abstractmethod
    def duplicated(self, node: N, copies: tuple[N, ...],
                   pairs: tuple[tuple[V, V], ...] | None) -> GraphOp[N, V]:
        '''The op copying `node` to each of `copies`, determining nothing, each stating only
        the equalities of `pairs`, in their order, where given: one consistency relaxed in
        several problems.'''

    @abstractmethod
    def held(self, into: N, pairs: tuple[tuple[V, V | None], ...]) -> GraphOp[N, V]:
        '''The op having `into` hold `a = b` for each pair besides its own relations, `a = 0`
        where `b` is `None`: what a problem holds of what others minimise (CO's top).'''


class Updating[N: Label, V: Place](Frozen, Choice):
    '''
    How what the problems inside hold fixed is updated around them: the op making it the
    unknowns of a fixed point around `inner`, each iteration updating it from the answer.
    (i.e. conventionally ALC's method of multipliers, the update a body handed in)

    Handed in as:

    a distributed preset's `update`, e.g. `cx.flat.alc(parts, relaxing=..., update=
    MultiplierUpdating(multiplier_update, (V,), at))`.
    '''

    @abstractmethod
    def __call__(self, inner: N, pairs: tuple[tuple[V, V], ...]) -> GraphOp[N, V]:
        '''The op iterating around `inner`, the update reading `pairs`, each pair's two
        places in order.'''


class Scalarising[N: Label, V: Place](Frozen, Choice):
    '''
    How a problem's several objectives become one: the op folding them, in the graph, so a
    single-objective driver answers it.

    Handed in as:

    a distributed preset's `scalarising`, e.g. `cx.flat.atc(parts, ...,
    scalarising=WeightedScalarising(weighted_sum))`.
    '''

    @abstractmethod
    def __call__(self, problem: N, place: V) -> GraphOp[N, V]:
        '''The op folding `problem`'s objectives into one (its name read as the place
        `place`).'''


class ConditionReading[V: Place](Frozen, Choice):
    '''
    What a distributed preset reads of a condition, which only its language can say: what it
    minimises, and each relation with the places it reads. Asked of the parts and the top a
    preset builds; nothing registers it per condition class, since no architecture places a
    problem by it.

    Handed in as:

    a distributed preset's `reading`, bound by the surface: `cx.flat.co(parts, ...)`.
    '''

    @abstractmethod
    def objectives(self, condition: Condition) -> tuple[V, ...]:
        '''The places `condition` minimises or maximises, in its order; none for a condition
        stating no objective.'''

    @abstractmethod
    def relations(self, condition: Condition) -> tuple[tuple[Any, tuple[V, ...]], ...]:
        '''Each relation of `condition`, with the places it reads, in order.'''


__all__ = ['ModelReading', 'Closing', 'Linking', 'Relaxing', 'Updating', 'Scalarising',
           'ConditionReading']
