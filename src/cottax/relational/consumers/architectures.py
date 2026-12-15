'''Registers how an architecture places a relational condition (`ModelReading`), with why one
is no implicit model; offers its closing, `FixedPointClosing`, each group of cuts closed by a
`FixedPointCut`; its linking, `LocalLinking`, each group linked by a `StatedCut` to copies
named after their owner; its relaxing, `Penalising`, a penalty body handed in and built by `Relax`;
its updating, `MultiplierUpdating`, an update body handed in and built by `OuterLoop`; its
scalarising, `WeightedScalarising`, a fold body handed in and built by `Scalarise`; and its
reading, `RelationalReading`, what a preset reads of a relational condition.'''

from ...core import Copy, Cut, FunctionalNode, Label, Local, Place, PlaceToPlace, Violation, Dependencies
from ...consumers.architectures.interface_types import ToCut
from ...core.frozen import answers, choice, converted
from ...core.realisation import Implementation
from ...consumers.architectures.interface import (
    Closing, ConditionReading, Linking, ModelReading, Relaxing, Scalarising, Updating,
)
from ...consumers.architectures.interface_types import At
from ..classification import is_equalities
from ..mints import Discrepancy, Updated, Weighted, Weights
from ..relational_condition import RelationalCondition
from ..rewrites import Duplicate, FixedPointCut, Hold, OuterLoop, Relax, Scalarise, StatedCut


@answers(RelationalCondition)
class RelationalModel(ModelReading):
    '''An implicit model where it states equalities alone, each condition written by a
    function node and every unknown read by one of them; its body those functions, a closed
    cut beside them changing nothing, the copy converging to what it copies; folded by its
    join.'''

    def not_implicit(self, graph, problem):
        node, owners = graph[problem], Dependencies.of(graph).owner
        if not is_equalities(node.condition):
            return (NotEqualities(str(problem)),)
        if off := tuple(c for c in node.reads_inside
                        if c not in owners or not isinstance(graph[owners[c]], FunctionalNode)):
            return (ConditionOffBody(str(problem), tuple(map(str, off))),)
        read = {v for b in self.body(graph, problem) for v in graph[b].reads}
        if unread := tuple(u for u in node.owns_inside if u not in read):
            return (UnknownUnread(str(problem), tuple(map(str, unread))),)
        return ()

    def body(self, graph, problem):
        owners = Dependencies.of(graph).owner
        return tuple(dict.fromkeys(owners[c] for c in graph[problem].reads_inside if c in owners))

    def combines_as(self, condition):
        return RelationalCondition

    def join(self, condition, other):
        return condition.join(other)


@choice(Closing)
class FixedPointClosing[N: Label, V: Place](Closing[N, V]):
    '''One group closed as one problem: a copy per variable, named by `copies`, and
    the closure bound where `at` says.'''

    copies : PlaceToPlace[V]
    at     : At[N, V]

    def __call__(self, cycle: tuple[N, ...], group: ToCut[N, V]) -> FixedPointCut[N, V]:
        return FixedPointCut(tuple(Cut(var, readers, self.copies) for var, readers in group.items()),
                             self.at(cycle, group))

    def bound_at(self, cycle: tuple[N, ...], group: ToCut[N, V]) -> N:
        return self.at(cycle, group)

    def within(self, problem: N) -> 'FixedPointClosing[N, V]':
        if not isinstance(self.copies, Copy):
            return self
        return FixedPointClosing(Copy(problem), self.at)

    def __repr__(self) -> str:
        return f'closing({self.copies!r}, {self.at!r})'


@choice(Linking)
class LocalLinking[N: Label, V: Place](Linking[N, V]):
    '''Each group linked as one `StatedCut`: the owner's copy of a place is `^local[<owner>].<place>`,
    and the condition stating the copies is bound at `^local[<owner>].<owner>`, so two owners'
    copies of one place, and their links, never share a name.'''

    def __call__(self, owner: N, group: ToCut[N, V]) -> StatedCut[N, V]:
        return StatedCut(tuple(Cut(var, readers, Local(owner)) for var, readers in group.items()),
                       self.bound_at(owner, group))

    def bound_at(self, owner: N, group: ToCut[N, V]) -> N:
        return Local(owner)(owner)

    def __repr__(self) -> str:
        return 'local_linking()'


@choice(Relaxing)
class Penalising[N: Label, V: Place](Relaxing[N, V]):
    '''φ handed in as a body, `phi(*parameters, *pairs)`: a jax function of the parameters
    (places the problem holds fixed: a weight, the multipliers), then each pair's two places
    in order, giving one value. Built by `Relax` at `^discrepancy.<into>`, owning
    `^discrepancy.<into's place>`; a consistency relaxed in several problems is copied by
    `Duplicate`.'''

    phi        : object
    parameters : tuple[V, ...] = converted(tuple, default=())

    def __call__(self, node: N, into: N, place: V) -> Relax[N, V]:
        return Relax(node, Discrepancy()(into), Discrepancy()(place), self.parameters,
                     {Implementation: self.phi})

    def duplicated(self, node: N, copies: tuple[N, ...],
                   pairs: tuple[tuple[V, V], ...] | None) -> Duplicate[N, V]:
        return Duplicate(node, copies, None if pairs is None else tuple(pairs))

    def held(self, into: N, pairs: tuple[tuple[V, V | None], ...]) -> Hold[N, V]:
        return Hold(into, tuple(pairs))

    def __repr__(self) -> str:
        return f'penalising({getattr(self.phi, "__name__", self.phi)!r})'


@choice(Updating)
class MultiplierUpdating[N: Label, V: Place](Updating[N, V]):
    '''The update handed in as a body, `update(*parameters, *unknowns, *pairs)`, returning each
    unknown's next estimate in order (one unknown: the whole return value). The unknowns,
    places φ reads as fixed until now, become the unknowns of a fixed point at `at` holding
    `u = ^updated.u` for each, the update bound at `^updated.<at>`; `parameters` it reads and
    leaves fixed. ALC's multipliers, and whatever else the update carries: Tosserams et al.'s
    (2008) penalty weights (Eq. 25) and the last inconsistencies their update compares
    against. Built by `OuterLoop`.'''

    update     : object
    unknowns   : tuple[V, ...] = converted(tuple)
    at         : N
    parameters : tuple[V, ...] = converted(tuple, default=())

    def __call__(self, inner: N, pairs: tuple[tuple[V, V], ...]) -> OuterLoop[N, V]:
        return OuterLoop(inner, self.at, self.unknowns, tuple(map(Updated(), self.unknowns)),
                         (*self.parameters, *self.unknowns, *(v for p in pairs for v in p)),
                         Updated()(self.at), {Implementation: self.update})

    def __repr__(self) -> str:
        return f'multiplier_updating({getattr(self.update, "__name__", self.update)!r})'


@choice(Scalarising)
class WeightedScalarising[N: Label, V: Place](Scalarising[N, V]):
    '''The fold handed in as a body, `body(weights, *objectives)`, reading the weights at
    `^weights.<the problem's place>`, where a weighted driver reads its own. Built by
    `Scalarise` at `^weighted.<the problem>`.'''

    body : object

    def __call__(self, problem: N, place: V) -> Scalarise[N, V]:
        return Scalarise(problem, Weighted()(problem), Weights()(place), Weighted()(place),
                         {Implementation: self.body})

    def __repr__(self) -> str:
        return f'weighted_scalarising({getattr(self.body, "__name__", self.body)!r})'


@choice(ConditionReading)
class RelationalReading[V: Place](ConditionReading[V]):
    '''A relational condition's objectives and relations; nothing of any other condition.'''

    def objectives(self, condition) -> tuple[V, ...]:
        if not isinstance(condition, RelationalCondition):
            return ()
        return tuple(o.place for o in condition.objectives)

    def relations(self, condition) -> tuple:
        if not isinstance(condition, RelationalCondition):
            return ()
        return tuple((r, r.terms) for r in condition.relations)

    def __repr__(self) -> str:
        return 'relational_reading()'


class NotEqualities(Violation):
    problem : str
    error    = ValueError
    template = ('{problem} is not an implicit model: it states an objective or an inequality, '
                'so it is a design and not a model -- name it as the top, or leave it out')


class ConditionOffBody(Violation):
    problem    : str
    conditions : tuple
    error    = ValueError
    template = ('{problem} is not an implicit model: {conditions!r} not owned by a function '
                'node -- a loop closed through another problem is one solve written as '
                'several; `Combine` them first')


class UnknownUnread(Violation):
    problem  : str
    unknowns : tuple
    error    = ValueError
    template = ('{problem} is not an implicit model: its body does not read {unknowns!r} '
                '-- a residual computed through a chain is not a discipline; make the '
                'chain its body')
