'''
`Combine`: several condition nodes folded into one, by the join their condition's kind
answers (`ModelReading.join`). An architecture's fold, and a study's by hand; not core's,
since what joins two conditions is said by the language that states them. `Split`, its
inverse on a requirement nested nowhere: what it states over some places taken to a node of
its own, by the kind's split (`ModelReading.split`).
'''

from collections.abc import Collection, Iterator
from functools import reduce

from ...core import (
    Composite, ConditionalNode, Delete, GraphOp, Insert, Label, Graph, Place, Replace, Violation,
    drivers_in, owns_inside,
)
from ...core.plan.primitive_ops import Nest, Unnest
from ...core.frozen import answer_for_class
from ...core.maths.graph import NameTaken
from .interface import ModelReading
from .refusals import (
    CarriesAttributes, FoldsDriven, LeavesNothing, NodeTwice, NotAddable, NotOfKind,
    NotReadInside, NotSplittable, NothingSplit, NothingToCombine, NestedInFold, ParentsDiffer,
    PlaceTwice, SplitsCarrying, SplitsDetermined, SplitsNested, SplitsOtherKind,
)


def join_of(kind: type):
    '''The join `kind`'s `ModelReading` answers, `None` for a kind folded into nothing or
    answered by none.'''
    reading = answer_for_class(ModelReading, kind, None)
    return None if reading is None else reading.join


def check_nodes(op: 'Combine') -> Iterator[Violation]:
    '''At least two nodes, none twice, of a kind that joins.'''
    if len(op.nodes) < 2:
        yield NothingToCombine()
    if len(set(op.nodes)) != len(op.nodes):
        yield NodeTwice(tuple(op.nodes))
    if join_of(op.kind) is None:
        yield NotAddable(op.kind.__name__)


def check_folds_one_kind(op: 'Combine', graph: Graph) -> Iterator[Violation]:
    '''Every folded node is a condition node whose condition is of the declared kind, so the
    kind's join folds them.'''
    off = tuple(n for n in op.nodes
                if not isinstance(graph[n], ConditionalNode) or not isinstance(graph[n].condition, op.kind))
    if off:
        found = dict.fromkeys(type(graph[n].condition if isinstance(graph[n], ConditionalNode)
                                   else graph[n]).__name__ for n in off)
        yield NotOfKind(off, op.kind.__name__, ', '.join(found))


def check_folds_no_attributes(op: 'Combine', graph: Graph) -> Iterator[Violation]:
    '''No folded node carries an attribute: what two nodes carry has no join.'''
    for name in op.nodes:
        if name in graph.definitions and (carried := graph[name].attributes):
            yield CarriesAttributes(name, tuple(k.__name__ for k in carried))


def check_folds_undriven(op: 'Combine', graph: Graph) -> Iterator[Violation]:
    '''No folded node carries a driver: which algorithm answers a join is not read off the
    two, so a fold is of conditions, driven after.'''
    if driven := tuple(n for n in op.nodes if n in drivers_in(graph)):
        yield FoldsDriven(driven)


def check_lands_on_its_own(op: 'Combine', graph: Graph) -> Iterator[Violation]:
    '''The fold lands on a node it folds, or on a name nothing holds.'''
    if op.at not in op.nodes and op.at in graph.definitions:
        yield NameTaken(op.at)


def check_fold_keeps_nesting_whole[N: Label](op: 'Combine', g: Graph[N, Place]
                                            ) -> Iterator[Violation]:
    '''No nesting has both ends among the folded nodes: the fold would answer a problem
    inside its own iteration, and the nesting would be lost -- `Unnest` it first.'''
    if broken := [(i, o) for i, o in g.within.items() if i in op.nodes and o in op.nodes]:
        yield NestedInFold(tuple(i for i, _ in broken), tuple(o for _, o in broken))


def check_parents_alike[N: Label](op: 'Combine', g: Graph[N, Place]) -> Iterator[Violation]:
    '''The folded nodes are nested in nothing, or all in one parent: the fold takes their
    place there. One parent for some and not the others would nest the others in it, a
    decision of its own. A nesting among the folded nodes is `check_fold_keeps_nesting_whole`'s.'''
    parents = tuple(g.within.get(n) for n in op.nodes)
    if any(p in op.nodes for p in parents):
        return
    if len(set(parents)) > 1:
        yield ParentsDiffer(tuple(op.nodes), parents)


class Combine[N: Label, V: Place](Composite[N, V]):
    '''
    Fold several condition nodes into one by their kind's join: the others are removed and
    then the fold is defined at `at` (`Delete`, then `Replace` or `Insert`). Whether the fold fits the graph depends on
    the join, so that is checked on the result.
    '''

    at : N
    '''Where the fold lands: one of `nodes` (redefined in place) or a new name.'''

    nodes : tuple[N, ...]

    kind : type
    '''The condition class whose join folds the nodes; each node's condition must be one.
    The op's intent, so a field: a replay against a changed model refuses rather than
    folding what it finds.'''

    checks = (check_nodes,)
    checks_graph = (check_folds_one_kind, check_folds_no_attributes, check_folds_undriven,
                    check_lands_on_its_own, check_fold_keeps_nesting_whole, check_parents_alike)

    def definition(self, graph: Graph[N, V]) -> ConditionalNode[V]:
        '''The node holding the join of the folded conditions, in the order given.'''
        join = join_of(self.kind)
        return ConditionalNode(reduce(join, (graph[n].condition for n in self.nodes)))

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        '''The folded nodes but `at` deleted, their pairs with both ends among them gone too;
        then the fold, read off `graph` before, replaced at `at`, or inserted where `at` is new.
        What was nested in a node folded away is nested in `at`; the parent all the folded
        nodes share (`check_parents_alike`) holds `at`.'''
        fold = self.definition(graph)
        placed = (Replace({self.at: fold}) if self.at in graph
                  else Insert({self.at: fold}))
        gone = tuple(n for n in self.nodes if n != self.at)
        children = tuple(i for i, o in graph.within.items() if o in gone)
        parent = () if self.at in graph else tuple(graph.within[n] for n in gone[:1] if n in graph.within)
        return (*(Unnest(n) for n in (*children, *(n for n in gone if n in graph.within))),
                Delete(gone), placed,
                *(Nest(i, self.at) for i in children), *(Nest(self.at, p) for p in parent))

    def __repr__(self) -> str:
        return f'combine({self.at} <- {", ".join(str(n) for n in self.nodes)})'


# ---------------------------------------------------------------- the inverse: a split


def split_of(kind: type):
    '''The split `kind`'s `ModelReading` answers, `None` for a kind no split takes apart or
    answered by none.'''
    reading = answer_for_class(ModelReading, kind, None)
    return None if reading is None else reading.split


def check_split(op: 'Split') -> Iterator[Violation]:
    '''Some place, none twice, of a kind that splits.'''
    if not op.places:
        yield NothingSplit()
    if len(set(op.places)) != len(op.places):
        yield PlaceTwice(tuple(op.places))
    if split_of(op.kind) is None:
        yield NotSplittable(op.kind.__name__)


def _split[N: Label](op: 'Split', graph: Graph[N, Place]) -> ConditionalNode | None:
    '''The node split, where it is a condition node of the declared kind.'''
    node = graph[op.node]
    return node if isinstance(node, ConditionalNode) and isinstance(node.condition, op.kind) else None


def check_splits_its_kind(op: 'Split', graph: Graph) -> Iterator[Violation]:
    '''The node is a condition node whose condition is of the declared kind, so the kind's
    split takes it apart.'''
    if _split(op, graph) is None:
        node = graph[op.node]
        found = node.condition if isinstance(node, ConditionalNode) else node
        yield SplitsOtherKind(op.node, op.kind.__name__, type(found).__name__)


def check_splits_bare(op: 'Split', graph: Graph) -> Iterator[Violation]:
    '''The node carries no driver and no attribute: which side would carry it is not read
    off the node.'''
    if (node := _split(op, graph)) is None:
        return
    carried = (*(('a driver',) if node.driver is not None else ()),
               *(k.__name__ for k in node.attributes))
    if carried:
        yield SplitsCarrying(op.node, carried)


def check_splits_undetermined(op: 'Split', graph: Graph) -> Iterator[Violation]:
    '''The node determines nothing: a split moves relations and objectives, never an
    unknown.'''
    if (node := _split(op, graph)) is not None and (unknowns := owns_inside(node)):
        yield SplitsDetermined(op.node, unknowns)


def check_splits_unnested[N: Label](op: 'Split', g: Graph[N, Place]) -> Iterator[Violation]:
    '''The node is no end of a nesting: a split decides none.'''
    if pairs := tuple((i, o) for i, o in g.within.items() if op.node in (i, o)):
        yield SplitsNested(op.node, pairs)


def check_split_places_read(op: 'Split', graph: Graph) -> Iterator[Violation]:
    '''Every place is one the node reads inside, and some place it reads inside is left.'''
    if (node := _split(op, graph)) is None:
        return
    if unread := tuple(p for p in op.places if p not in node.reads_inside):
        yield NotReadInside(op.node, unread)
    elif set(node.reads_inside) <= set(op.places):
        yield LeavesNothing(op.node)


def check_lands_free(op: 'Split', graph: Graph) -> Iterator[Violation]:
    '''What is taken lands on a name nothing holds.'''
    if op.at in graph.definitions:
        yield NameTaken(op.at)


class Split[N: Label, V: Place](Composite[N, V]):
    '''
    Take what a requirement nested nowhere states over `places` to a node of its own at `at`,
    by its kind's split: every relation and objective over those places alone, the rest
    staying at `node`, redefined in place (`Replace`, then `Insert`). The inverse of
    `Combine(node, (node, at), kind)`. A relation over places on both sides is the kind's
    refusal. A problem is split undetermined, `Undetermine` first and each side determined
    after, so no unknown changes owner.
    '''

    node   : N
    at     : N
    '''Where what is taken lands: a new name, appended.'''
    places : tuple[V, ...]
    '''What is taken is stated over these places alone, each one the node reads inside.'''
    kind   : type
    '''The condition class whose split takes the node apart; its condition must be one. The
    op's intent, so a field, as `Combine`'s.'''

    checks = (check_split,)
    checks_graph = (check_splits_its_kind, check_splits_bare, check_splits_undetermined,
                    check_splits_unnested, check_split_places_read, check_lands_free)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        '''The rest redefined at `node`, then what is taken inserted at `at`.'''
        taken, left = split_of(self.kind)(graph[self.node].condition, self.places)
        return (Replace({self.node: ConditionalNode(left)}), Insert({self.at: ConditionalNode(taken)}))

    def __repr__(self) -> str:
        return f'split({self.node} -> {self.at} over {", ".join(str(p) for p in self.places)})'
