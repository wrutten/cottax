'''
`Combine`: several condition nodes folded into one, by the join their condition's kind
answers (`ModelReading.join`). An architecture's fold, and a study's by hand; not core's,
since what joins two conditions is said by the language that states them. Its inverses on a
requirement nested nowhere, by the pieces its kind takes it apart into (`ModelReading.atoms`):
`Split`, a node per piece; `Extract`, the pieces over some places taken to a node of their own.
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
from .interface_types import Atom
from .refusals import (
    CarriesAttributes, FoldsDriven, LeavesNothing, NodeTwice, NotAddable, NotOfKind,
    NotReadInside, NotSplittable, NothingExtracted, NothingToCombine, NothingToSplit,
    NestedInFold, ParentsDiffer, PlaceTwice, SplitsCarrying, SplitsDetermined, SplitsNested,
    SplitsNoCondition, Straddles,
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


# ---------------------------------------------------------------- the inverse: taken apart


def atoms_reading(node: object) -> ModelReading | None:
    '''The reading of `node`'s condition where it answers `atoms`; `None` otherwise.'''
    if not isinstance(node, ConditionalNode):
        return None
    reading = answer_for_class(ModelReading, type(node.condition), None)
    return reading if reading is not None and reading.atoms is not None else None


def check_taken_apart[N: Label](op: 'Split | Extract', g: Graph[N, Place]) -> Iterator[Violation]:
    '''The node is a bare condition node of a kind taken apart, determining nothing and no
    end of a nesting: no piece is decided a driver, an attribute, an unknown or a nesting.'''
    node = g[op.node]
    if not isinstance(node, ConditionalNode):
        yield SplitsNoCondition(op.node, type(node).__name__)
        return
    if atoms_reading(node) is None:
        yield NotSplittable(op.node, type(node.condition).__name__)
    if carried := (*(('a driver',) if node.driver is not None else ()),
                   *(k.__name__ for k in node.attributes)):
        yield SplitsCarrying(op.node, carried)
    if unknowns := owns_inside(node):
        yield SplitsDetermined(op.node, unknowns)
    if pairs := tuple((i, o) for i, o in g.within.items() if op.node in (i, o)):
        yield SplitsNested(op.node, pairs)


def _atoms(op: 'Split | Extract', graph: Graph) -> tuple | None:
    '''The node's pieces where it is taken apart at all; `None` where `check_taken_apart`
    refuses it.'''
    node = graph[op.node]
    if (reading := atoms_reading(node)) is None or owns_inside(node):
        return None
    return reading.atoms(node.condition)


def check_several_atoms(op: 'Split', graph: Graph) -> Iterator[Violation]:
    '''The node states more than one piece, each named where nothing is bound.'''
    if (atoms := _atoms(op, graph)) is None:
        return
    if len(atoms) < 2:
        yield NothingToSplit(op.node)
    for i in range(len(atoms)):
        if (name := Atom(i)(op.node)) in graph.definitions:
            yield NameTaken(name)


class Split[N: Label, V: Place](Composite[N, V]):
    '''
    A condition node taken apart into its pieces, each its own node at `^atom[<i>].<node>`,
    in the order its language gives them (`ModelReading.atoms`), the node gone. `Combine`
    folds them back as wanted; folding every one, in order, states what the node did. A
    problem is taken apart undetermined, `Undetermine` first and the pieces determined
    after, so no unknown changes owner; a node nested nowhere, so no nesting is decided.
    '''

    node : N

    checks_graph = (check_taken_apart, check_several_atoms)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        '''The node deleted, then each piece inserted at its name.'''
        atoms = _atoms(self, graph)
        return (Delete((self.node,)),
                Insert({Atom(i)(self.node): ConditionalNode(a) for i, a in enumerate(atoms)}))

    def __repr__(self) -> str:
        return f'split({self.node})'


def check_extract(op: 'Extract') -> Iterator[Violation]:
    '''Some place, none twice.'''
    if not op.places:
        yield NothingExtracted()
    if len(set(op.places)) != len(op.places):
        yield PlaceTwice(tuple(op.places))


def check_places_read[N: Label](op: 'Extract', graph: Graph[N, Place]) -> Iterator[Violation]:
    '''Every place is one the node reads inside, some place it reads inside is left, and no
    piece is over places on both sides.'''
    if (atoms := _atoms(op, graph)) is None:
        return
    inside, over = graph[op.node].reads_inside, set(op.places)
    if unread := tuple(p for p in op.places if p not in inside):
        yield NotReadInside(op.node, unread)
    elif set(inside) <= over:
        yield LeavesNothing(op.node)
    for a in atoms:
        if any(p in over for p in a.reads_inside) and not all(p in over for p in a.reads_inside):
            yield Straddles(op.node, repr(a), tuple(p for p in a.reads_inside if p in over),
                            tuple(p for p in a.reads_inside if p not in over))


def check_lands_free(op: 'Extract', graph: Graph) -> Iterator[Violation]:
    '''What is taken lands on a name nothing holds.'''
    if op.at in graph.definitions:
        yield NameTaken(op.at)


class Extract[N: Label, V: Place](Composite[N, V]):
    '''
    What a condition node states over `places` alone taken to a node of its own at `at`: the
    pieces `Split` would make (`ModelReading.atoms`) whose places read inside are all among
    `places`, joined in order; the rest, joined, stay at `node`, redefined in place. The
    `Combine` of those pieces, in one op. A piece over places on both sides is refused: `Split`
    the node and `Combine` its pieces instead. Determining nothing and nested nowhere, as
    `Split`.
    '''

    node   : N
    at     : N
    '''Where what is taken lands: a new name, appended.'''
    places : tuple[V, ...]
    '''What is taken is stated over these places alone, each one the node reads inside.'''

    checks = (check_extract,)
    checks_graph = (check_taken_apart, check_places_read, check_lands_free)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        '''The rest redefined at `node`, then what is taken inserted at `at`.'''
        join, over = atoms_reading(graph[self.node]).join, set(self.places)
        atoms = _atoms(self, graph)
        taken = tuple(a for a in atoms if any(p in over for p in a.reads_inside))
        left  = tuple(a for a in atoms if not any(p in over for p in a.reads_inside))
        return (Replace({self.node: ConditionalNode(reduce(join, left))}),
                Insert({self.at: ConditionalNode(reduce(join, taken))}))

    def __repr__(self) -> str:
        return f'extract({self.node} -> {self.at} over {", ".join(str(p) for p in self.places)})'
