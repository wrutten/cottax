'''
The plan's generic composite ops, each decided off the graph as it is when applied and made of
primitives (`primitive_ops.py`): renaming, cutting and uncutting, (node) attributes, and
contraction.
'''

import dataclasses
from collections.abc import Iterator

from ..maths.definition import Attribute, NodeDefinition
from ..frozen import AbstractClassVar, OrderedMap, Violation, name_of, converted, as_ordered_map
from ..maths.dependencies import Dependencies
from ..maths.graph import Box, Graph, NotBound
from ..maths.places import Label, Place, PlaceToPlace
from ..maths.valid import Valid
from .op import Composite, GraphOp
from .primitive_ops import Delete, Insert, Replace, Unnest


# ---------------------------------------------------------------- renaming

def check_renames_places_the_node_has(op: 'Rename', graph: Graph) -> Iterator[Violation]:
    '''A node only renames places it reads or owns.'''
    if op.node not in graph:
        yield NotBound(op.node)
        return
    node = graph[op.node]
    has  = set(node.reads) | set(node.owns)
    if missing := tuple(old for old, _ in op.onto if old not in has):
        yield NotRenamed(op.node, missing)


class Rename[N: Label, V: Place](Composite[N, V]):
    """One node's places renamed by a mapping."""
    node : N
    onto : tuple[tuple[V, V], ...]
    """Old place -> the place to use instead. Pairs, since an op is a record and hashes."""
    checks_graph = (check_renames_places_the_node_has,)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        return (Replace({self.node: graph[self.node].relabel(dict(self.onto))}),)
    def __repr__(self) -> str:
        return (f'rename({self.node}: '
                + ', '.join(f'{o}->{n}' for o, n in self.onto) + ')')
# ---------------------------------------------------------------- Cutting
def check_readers(op: 'Cut') -> Iterator[Violation]:
    '''A cut has readers; with none, nothing would read the copy.'''
    if not op.readers:
        yield NoReaders(op.var, op.copy)

def check_cuts_a_produced_place(op: 'Cut', graph: Graph) -> Iterator[Violation]:
    '''`var` is produced: a bare cut of a boundary input leaves the copy and the input two
    unknowns with nothing tying them, and a closure has no loop to close. A stated cut ties
    them by its condition, so it does not ask this (`relational.StatedCut`).'''
    if op.var not in Dependencies.of(graph).owner:
        yield NotProduced(op.var)


def check_copy_unused(op: 'Cut', graph: Graph) -> Iterator[Violation]:
    '''The copy is not in use: a second cut would add readers to the first copy.'''
    if op.copy in Dependencies.of(graph).owner or op.copy in graph.readers:
        yield AlreadyCut(op.var, op.copy)

def check_readers_read_var(op: 'Cut', graph: Graph) -> Iterator[Violation]:
    '''Every reader reads `var`. Renaming on the producer would move the output instead.'''
    for r in op.readers:
        if r not in graph:
            yield NotBound(r)
    if off := tuple(r for r in op.readers if r in graph and op.var not in graph[r].reads):
        yield DoesNotRead(op.var, off)

class Cut[N: Label, V: Place](Composite[N, V]):
    '''Make `readers` read a copy of `var`. The producer and every other reader are
    untouched.'''

    var     : V
    readers : tuple[N, ...]
    copy_of : PlaceToPlace[V]
    needs        = Valid            # its checks read who produces `var`
    checks       = (check_readers,)
    checks_graph = (check_cuts_a_produced_place, check_copy_unused, check_readers_read_var)

    @property
    def copy(self) -> V:
        '''The boundary variable `readers` end up reading.'''
        return self.copy_of(self.var)
    
    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        return (Replace({r: graph[r].relabel({self.var: self.copy}) for r in self.readers}),)

    def __repr__(self) -> str:
        return f'cut({self.var}->{self.copy})'


def check_copy_unowned(op: 'Uncut', graph: Graph) -> Iterator[Violation]:
    '''Nothing owns the copy: what determines it would be left determining a place nothing
    reads.'''
    if (owner := Dependencies.of(graph).owner.get(op.copy)) is not None:
        yield CopyOwned(op.var, op.copy, owner)


def check_copy_read_alone(op: 'Uncut', graph: Graph) -> Iterator[Violation]:
    '''Something reads the copy, and nothing reads it beside `var`: a node reading both (a
    condition stating the cut) would be left relating `var` to itself.'''
    readers = graph.readers.get(op.copy, ())
    if not readers:
        yield NotCut(op.var, op.copy)
    elif both := tuple(r for r in readers if op.var in graph[r].reads):
        yield ReadsBoth(op.var, op.copy, both)


class Uncut[N: Label, V: Place](Composite[N, V]):
    '''The inverse of `Cut`: every reader of the copy of `var` reads `var` again, and the copy
    is gone. Refused while anything owns the copy (a closure, or an owner given it: delete
    the one, `Undetermine` the other first), or reads it beside `var` (a condition stating
    the cut: removed with the cuts by its language's inverse).'''

    var     : V
    copy_of : PlaceToPlace[V]
    needs        = Valid            # its checks read who owns the copy
    checks_graph = (check_copy_unowned, check_copy_read_alone)

    @property
    def copy(self) -> V:
        '''The place the readers read now, and read `var` in place of after.'''
        return self.copy_of(self.var)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        return (Replace({r: graph[r].relabel({self.copy: self.var})
                         for r in graph.readers[self.copy]}),)

    def __repr__(self) -> str:
        return f'uncut({self.copy}->{self.var})'

# ---------------------------------------------------------------- Attributes

def check_sets_something(op: 'SetAttribute') -> Iterator[Violation]:
    if not op.values:
        yield NoAttributeNamed()

def check_settable(op: 'SetAttribute', graph: Graph) -> Iterator[Violation]:
    """No node carries one under that key already."""
    for node_name in op.values:
        if node_name not in graph:
            yield NotBound(node_name)
        elif op.kind in graph[node_name].attributes:
            yield AttributeAlreadySet(node_name, op.kind.__name__)


class SetAttribute[N: Label, V: Place](Composite[N, V]):
    """Set attribute kind for a set of nodes to some values."""

    kind   : AbstractClassVar[Attribute]
    values : OrderedMap[N, object]          = converted(as_ordered_map)
    checks = (check_sets_something,)
    checks_graph = (check_settable,)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        return (Replace(OrderedMap(
            (name, dataclasses.replace(node := graph[name], attributes=node.attributes | {self.kind: value}))
            for name, value in self.values.items())),)
    
    def __repr__(self) -> str:
        return (f'{type(self).__name__.lower()}('
                + ', '.join(f'{n} <- {name_of(v)}' for n, v in self.values.items()) + ')')


def check_removes_something(op: 'RemoveAttribute') -> Iterator[Violation]:
    if not op.nodes:
        yield NoAttributeNamed()


def check_removable(op: 'RemoveAttribute', graph: Graph) -> Iterator[Violation]:
    """Each node carries one to take off."""
    for name in op.nodes:
        if name not in graph:
            yield NotBound(name)
        elif op.kind not in graph[name].attributes:
            yield AttributeNotSet(name, op.kind.__name__)

class RemoveAttribute[N: Label, V: Place](Composite[N, V]):
    """The inverse of `SetAttribute`."""

    kind  : AbstractClassVar[Attribute]
    nodes : tuple[N, ...]

    checks = (check_removes_something,)
    checks_graph = (check_removable,)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        return (Replace(OrderedMap(
            (name, dataclasses.replace(node := graph[name], attributes=OrderedMap(
                (k, a) for k, a in node.attributes.items() if k is not self.kind)))
            for name in self.nodes)),)

    def __repr__(self) -> str:
        return f'{type(self).__name__.lower()}({", ".join(map(str, self.nodes))})'

# ---------------------------------------------------------------- contraction

class Contract[N: Label, V: Place](Composite[N, V]):
    '''
    Blocks contracted into boxes, as a step of a plan: `Graph.contracted` as an edit.
    '''
    blocks : OrderedMap[N, tuple[N, ...]] = converted(as_ordered_map)
    box    : Box[N, V]

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        '''Every pair touching a member unnested, the members not boxed deleted, then each box
        replaced where its name is bound and inserted where it is new.'''
        boxes   = graph.boxed(self.blocks, self.box)
        members = {m for order, _ in boxes.values() for m in order}
        gone    = tuple(m for m in graph.nodes if m in members and m not in boxes)
        kept    = OrderedMap((n, b) for n, (_, b) in boxes.items() if n in graph)
        new     = OrderedMap((n, b) for n, (_, b) in boxes.items() if n not in graph)
        return (*(Unnest(i) for i, o in graph.within.items() if i in members or o in members),
                *((Delete(gone),) if gone else ()), *((Replace(kept),) if kept else ()),
                *((Insert(new),) if new else ()))

    def __repr__(self) -> str:
        return 'contract(' + '; '.join(f'{n} <- {", ".join(map(str, ms))}'
                                       for n, ms in self.blocks.items()) + ')'


# ----------------------------------------------------------------- violation finals

class NoAttributeNamed(Violation):
    error    = ValueError
    template = 'names no node, so there is no attribute to set or take off'

class AttributeAlreadySet(Violation):
    node      : Label
    attribute : str
    error    = TypeError
    template = ('{node!r} already carries a {attribute} -- replacing one with another in silence '
                'is not an edit; take it off first')

class AttributeNotSet(Violation):
    node      : Label
    attribute : str
    error    = TypeError
    template = '{node!r} carries no {attribute}, so there is nothing to take off'

class NoReaders(Violation):
    var  : Place
    copy : Place
    error    = ValueError
    template = 'cut({var}): no readers, so {copy!r} would be a name nothing reads'

class NotRenamed(Violation):
    node   : Label
    places : tuple[Place, ...]
    error    = KeyError
    template = '{node!r} neither reads nor owns {places!r}'

class NotProduced(Violation):
    var : Place
    error    = KeyError
    template = '{var!r} is not computed here, so there is nothing to cut'

class DoesNotRead(Violation):
    var   : Place
    nodes : tuple[Label, ...]
    error    = ValueError
    template = ('cut({var}): {nodes} do not read {var!r}, so there is no read to move onto the '
                'copy -- a cut\'s readers read the variable, and its producer stays as it is')

class CopyOwned(Violation):
    var   : Place
    copy  : Place
    owner : Label
    error    = ValueError
    template = ('uncut({var}): {owner!r} owns {copy!r}, and an uncut copy is read by nothing '
                '-- delete the closure owning it, or `Undetermine` its owner, first')

class NotCut(Violation):
    var  : Place
    copy : Place
    error    = KeyError
    template = 'uncut({var}): nothing reads {copy!r}, so there is no cut to undo'

class ReadsBoth(Violation):
    var   : Place
    copy  : Place
    nodes : tuple[Label, ...]
    error    = ValueError
    template = ('uncut({var}): {nodes} read both {var!r} and its copy {copy!r} -- a condition '
                'stating the cut is removed with it, by its language\'s inverse of the closed or '
                'stated cut')

class AlreadyCut(Violation):
    var  : Place
    copy : Place
    error    = ValueError
    template = ('{var!r} is already cut: its copy {copy} exists. A variable is cut at '
                'most once -- two cuts would assume two values for one place. Cut with '
                'more readers at once to share a copy')
