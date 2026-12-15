'''
What a distributed architecture links, as groups of cuts: for each problem, the places it is
given a copy of and the readers that read the copy. Each group is handed to a `Linking`
with the problem that owns the copies.

A part is given as its members: the node names of the problem and of every node it holds
(its functions, its requirements). What a member owns, the part produces.

```
targets(graph, members)            what the part produces and a node outside it reads:
                                   copies the top owns (CO, ATC)
reads_of(graph, members, places)   which of `places` the part reads: the part's own copies
                                   of the remainder's unknowns (CO, ATC)
not_produced(graph, members,       what the part reads that `among` (the other parts)
             among)                produce: its own copy of every linking place it reads (ALC)
```
'''

from collections.abc import Iterable

from ...core import Dependencies, Graph, Label, Place
from .cut_rules import ToCut


def _produced[N: Label, V: Place](graph: Graph[N, V], members: frozenset[N]) -> tuple[V, ...]:
    owner = Dependencies.of(graph).owner
    return tuple(v for v, n in owner.items() if n in members)


def _read_by[N: Label, V: Place](graph: Graph[N, V], var: V, members: frozenset[N],
                                 inside: bool) -> tuple[N, ...]:
    return tuple(n for n in graph.readers.get(var, ()) if (n in members) == inside)


def targets[N: Label, V: Place](graph: Graph[N, V], members: Iterable[N]) -> ToCut[N, V]:
    '''Each place a member owns that a node outside the part reads, with those readers:
    they read the top's target in place of the part's response.'''
    inside = frozenset(members)
    return {v: out for v in _produced(graph, inside)
            if (out := _read_by(graph, v, inside, inside=False))}


def reads_of[N: Label, V: Place](graph: Graph[N, V], members: Iterable[N],
                                 places: Iterable[V]) -> ToCut[N, V]:
    '''Each of `places` a member reads, with the members reading it: they read the part's
    own copy.'''
    inside = frozenset(members)
    return {v: read for v in places if (read := _read_by(graph, v, inside, inside=True))}


def not_produced[N: Label, V: Place](graph: Graph[N, V], members: Iterable[N],
                                     among: Iterable[N]) -> ToCut[N, V]:
    '''Each place a member reads that a node of `among` -- the other parts' members -- owns,
    with the members reading it, in the order the graph first reads them: the part's own
    copy of each linking place it reads. A free input, owned by no node, is no linking place,
    nor is the output of a model no part holds, run before the parts: it is read as it
    stands.'''
    inside, owner, linking = frozenset(members), Dependencies.of(graph).owner, frozenset(among)
    return {v: read for v in graph.readers if v in owner and owner[v] not in inside
            and owner[v] in linking if (read := _read_by(graph, v, inside, inside=True))}


__all__ = ['targets', 'reads_of', 'not_produced']
