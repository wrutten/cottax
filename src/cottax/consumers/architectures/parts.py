'''
The parts of a distributed architecture, as the user lists them (plan R11): each a problem
over the models it lists, owning the unknowns it lists and built from the conditions it
lists. The top is what no part claims (R12). Parts are unnested; their conditions may own
unknowns already (R37).

```
Part(name, models, unknowns, conditions,   one part, as listed; `name` the node its problem is built at,
     inside)                               `inside` what places its own coupled models (R16)
Parts(parts)                               the Boxes folding each part with its listed models
own_unknowns(part, parts)                  what the part takes: an unknown listed by two parts is
                                           a linking variable and stays with the top (R24)
remainder(graph, parts, top)               what no part claims, as a Part named after the top
moved_to_first(graph, parts, top)          the remainder's unknowns given to the first part (R21)
folds(graph, part, unknowns)               the listed conditions its problem is combined from
built(graph, parts, top)                   stage 1: the ops building every part, the top giving
                                           up what the parts take
members(graph, part)                       the part's nodes in `graph`: what `links` groups by
copies(graph, parts, top, linked)          on the built graph, what each part's link cut will
                                           copy for it ('local': CO, ATC; 'reader': ALC)
others(graph, parts, part)                 the other parts' members: what a 'reader' part links to
outside_part(graph, parts, top)            the models no part needs to hold (no master): off
                                           every cycle, run before the parts or after them
check_parts(graph, parts, top, ...)        every refusal of a partition, R38 last
```

What only the language can answer is handed in by the preset, not asked of `ModelReading`
(R32): whether a condition states an objective (R39, CO's), and a condition's relations
with the places each reads (`LocalInTop`).
'''

from collections.abc import Callable, Iterable, Iterator
from typing import Any, Literal

from ...core import (
    AbstractConditionalNode, ConditionalNode, Delete, Dependencies, FunctionalNode, Graph,
    GraphOp, Insert, Label, Place, SetOwnsInside, Violation, enclosers, in_turn, owns_inside,
)
from ...core.frozen import Frozen, converted
from ...core.maths.executable import Constant, OutsideCycle, check_all_conditions_on_cycle
from .architectures import (
    Boxes, Monolithic, body_of_problem, combines_as, first_member, not_implicit,
)
from .combine import Combine
from .links import not_produced, reads_of
from .refusals import (
    ClaimedTwice, ListedAsWrongKind, LocalInTop, NotCombinable, NotInGraph, PartHasObjective,
    PartNameTaken, PartNested, PartOffCycle, PartOwnsNothing, PartReadsOutside,
    PartStatesNothing, RemainderNotEmpty, TopClaimed, TopNotAProblem, TopUnbound,
    UnknownOwnedElsewhere,
)

Linked = Literal['local', 'reader'] | None
'''What a part's link cut copies for it: `'local'` the top's unknowns it reads (CO, ATC),
`'reader'` every place it reads and does not produce (ALC), `None` nothing (ASO).'''


class Part[N: Label, V: Place](Frozen):
    '''One part of a partition, as the user lists it.'''

    name       : N
    '''The node its problem is built at: new, or one of its conditions.'''
    models     : tuple[N, ...] = converted(tuple)
    '''The function nodes it holds, listed, not inferred: its body.'''
    unknowns   : tuple[V, ...] = converted(tuple, default=())
    '''What its problem owns inside, taken from the top or owned by its conditions already.'''
    conditions : tuple[N, ...] = converted(tuple, default=())
    '''The condition nodes it holds: its problem is combined from them (`folds`), but for
    an implicit model, kept as its own problem.'''
    inside     : Callable[..., Monolithic[N, V]] | None = None
    '''The monolithic architecture placing its own models inside its problem where they
    couple (R16), by the preset's `inside_rule`: one nesting nothing (SAND) until scoping
    (R36). `None` refuses a part whose own models couple. Tested under ALC alone.'''

    def __repr__(self) -> str:
        return f'part({self.name})'


# ---------------------------------------------------------------- what each part takes


def own_unknowns[N: Label, V: Place](part: Part[N, V], parts: Iterable[Part[N, V]]
                                     ) -> tuple[V, ...]:
    '''The unknowns `part` lists that no other part does: what it takes (R24).'''
    others = {u for p in parts if p is not part for u in p.unknowns}
    return tuple(u for u in part.unknowns if u not in others)


def _claimed[N: Label](parts: Iterable[Part[N, Any]]) -> set[N]:
    return {n for p in parts for n in (*p.models, *p.conditions)}


def remainder[N: Label, V: Place](graph: Graph[N, V], parts: tuple[Part[N, V], ...], top: N
                                  ) -> Part[N, V]:
    '''What no part claims, named after the top: the function and condition nodes but the
    top's, and the top's unknowns no part takes (R12, R24).'''
    claimed, taken = _claimed(parts), {u for p in parts for u in own_unknowns(p, parts)}
    left = [n for n in graph.nodes if n not in claimed and n != top]
    return Part(top,
                tuple(n for n in left if isinstance(graph[n], FunctionalNode)),
                tuple(u for u in owns_inside(graph[top]) if u not in taken) if top in graph else (),
                tuple(n for n in left if isinstance(graph[n], AbstractConditionalNode)))


def moved_to_first[N: Label, V: Place](graph: Graph[N, V], parts: tuple[Part[N, V], ...],
                                       top: N) -> tuple[Part[N, V], ...]:
    '''No master (R21): the remainder's unknowns listed with the first part. A no-master
    preset hands these parts on, to its check (`master=False`), `built` and the links.'''
    if not parts:
        return parts
    first, rest = parts[0], remainder(graph, parts, top).unknowns
    return (Part(first.name, first.models, tuple(dict.fromkeys((*first.unknowns, *rest))),
                 first.conditions, first.inside), *parts[1:])


def folds[N: Label, V: Place](graph: Graph[N, V], part: Part[N, V], unknowns: Iterable[V]
                              ) -> tuple[N, ...]:
    '''The conditions `part`'s problem is combined from: those owning nothing, or some of
    `unknowns`. One owning only other places is an implicit model, kept as it is (R37).'''
    wanted = set(unknowns)
    return tuple(c for c in part.conditions
                 if not (owned := owns_inside(graph[c])) or wanted & set(owned))


# ---------------------------------------------------------------- stage 1


def _kind[N: Label](graph: Graph[N, Any], part: Part, nodes: tuple[N, ...]) -> type:
    '''The kind every one of `nodes` combines as; refused where one differs or none answers.'''
    kind = combines_as(graph[nodes[0]])
    for n in nodes:
        if (found := combines_as(graph[n])) is None or found is not kind:
            raise NotCombinable(str(n), 'nothing' if found is None else found.__name__,
                                repr(part), str(part.name)).raised
    return kind


def _taking[N: Label, V: Place](graph: Graph[N, V], part: Part[N, V], unknowns: tuple[V, ...]
                                ) -> tuple[GraphOp[N, V], ...]:
    '''`part`'s problem built at its name: its `folds` combined there (moved, for one), then
    owning what they own and `unknowns`.'''
    into = folds(graph, part, unknowns)
    if not into:
        raise PartStatesNothing(str(part.name)).raised
    if into[1:]:
        ops: tuple = (Combine(part.name, into, _kind(graph, part, into)),)
    elif into[0] != part.name:
        ops = (Delete((into[0],)), Insert({part.name: graph[into[0]]}))
    else:
        ops = ()
    held  = tuple(dict.fromkeys(u for c in into for u in owns_inside(graph[c])))
    owned = tuple(dict.fromkeys((*held, *unknowns)))
    return ops + ((SetOwnsInside(part.name, owned),) if owned != held else ())


def built[N: Label, V: Place](graph: Graph[N, V], parts: tuple[Part[N, V], ...], top: N
                              ) -> tuple[GraphOp[N, V], ...]:
    '''
    Stage 1, as ops: each part built as a problem at its name (`folds` combined, owning
    what they own and the unknowns it takes); then the top owning what no part takes, or
    deleted where it is left owning and reading nothing inside (no master, R21).
    '''
    ops = tuple(op for p in parts for op in _taking(graph, p, own_unknowns(p, parts)))
    kept = remainder(graph, parts, top).unknowns
    if kept == tuple(owns_inside(graph[top])):
        return ops
    if not kept and not graph[top].reads_inside:
        return ops + (Delete((top,)),)
    return ops + (SetOwnsInside(top, kept),)


# ---------------------------------------------------------------- after stage 1


def members[N: Label](graph: Graph[N, Any], part: Part[N, Any]) -> tuple[N, ...]:
    '''The part's nodes in `graph`, in binding order: its problem, its models, and the
    conditions it lists that are still bound (its implicit models). What `links` groups by.'''
    own = {part.name, *part.models, *part.conditions}
    return tuple(n for n in graph.nodes if n in own)


def copies[N: Label, V: Place](graph: Graph[N, V], parts: tuple[Part[N, V], ...], top: N,
                               linked: Linked) -> dict[N, tuple[V, ...]]:
    '''On the graph stage 1 leaves, per part, the places its link cut will copy for it: the
    copies it will own (R33). The groupings are `links`'.'''
    if linked is None:
        return {p.name: () for p in parts}
    if linked == 'local':
        kept = owns_inside(graph[top]) if top in graph else ()
        return {p.name: tuple(reads_of(graph, members(graph, p), kept)) for p in parts}
    return {p.name: tuple(not_produced(graph, members(graph, p), others(graph, parts, p)))
            for p in parts}


def others[N: Label](graph: Graph[N, Any], parts: tuple[Part[N, Any], ...], part: Part[N, Any]
                     ) -> tuple[N, ...]:
    '''The members of every part but `part`: whose outputs a 'reader' part links to, and
    nothing else -- what a model no part holds computes is read as it stands.'''
    return tuple(n for p in parts if p.name != part.name for n in members(graph, p))


def outside_part[N: Label, V: Place](graph: Graph[N, V], parts: tuple[Part[N, V], ...], top: N
                                     ) -> tuple[N, ...]:
    '''
    No master (R21), on the graph stage 1 leaves: the remainder's models no part needs to
    hold. A model may stay outside every part where it lies on no cycle and does not lie
    between two parts' members -- depending on a part and read by one: then it runs before
    every part (context: it reads no part) or after them (it reads parts, and none reads it
    back), and what it computes for a part is read as it stands, linked by nothing.
    '''
    rest = remainder(graph, parts, top).models
    if not rest:
        return ()
    after = in_turn(built(graph, parts, top), graph)[0]
    deps = Dependencies.of(after)
    on_cycle = {n for c in deps.cycles for n in c}
    held = {n for p in parts for n in members(after, p)}
    return tuple(m for m in rest if m not in on_cycle
                 and not (held & set(deps.ancestors((m,))) and held & set(deps.descendants((m,)))))


# ---------------------------------------------------------------- the checks


def check_top(graph: Graph, top: Label) -> Iterator[Violation]:
    '''The top is a node of the graph and a problem.'''
    if top not in graph:
        yield TopUnbound(str(top))
    elif not owns_inside(graph[top]):
        yield TopNotAProblem(str(top))


def check_names(graph: Graph, parts: tuple[Part, ...]) -> Iterator[Violation]:
    '''Every listed model, condition and unknown is the graph's.'''
    variables = set(graph.variables)
    for p in parts:
        if missing := (tuple(str(n) for n in (*p.models, *p.conditions) if n not in graph)
                       + tuple(str(u) for u in p.unknowns if u not in variables)):
            yield NotInGraph(str(p.name), missing)


def check_claimed_once(graph: Graph, parts: tuple[Part, ...], top: Label) -> Iterator[Violation]:
    '''A node, and a part's name, belong to one part; the top to none.'''
    by: dict = {}
    for p in parts:
        for n in dict.fromkeys((p.name, *p.models, *p.conditions)):
            by.setdefault(n, []).append(str(p.name))
        if top in (p.name, *p.models, *p.conditions):
            yield TopClaimed(str(p.name), str(top))
    for n, names in by.items():
        if len(names) > 1:
            yield ClaimedTwice(str(n), tuple(names))


def check_listed_kinds(graph: Graph, parts: tuple[Part, ...]) -> Iterator[Violation]:
    '''A model is a function node, a condition a condition node.'''
    for p in parts:
        for listed, nodes, kind in (('models', p.models, FunctionalNode),
                                    ('conditions', p.conditions, AbstractConditionalNode)):
            for n in nodes:
                if not isinstance(graph[n], kind):
                    yield ListedAsWrongKind(str(p.name), str(n), listed, type(graph[n]).__name__)


def check_names_free(graph: Graph, parts: tuple[Part, ...]) -> Iterator[Violation]:
    '''A part's problem lands on a name nothing holds, or on one of its conditions.'''
    for p in parts:
        if p.name in graph and p.name not in p.conditions:
            yield PartNameTaken(str(p.name))


def check_unnested(graph: Graph, parts: tuple[Part, ...]) -> Iterator[Violation]:
    '''Nothing a part lists is nested, nor nests anything (R37).'''
    for p in parts:
        own = {p.name, *p.models, *p.conditions}
        if pairs := tuple((str(i), str(o)) for i, o in graph.within.items() if i in own or o in own):
            yield PartNested(str(p.name), pairs)


def check_unknowns_taken(graph: Graph, parts: tuple[Part, ...], top: Label) -> Iterator[Violation]:
    '''Each listed unknown is the top's to give, or owned inside by one of the part's
    conditions already.'''
    for p in parts:
        mine = {top, *p.conditions}
        for u in p.unknowns:
            owner = graph.owners.get(u, ())
            if not any(o in mine and u in owns_inside(graph[o]) for o in owner):
                yield UnknownOwnedElsewhere(str(p.name), str(u),
                                            ', '.join(map(str, owner)) or 'no node')


def check_no_objective(graph: Graph, parts: tuple[Part, ...], top: Label,
                       objective: Callable[[Any], bool]) -> Iterator[Violation]:
    '''CO's (R39): no part lists a condition stating an objective, `objective` the
    language's answer.'''
    for p in parts:
        for c in p.conditions:
            if isinstance(graph[c], ConditionalNode) and objective(graph[c].condition):
                yield PartHasObjective(str(p.name), str(c), str(top))


def check_nothing_local_in_top(graph: Graph, parts: tuple[Part, ...], top: Label,
                               relations: Callable[[Any], Iterable[tuple[Any, Iterable]]]
                               ) -> Iterator[Violation]:
    '''No relation of the top's own condition has unknowns all one part's: the top would
    state it over what it gave up. `relations` the language's: each relation with the
    places it reads.'''
    if not isinstance(graph[top], ConditionalNode):
        return
    unknowns = set(owns_inside(graph[top]))
    taken = {p.name: set(own_unknowns(p, parts)) for p in parts}
    for relation, places in relations(graph[top].condition):
        if own := unknowns & set(places):
            for name, mine in taken.items():
                if own <= mine:
                    yield LocalInTop(str(top), repr(relation), str(name))


def check_no_master(graph: Graph, parts: tuple[Part, ...], top: Label) -> Iterator[Violation]:
    '''No master (R21): the parts claim every condition, and the top states nothing. The
    models, on the parts as built, are `check_models_held`'s.'''
    left = tuple(str(n) for n in remainder(graph, parts, top).conditions)
    if graph[top].reads_inside:
        left += (str(top),)
    if left:
        yield RemainderNotEmpty(left)


def check_models_held(graph: Graph, parts: tuple[Part, ...], top: Label) -> Iterator[Violation]:
    '''No master (R21), on the parts as stage 1 builds them: the parts hold every model but
    those that run before or after them (`outside_part`).'''
    free = set(outside_part(graph, parts, top))
    if left := tuple(str(m) for m in remainder(graph, parts, top).models if m not in free):
        yield RemainderNotEmpty(left)


def check_buildable(graph: Graph, parts: tuple[Part, ...]) -> Iterator[Violation]:
    '''Each part has a condition to build its problem from, all of one kind.'''
    for p in parts:
        into = folds(graph, p, own_unknowns(p, parts))
        if not into:
            yield PartStatesNothing(str(p.name))
            continue
        kinds = {n: combines_as(graph[n]) for n in into}
        if into[1:] and (None in kinds.values() or len(set(kinds.values())) > 1):
            first = kinds[into[0]]
            for n, k in kinds.items():
                if k is None or k is not first:
                    yield NotCombinable(str(n), 'nothing' if k is None else k.__name__,
                                        repr(p), str(p.name))
                    break


def check_on_cycle(graph: Graph, parts: tuple[Part, ...], top: Label, linked: Linked
                   ) -> Iterator[Violation]:
    '''
    R38 and R32, on the graph stage 1 leaves (`built`). Per part, its subgraph, its problem
    owning besides the copies its link cut will make (`copies`, under their own names, free
    there): core's E2 (`check_all_conditions_on_cycle`), so every condition a problem holds
    is produced on its cycle, its implicit models checked as their own problems. What the
    part reads from outside has no producer in it: a condition reading it is a constant,
    the remedy naming its producer in `graph`. Then a part owning nothing has nothing to
    decide (R32).
    '''
    after, _ = in_turn(built(graph, parts, top), graph)
    extra = copies(after, parts, top, linked)
    for p in parts:
        sub = after.subgraph(members(after, p))
        owned = tuple(dict.fromkeys((*owns_inside(sub[p.name]), *extra[p.name])))
        if not owned:
            yield PartOwnsNothing(str(p.name))
            continue
        if owned != tuple(owns_inside(sub[p.name])):
            sub, _ = in_turn((SetOwnsInside(p.name, owned),), sub)
        for v in check_all_conditions_on_cycle(sub):
            if isinstance(v, Constant):
                producers = tuple(f'{place} by {", ".join(map(str, by))}' if (by := graph.owners.get(place))
                                  else f'{place} by no node' for place in v.places)
                yield PartReadsOutside(str(p.name), str(v.encloser), tuple(map(str, v.places)),
                                       '; '.join(producers))
            elif isinstance(v, OutsideCycle):
                yield PartOffCycle(str(p.name), str(v.encloser), tuple(map(str, v.unknowns)))
            else:
                yield v


def check_parts[N: Label, V: Place](graph: Graph[N, V], parts: tuple[Part[N, V], ...], top: N, *,
                                    linked: Linked = None, master: bool = True,
                                    objective: Callable[[Any], bool] | None = None,
                                    relations: Callable[[Any], Iterable[tuple[Any, Iterable[V]]]] | None = None,
                                    ) -> tuple[Violation, ...]:
    '''
    Every refusal of `parts` over `graph` under `top`, the declared problem. The listing
    first; where it holds, on the parts as stage 1 builds them, the models a no-master
    preset leaves to no part (R21), then R38 and R32.

    linked    : what each part's link cut copies for it (`Linked`), owned for the check
    master    : False for a no-master preset (ALC, R21), handed `moved_to_first`'s parts
    objective : CO's (R39): whether a condition states an objective, the language's
    relations : a condition's relations, each with the places it reads, the language's;
                with it, a relation of the top's over one part's unknowns is refused
    '''
    found = tuple(check_top(graph, top))
    if found:
        return found
    found = tuple(check_names(graph, parts))
    if found:
        return found
    found = (*check_claimed_once(graph, parts, top), *check_listed_kinds(graph, parts),
             *check_names_free(graph, parts), *check_unnested(graph, parts),
             *check_unknowns_taken(graph, parts, top),
             *(check_no_objective(graph, parts, top, objective) if objective else ()),
             *(check_nothing_local_in_top(graph, parts, top, relations) if relations else ()),
             *(() if master else check_no_master(graph, parts, top)))
    found += tuple(check_buildable(graph, parts)) if not found else ()
    found += tuple(check_models_held(graph, parts, top)) if not (found or master) else ()
    return found or tuple(check_on_cycle(graph, parts, top, linked))


# ---------------------------------------------------------------- the boxes


class Parts[N: Label, V: Place](Boxes[N, V]):
    '''Every problem of the graph handed; a part with its listed models as its body, a box
    as it stands (it is an optimisation, no implicit model), named after the part. Any
    other problem asked through its `ModelReading`, as `Disciplines`.'''

    parts : tuple[Part[N, V], ...] = converted(tuple)

    def _part(self, problem: N) -> Part[N, V] | None:
        return next((p for p in self.parts if p.name == problem), None)

    def folded(self, graph: Graph[N, V]) -> tuple[N, ...]:
        return enclosers(graph.definitions)

    def body(self, graph: Graph[N, V], problem: N) -> tuple[N, ...]:
        if (part := self._part(problem)) is None:
            return body_of_problem(graph, problem)
        return tuple(m for m in graph.nodes if m in part.models)

    def not_implicit(self, graph: Graph[N, V], problem: N) -> tuple[Violation, ...]:
        return () if self._part(problem) is not None else not_implicit(graph, problem)

    def named(self, graph: Graph[N, V], block: tuple[N, ...]) -> N:
        return next((p.name for p in self.parts if p.name in block), first_member(graph, block))

    def __repr__(self) -> str:
        return f'parts({", ".join(str(p.name) for p in self.parts)})'


__all__ = ['Part', 'Parts', 'Linked', 'own_unknowns', 'remainder', 'moved_to_first', 'folds',
           'built', 'members', 'copies', 'others', 'outside_part', 'check_parts']
