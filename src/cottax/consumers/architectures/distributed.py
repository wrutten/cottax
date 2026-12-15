'''
The distributed architectures (plan R10-R18, R34): presets, each making every choice at once and
running fixed stages in the recipes' order. Each stage is decided off the graph the one before
leaves, and applied as a `Composite` of its own.

1. parts       each part built as a problem, the top left the remainder (`parts.built`)
2. links       each owner linked by one `Linking` op: the top's targets of what the parts
               produce, each part's own copies of what it reads (`links`), stated, owning
               nothing; then each owner given its copies (`SetOwnsInside`)
3. relaxing    every link condition combined into one consistency `C`; `C` duplicated once per
               problem the preset relaxes it into, each copy stating the pairs that problem
               prices, relaxed in place and combined into it; `C` then held where the
               preset holds it, dropped, or kept for stage 5; and what the preset holds
               of the penalties held
   inside      each part whose own models couple placed inside its problem by the monolithic
               architecture it is listed with (`Part.inside`, R16): one that nests nothing,
               so the parts stay boxes (SAND)
4. structure   the problems placed among each other over the parts as boxes: nested in the top
               (an MDF), or in a fixed point over what they read of each other (an MDA)
5. outer       `C`, kept as it stands, the outer problem: determined by the relaxing's
               parameters, the inner loop nested in it (ALC's)
6. fold        each problem the preset built with several objectives, scalarised

With no parts the problem is monolithic, placed by `inside` alone (R13). A part whose own
models couple needs a placing inside it (R16): its `inside`, applied to the part's own
subgraph, its cuts' copies named after the part (`Closing.within`). One that nests (MDF, IDF)
waits for scoping `check_nothing_nested` (R36), and is refused; without `inside` such a part
is refused.

```
Distributed   the stages, and what a preset says: what it links, whether it has a master, which
              relations it relaxes into which problem and holds where, how its problems are
              placed, and the rule between parts
ASO, CO, ATC, ALC   the presets
PartsUnderTop, PartsInTurn   the placings over the parts as boxes, with a top and without
```
'''

from abc import abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import field
from typing import ClassVar

from ...core import (
    Composite, Delete, Dependencies, FunctionalNode, Graph, GraphOp, Label, Local, Nest, Nesting,
    Place, SetOwnsInside, Violation, in_turn, owns_inside,
)
from ...core.frozen import converted
from ..surface.interface import DerivedNames
from .architectures import (
    MDF, Analysis, Boxes, Monolithic, MultidisciplinaryFeasible, combines_as, reached_requirements,
)
from .combine import Combine
from .cut_rules import CutRule, GaussSeidel, GaussSeidelOrdered, ToCut
from .interface import Closing, ConditionReading, Linking, Relaxing, Scalarising, Updating
from .links import not_produced, reads_of, targets
from .parts import (
    Linked, Part, Parts, check_parts, built, members, moved_to_first, others, remainder,
)
from .refusals import (
    ChoiceMissing, ChoiceNotTaken, NoParameters, NoPart, PartCoupledInside, PartNestsInside,
)

type Pairs[V: Place] = tuple[tuple[V, V], ...]


# ---------------------------------------------------------------- the placings over parts

class PartsUnderTop[N: Label, V: Place](MultidisciplinaryFeasible[N, V]):
    '''MDF over the parts as boxes: each cycle among them closed by one MDA nested in the top,
    each part nested in its MDA, or in the top where nothing couples it (ASO, CO).'''

    boxes : Boxes[N, V]

    def __repr__(self) -> str:
        return self._repr()


class PartsInTurn[N: Label, V: Place](Analysis[N, V]):
    '''An MDA over the parts as boxes, no top: the problems solved in turn inside one fixed
    point over what the rule cuts of each other (ATC, ALC).'''

    boxes : Boxes[N, V]

    def __repr__(self) -> str:
        return self._repr()


# ---------------------------------------------------------------- a stage

class _Stage[N: Label, V: Place](Composite[N, V]):
    '''One stage of a preset, its ops decided off the graph the stage before left.'''

    name : str
    ops  : tuple[GraphOp[N, V], ...] = converted(tuple)

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        return self.ops

    def __repr__(self) -> str:
        return self.name


# ---------------------------------------------------------------- the checks

def check_choices(op: 'Distributed') -> Iterator[Violation]:
    '''A preset that relaxes is given its relaxing; one with no outer loop takes no update.'''
    if op.parts and op.relaxes and op.relaxing is None:
        yield ChoiceMissing(op.preset, 'relaxing')
    if op.update is not None and not op.iterates:
        yield ChoiceNotTaken(op.preset, 'update')


def check_partition(op: 'Distributed', graph: Graph) -> Iterator[Violation]:
    '''The parts as the preset reads them (`listed`), refused as `check_parts` refuses; then
    no part whose own models couple, but one listed with its `inside` (R16, R36).'''
    if not op.parts:
        return
    parts = op.listed(graph)
    objective = None if op.part_objectives else (
        lambda condition: bool(op.reading.objectives(condition)))
    found = check_parts(graph, parts, op.top, linked=op.linked, master=op.master,
                        objective=objective, relations=op.reading.relations)
    if found:
        yield from found
        return
    for p in parts:
        if p.inside is not None:
            continue
        models = graph.subgraph(m for m in p.models if isinstance(graph[m], FunctionalNode))
        if cycles := Dependencies.of(models).cycles:
            yield PartCoupledInside(str(p.name), tuple(str(n) for n in cycles[0]))


# ---------------------------------------------------------------- the skeleton

class Distributed[N: Label, V: Place](Composite[N, V]):
    '''
    A distributed architecture over the parts the user lists (R11), the top the remainder
    (R12): the stages of this module's docstring, what differs between presets asked of the
    final.
    '''

    parts   : tuple[Part[N, V], ...] = converted(tuple)
    top     : N
    '''The declared problem: what no part claims is its.'''
    closing : Closing[N, V]
    '''How a group of cuts is closed: the structure's MDAs.'''
    linking : Linking[N, V]
    '''How an owner is linked to what it reads of others.'''
    reading : ConditionReading[V]
    '''What the language says of a condition: its objectives and its relations.'''
    names   : DerivedNames[N, V]
    '''Where a name minted after a problem goes: the place its node name reads as.'''

    relaxing    : Relaxing[N, V] | None = field(default=None, kw_only=True)
    '''How the links are relaxed, with its body (R30).'''
    rule        : CutRule[N, V] | None = field(default=None, kw_only=True)
    '''What is cut between the parts; `None` is the preset's own.'''
    inside      : Callable[..., Monolithic[N, V]] = field(default=MDF, kw_only=True)
    '''The monolithic architecture placing a problem with no parts (R13, R16).'''
    inside_rule : CutRule[N, V] = field(default=GaussSeidel(), kw_only=True)
    '''The rule of `inside`, and of each part's own `inside` (R16).'''
    update      : Updating[N, V] | None = field(default=None, kw_only=True)
    '''The outer loop's update, with its body; `None` leaves what it would update fixed.'''
    scalarising : Scalarising[N, V] | None = field(default=None, kw_only=True)
    '''How a problem with several objectives is folded (R34); `None` leaves them, for a
    driver that weights them.'''

    linked   : ClassVar[Linked] = None
    '''What each part's link cut copies for it (`parts.Linked`).'''
    master   : ClassVar[bool] = True
    '''Whether the remainder is a problem of its own (R21).'''
    relaxes  : ClassVar[bool] = False
    '''Whether the preset relaxes its links, and so needs a relaxing.'''
    iterates : ClassVar[bool] = False
    '''Whether the preset has an outer loop, and so takes an update.'''
    part_objectives : ClassVar[bool] = True
    '''Whether a part may list a condition stating an objective; CO's may not (R39).'''
    preset   : ClassVar[str] = 'distributed'

    checks = (check_choices,)
    checks_graph = (check_partition,)

    # ------------------------------------------------------------ what a final says

    @abstractmethod
    def relaxations(self, own: dict[N, Pairs[V]], targets_of: dict[N, Pairs[V]]
                    ) -> tuple[tuple[N, Pairs[V]], ...]:
        '''Each relaxing, in order: into which problem, the pairs of `C` it prices. `own` is
        each owner's link pairs `(copy, place)`; `targets_of`, per part, the pairs copying
        what it produces: the top's targets of it (CO, ATC), the other parts' copies (ALC).'''

    @abstractmethod
    def held_at(self, consistency: N) -> N | None:
        '''Where `C`, every pair held exactly, goes once relaxed: combined into that problem
        (CO1's top), dropped (`None`), or kept as it stands where it is `consistency` itself:
        then the outer problem (stage 5).'''

    @abstractmethod
    def holding(self, own: dict[N, Pairs[V]], targets_of: dict[N, Pairs[V]],
                discrepancies: dict[N, V]) -> tuple[tuple[N, tuple[tuple[V, V | None], ...]], ...]:
        '''What a problem holds of what the relaxings took off: into which, which pairs.'''

    @abstractmethod
    def placing(self, graph: Graph[N, V], parts: tuple[Part[N, V], ...]
                ) -> tuple[GraphOp[N, V], ...]:
        '''Stage 4's ops: the problems placed among each other, the parts as boxes with what
        the relaxing built for each.'''

    @abstractmethod
    def between(self, parts: tuple[Part[N, V], ...]) -> CutRule[N, V]:
        '''The preset's own rule between parts, where none is handed in.'''

    @abstractmethod
    def listed(self, graph: Graph[N, V]) -> tuple[Part[N, V], ...]:
        '''The parts as the preset reads them: as listed, or the remainder's unknowns given
        to the first part where there is no master (R21).'''

    # ------------------------------------------------------------ the stages

    def _ops(self, graph: Graph[N, V]) -> Sequence[GraphOp[N, V]]:
        return tuple(_Stage(name, ops) for name, ops in self.stages(graph) if ops)

    def stages(self, graph: Graph[N, V]) -> tuple[tuple[str, tuple[GraphOp[N, V], ...]], ...]:
        '''Each stage's name and ops, each decided off the graph the last left.'''
        if not self.parts:
            return (('monolithic', (self.inside(self.inside_rule, self.closing, self.top),)),)
        parts, out = self.listed(graph), []
        g = graph

        def run(name: str, ops: Sequence[GraphOp[N, V]]) -> Graph[N, V]:
            nonlocal g
            out.append((name, tuple(ops)))
            g = in_turn(tuple(ops), g)[0]
            return g

        run('parts', built(graph, parts, self.top))
        groups, by_part = self.links(g, parts)
        run('links', tuple(self.linking(o, group) for o, group in groups.items()))
        own = {o: self._pairs(g, self.linking.bound_at(o, group)) for o, group in groups.items()}
        run('owning', tuple(SetOwnsInside(o, (*owns_inside(g[o]), *(c for c, _ in own[o])))
                            for o in groups))
        targets_of = {p.name: tuple(pair for pairs in own.values() for pair in pairs
                                    if pair[1] in by_part[p.name]) for p in parts}
        own.pop(self.top, None)

        links = tuple(self.linking.bound_at(o, group) for o, group in groups.items())
        c = links[0] if len(links) == 1 else self.linking.bound_at(self.top, {})
        if links[1:]:
            run('consistency', (Combine(c, links, combines_as(g[links[0]])),))
        ops, made, discrepancies = [], {}, {}
        for into, pairs in (self.relaxations(own, targets_of) if links else ()):
            copy = Local(into)(c)
            duplicate = self.relaxing.duplicated(c, (copy,), pairs)
            relax = self.relaxing(copy, into, self.names.place_at(into))
            g = duplicate.apply(g)
            before = set(g.nodes)
            after = relax.apply(g)
            new = tuple(n for n in after.nodes if n not in before)
            made[into] = (*made.get(into, ()), *new)
            discrepancies[into] = next(v for n in new for v in after[n].owns)
            fold = Combine(into, (into, copy), combines_as(after[into]))
            g = fold.apply(after)
            ops += (duplicate, relax, fold)
        at = self.held_at(c) if links else None
        outer = bool(links) and at == c
        if links and not outer:
            fate = (Delete((c,)) if at is None else Combine(at, (at, c), combines_as(g[at])))
            g = fate.apply(g)
            ops.append(fate)
        out.append(('relaxing', tuple(ops)))
        run('holding', tuple(self.relaxing.held(into, pairs) for into, pairs
                             in self.holding(own, targets_of, discrepancies)))

        run('inside', tuple(op for p in parts if p.inside is not None
                            for op in self.inside_of(g, p, made)))

        placed = tuple(Part(p.name, (*p.models, *made.get(p.name, ())), p.unknowns, p.conditions)
                       for p in parts)
        if self.top in g:
            placed += (Part(self.top, made.get(self.top, ()), (), ()),)      # the top's own nodes
        run('structure', self.placing(g, placed))

        if outer:
            (inner,) = Nesting.of(g).outermost
            run('outer', (SetOwnsInside(c, self.relaxing.parameters), Nest(inner, c)))
        if self.update is not None:
            (inner,) = Nesting.of(g).outermost
            run('outer loop', (self.update(inner, tuple(pair for pairs in own.values()
                                                         for pair in pairs)),))
        if self.scalarising is not None:
            run('fold', tuple(self.scalarising(p, self.names.place_at(p))
                              for p in (self.top, *(q.name for q in parts))
                              if p in g and len(self.reading.objectives(g[p].condition)) > 1))
        return tuple(out)

    def links(self, graph: Graph[N, V], parts: tuple[Part[N, V], ...]
              ) -> tuple[dict[N, ToCut[N, V]], dict[N, frozenset[V]]]:
        '''Off the graph stage 1 leaves: each owner's group, the top's first, and per part
        the places of it another owner copies.'''
        if self.linked is None:
            return {}, {p.name: frozenset() for p in parts}
        if self.linked == 'reader':
            groups = {p.name: not_produced(graph, members(graph, p), others(graph, parts, p))
                      for p in parts}
            return ({o: g for o, g in groups.items() if g},
                    {p.name: frozenset(targets(graph, members(graph, p))) for p in parts})
        of = {p.name: targets(graph, members(graph, p)) for p in parts}
        kept = graph[self.top].owns_inside if self.top in graph else ()
        groups = {self.top: {v: r for group in of.values() for v, r in group.items()},
                  **{p.name: reads_of(graph, members(graph, p), kept) for p in parts}}
        return {o: g for o, g in groups.items() if g}, {p: frozenset(g) for p, g in of.items()}

    def inside_of(self, graph: Graph[N, V], part: Part[N, V], made: dict[N, tuple[N, ...]]
                  ) -> tuple[GraphOp[N, V], ...]:
        '''`part`'s `inside` architecture over its own subgraph -- its problem, its models, its
        implicit models and what the relaxing built for it -- with the problem as its top and
        its cuts' copies named after it, its ops to apply to the whole graph; none where
        nothing of the part but its problem lies on a cycle. Refused where it nests (R36).'''
        own = {*members(graph, part), *made.get(part.name, ())}
        sub = graph.subgraph(n for n in graph.nodes if n in own)
        rest = sub.subgraph(n for n in sub.nodes if n != part.name)
        if not Dependencies.of(rest).cycles:
            return ()
        r = part.inside(self.inside_rule, self.closing.within(part.name), part.name).resolution(sub)
        if r.graph.within:
            raise PartNestsInside(str(part.name),
                                  tuple((str(i), str(o)) for i, o in r.graph.within.items())).raised
        return (*r.absorbed, *r.outside, *r.closures, *r.combining)

    def _pairs(self, graph: Graph[N, V], link: N) -> Pairs[V]:
        '''A link condition's pairs, `(copy, place)`, in the order it holds them.'''
        return tuple(tuple(places) for _, places in self.reading.relations(graph[link].condition))

    def _rule(self, parts: tuple[Part[N, V], ...]) -> CutRule[N, V]:
        return self.rule if self.rule is not None else self.between(parts)

    def __repr__(self) -> str:
        names = ', '.join(str(p.name) for p in self.parts)
        chosen = ', '.join(repr(c) for c in (self.relaxing, self.update, self.scalarising)
                           if c is not None)
        return f'{self.preset}(parts({names}), {self.top}{", " + chosen if chosen else ""})'


# ---------------------------------------------------------------- the presets

def check_one_part(op: 'ASO') -> Iterator[Violation]:
    '''ASO optimises one part inside the system's MDA.'''
    if len(op.parts) != 1:
        yield NoPart(op.preset, len(op.parts))


class ASO[N: Label, V: Place](Distributed[N, V]):
    '''
    Asymmetric subspace optimisation (M&L Eqs. 25-26): one part optimised inside the MDA of
    the system, which owns the remainder's unknowns and holds its requirements. Nothing is
    linked: the part's coupling with the remainder is cut by the rule over the part's box and
    closed by an MDA, nested in the top, the part nested in it.
    '''

    preset = 'aso'
    checks = (check_one_part,)

    def relaxations(self, own, targets_of):
        return ()

    def held_at(self, consistency):
        return None

    def holding(self, own, targets_of, discrepancies):
        return ()

    def placing(self, graph, parts):
        return (PartsUnderTop(self._rule(parts), self.closing, self.top,
                              Parts(tuple(p for p in parts if p.name != self.top))),)

    def between(self, parts):
        return GaussSeidel()

    def listed(self, graph):
        return self.parts


class CO[N: Label, V: Place](Distributed[N, V]):
    '''
    Collaborative optimisation (Kroo et al. 1994; M&L Eqs. 9-10). The top owns a target of
    everything a part produces that another reads (R24), each part its own copy of what it
    reads of the top. Each part minimises its discrepancy with the top, `J_d` over its own
    copies and the targets of what it produces, and lists no objective condition (R39). The
    top holds each `J_d = 0` (CO2) or every pair itself (CO1); the parts are nested in it.
    '''

    version : int = field(default=2, kw_only=True)
    '''1 or 2: what the top holds.'''

    linked, relaxes, part_objectives, preset = 'local', True, False, 'co'

    def relaxations(self, own, targets_of):
        return tuple((d, (*own.get(d, ()), *targets_of[d])) for d in targets_of)

    def held_at(self, consistency):
        return self.top if self.version == 1 else None

    def holding(self, own, targets_of, discrepancies):
        if self.version == 2:
            return ((self.top, tuple((discrepancies[d], None) for d in targets_of)),)
        return ()

    def placing(self, graph, parts):
        return (PartsUnderTop(self._rule(parts), self.closing, self.top,
                              Parts(tuple(p for p in parts if p.name != self.top))),)

    def between(self, parts):
        return GaussSeidel()

    def listed(self, graph):
        return self.parts

    def __repr__(self) -> str:
        return super().__repr__()[:-1] + f', co{self.version})'


class ATC[N: Label, V: Place](Distributed[N, V]):
    '''
    Analytical target cascading (M&L Eqs. 18-19), the objective as terms. Linked as CO is.
    The top minimises φ over every pair; each part its terms and φ over its own pairs, taken
    off where they were held. The problems are solved in turn: one fixed point over what the
    parts read of the top, all nested in it. The weights' update stays the example's (R29).
    '''

    linked, relaxes, preset = 'local', True, 'atc'

    def relaxations(self, own, targets_of):
        every = tuple(pair for d in targets_of for pair in (*own.get(d, ()), *targets_of[d]))
        return ((self.top, every), *((d, (*own.get(d, ()), *targets_of[d])) for d in targets_of))

    def held_at(self, consistency):
        return None

    def holding(self, own, targets_of, discrepancies):
        return ()

    def placing(self, graph, parts):
        listed = tuple(p for p in parts if p.name != self.top)
        top = next(p for p in parts if p.name == self.top)
        held = reached_requirements(graph, self.top)
        absorbed = ((Combine(self.top, (self.top, *held), combines_as(graph[self.top])),)
                    if held else ())
        after = in_turn(absorbed, graph)[0]
        rest = remainder(after, listed, self.top)
        boxes = Parts((*listed, Part(self.top, tuple(dict.fromkeys((*rest.models, *top.models))),
                                     rest.unknowns, rest.conditions)))
        return (*absorbed, PartsInTurn(self._rule(parts), self.closing, boxes))

    def between(self, parts):
        return GaussSeidelOrdered(tuple(p.name for p in parts if p.name != self.top) + (self.top,))

    def listed(self, graph):
        return self.parts


def check_parameters(op: 'ALC') -> Iterator[Violation]:
    '''ALC's outer problem determines the relaxing's parameters: it has some.'''
    if op.parts and op.relaxing is not None and not op.relaxing.parameters:
        yield NoParameters(op.preset)


class ALC[N: Label, V: Place](Distributed[N, V]):
    '''
    Augmented Lagrangian coordination, distributed (Tosserams et al. 2008), the objective as
    terms. No master (R21): the parts claim everything, the remainder's unknowns go to the
    first part. Each part owns its own copy of every linking place it reads, and minimises
    its terms and φ over the pairs touching it alone (Eq. 20): its own copies, and the
    others' copies of what it produces, in the order `C` holds them -- the k-th of a
    parameter per pair is `C`'s k-th pair's. The inner loop solves the parts in turn, one
    fixed point over what the first reads of the others. `C`, every
    pair held exactly, is kept as the outer problem, determining the relaxing's parameters
    (the multipliers, the weights) around the inner loop: its driver the method of
    multipliers (Eqs. 24-25).
    '''

    linked, master, relaxes, preset = 'reader', False, True, 'alc'
    checks = (check_parameters,)

    def relaxations(self, own, targets_of):
        every = tuple(pair for pairs in own.values() for pair in pairs)
        return tuple((d, pairs) for d in targets_of
                     if (pairs := tuple(p for p in every if p in own.get(d, ()) or p in targets_of[d])))

    def held_at(self, consistency):
        return consistency

    def holding(self, own, targets_of, discrepancies):
        return ()

    def placing(self, graph, parts):
        return (PartsInTurn(self._rule(parts), self.closing,
                            Parts(tuple(p for p in parts if p.name != self.top))),)

    def between(self, parts):
        return GaussSeidelOrdered(tuple(p.name for p in parts if p.name != self.top))

    def listed(self, graph):
        return moved_to_first(graph, self.parts, self.top)


__all__ = ['Distributed', 'ASO', 'CO', 'ATC', 'ALC', 'PartsUnderTop', 'PartsInTurn']
