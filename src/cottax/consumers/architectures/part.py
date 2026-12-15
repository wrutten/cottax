'''`Architecting`: the architectures as a surface's methods, closed by the closing it holds;
the distributed ones linked by its linking and reading their conditions by its reading.'''

from collections.abc import Callable

from ...core import Label, Place
from .cut_rules import CutRule, GaussSeidel
from ...core.frozen import AbstractVar
from ..surface.interface import Part
from .architectures import IDF, MDA, MDF, SAND
from .distributed import ALC, ASO, ATC, CO
from .interface import Closing, ConditionReading, Linking, Relaxing, Scalarising, Updating
from .parts import Part as Listed


class Architecting(Part):
    '''The architectures a study applies, each named after the op it builds, every group of
    cuts closed by `closing`; which variables to cut is the rule, per call.'''

    closing : AbstractVar[Closing]
    '''How a group of cuts is closed: another closing is another surface, or the op written
    in full.'''

    def mdf(self, top: Label, rule: CutRule = GaussSeidel()) -> MDF:
        '''Multidisciplinary feasible under `top`: one MDA per cycle, nested in it.'''
        return MDF(rule, self.closing, top)

    def idf(self, top: Label, rule: CutRule = GaussSeidel()) -> IDF:
        '''Individual discipline feasible under `top`: the closures combined into it.'''
        return IDF(rule, self.closing, top)

    def sand(self, top: Label, rule: CutRule = GaussSeidel()) -> SAND:
        '''Simultaneous analysis and design under `top`: the bodies' states are its own.'''
        return SAND(rule, self.closing, top)

    def mda(self, rule: CutRule = GaussSeidel()) -> MDA:
        '''A multidisciplinary analysis: one closure per cycle, and no design.'''
        return MDA(rule, self.closing)

    # ------------------------------------------------------------ distributed

    linking : AbstractVar[Linking]
    '''How a distributed architecture links an owner to what it reads of others.'''
    condition_reading : AbstractVar[ConditionReading]
    '''What a distributed architecture reads of a condition: the language's answer.'''

    def part(self, name: Label, models: tuple[Label, ...], unknowns: tuple[Place, ...] = (),
             conditions: tuple[Label, ...] = (), *, inside: Callable | None = None) -> Listed:
        '''One part of a distributed architecture, as the user lists it (R11): the problem at
        `name` over `models`, owning `unknowns`, built from `conditions`; `inside` (SAND)
        placing its models inside it where they couple (R16).'''
        return Listed(name, models, unknowns, conditions, inside)

    def _chosen(self) -> dict:
        return dict(closing=self.closing, linking=self.linking, reading=self.condition_reading,
                    names=self.derived)

    def aso(self, parts: tuple[Listed, ...], top: Label, rule: CutRule = GaussSeidel(), *,
            scalarising: Scalarising | None = None) -> ASO:
        '''Asymmetric subspace optimisation under `top`: the one part optimised inside the
        system's MDA, cut by `rule`.'''
        return ASO(parts, top, **self._chosen(), rule=rule, scalarising=scalarising)

    def co(self, parts: tuple[Listed, ...], top: Label, *, relaxing: Relaxing, version: int = 2,
           scalarising: Scalarising | None = None) -> CO:
        '''Collaborative optimisation under `top`: each part minimising its discrepancy by
        `relaxing`, the top holding it at zero (CO2) or the pairs (CO1).'''
        return CO(parts, top, **self._chosen(), relaxing=relaxing, version=version,
                  scalarising=scalarising)

    def atc(self, parts: tuple[Listed, ...], top: Label, *, relaxing: Relaxing,
            scalarising: Scalarising | None = None, rule: CutRule | None = None) -> ATC:
        '''Analytical target cascading under `top`: the top and the parts each minimising φ
        by `relaxing`, solved in turn.'''
        return ATC(parts, top, **self._chosen(), relaxing=relaxing, scalarising=scalarising,
                   rule=rule)

    def alc(self, parts: tuple[Listed, ...], top: Label, *, relaxing: Relaxing,
            update: Updating | None = None, scalarising: Scalarising | None = None,
            rule: CutRule | None = None) -> ALC:
        '''Augmented Lagrangian coordination, no master: what `top` owns goes to the first
        part, the parts minimise φ by `relaxing`, solved in turn, `update` iterating what φ
        holds fixed around them.'''
        return ALC(parts, top, **self._chosen(), relaxing=relaxing, update=update,
                   scalarising=scalarising, rule=rule)
