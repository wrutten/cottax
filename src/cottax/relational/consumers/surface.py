'''
Relational's part of a `Surface`: `RelationalEditing`, a requirement determined, cuts
closed by a fixed point, and a problem's objectives folded into one.
'''

from collections.abc import Mapping

from ...core import Closure, Cut, Label, Place, PlaceToPlace
from ...core.realisation import Implementation
from .. import Determine, FixedPointCut, Scalarise
from ..mints import Weighted, Weights
from ...consumers.surface.interface import Editing


class RelationalEditing(Editing):
    '''The relational edits a study writes by hand: a requirement determined, cuts closed by
    a fixed point, and a problem's objectives folded into one.'''

    def determine(self, requirement: Label, *unknowns: Place) -> Determine:
        '''The requirement determines `unknowns`: a problem.'''
        return Determine(requirement, unknowns)

    def fixed_point_cut(self, cuts: Place | Mapping[Place, tuple[Label, ...]],
                        readers: tuple[Label, ...] | None = None, *, at: Label | None = None,
                        copy_of: PlaceToPlace | None = None) -> FixedPointCut:
        '''
        Cuts closed by one problem holding each copy equal to what it copies (`^copy.y = y`):
        one variable and its readers, `fixed_point_cut('y_1', D2)`, or several closed
        together, `fixed_point_cut({'y_1': D2, 'y_2': (D1,)}, at='mda')`. The problem binds
        at `^closure.<the first variable>` unless `at` names it; each copy where `copies`
        says unless `copy_of` does.
        '''
        if isinstance(cuts, Mapping):
            if readers is not None:
                raise TypeError('fixed_point_cut: give a mapping of each variable to its '
                                'readers, or one variable and its readers -- not both')
            written = tuple(cuts.items())
        elif readers is None:
            raise TypeError(f'fixed_point_cut({cuts!r}): name the readers that read the copy: '
                            f'fixed_point_cut({cuts!r}, reader)')
        else:
            written = ((cuts, readers),)
        made = tuple(Cut(var, by, copy_of or self.copies) for var, by in written)
        return FixedPointCut(made, at if at is not None else
                             Closure()(self.derived.node_at(made[0].var)))

    def scalarise(self, problem: Label, body: object, *, at: Label | None = None) -> Scalarise:
        '''
        The problem's objectives folded into one by `body(weights, *objectives)`, a jax
        function giving one value: the fold reads the weights at `^weights.<the problem>`,
        where a weighted driver would (one vector, an entry per objective in the condition's
        order), and owns `^weighted.<the problem>`, which the problem then minimises. It binds
        at `^weighted.<the problem>` unless `at` names it.
        '''
        place = self.derived.place_at(problem)
        return Scalarise(problem, at if at is not None else Weighted()(problem),
                         Weights()(place), Weighted()(place), {Implementation: body})


__all__ = ['RelationalEditing']
