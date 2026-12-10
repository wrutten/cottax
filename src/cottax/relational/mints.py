'''The purposes relational's declarations derive names for.'''

from ..core import Mint


class Cond(Mint):
    '''What an implicit model's function writes per unknown, the condition on it: `^cond.u`.'''


class Require(Mint):
    '''Where the requirement beside a constraint binds: `^require.at`.'''


class Lower(Mint):
    '''A lower bound written as a value: `^lower.u`.'''


class Upper(Mint):
    '''An upper bound written as a value: `^upper.u`.'''


class Target(Mint):
    '''An equality's target written as a value: `^target.h`.'''


class Scales(Mint):
    '''Where a driver reads a problem's `Scaling`: `^scales.<the problem>`.'''


class Weights(Mint):
    '''Where a driver reads a problem's objective weights: `^weights.<the problem>`.'''


class Discrepancy(Mint):
    '''What a problem minimises for the relations relaxed into it, φ over their pairs:
    `^discrepancy.<the problem>`, and the node computing it (`Relax`).'''


class Weighted(Mint):
    '''A problem's objectives folded by its weights into one, `^weighted.<the problem>`: the
    place the problem minimises, and the node that folds them (`Scalarise`).'''


class Updated(Mint):
    '''An outer loop's unknown after one update, `^updated.<the unknown>`, and the node
    updating it, `^updated.<the loop>` (`OuterLoop`).'''
