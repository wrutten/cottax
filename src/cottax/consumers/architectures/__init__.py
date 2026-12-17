r'''
Where the problems under a top go: MDF, IDF, SAND and MDA as one op each, over the cut
rules and a closing handed in, asking every problem met what it is; and the distributed
presets ASO, CO, ATC and ALC over parts the user lists, linking, relaxing, updating and
folding by what is handed in. The cut rules, the fold (`Combine`) and its inverses (`Split`,
`Extract`) are here and not in core: nothing below runs them.

Dependency:

refusals                         (every refusal kind)
 ||
 \/
cut_rules                        (which couplings a cut opens, per functional cycle: CutRule
 ||                               and the rules, GaussSeidel, Jacobi, ByName, NoCuts)
 \/
interface                        (ModelReading, what a problem is to an architecture, four
 ||                               questions; chosen: Closing, how a group of cuts is closed;
 ||                               Linking, Relaxing, Scalarising, ConditionReading,
 ||                               what a distributed preset is handed)
 ||-------> closing              (closed, every group closed at a name of its own;
 ||          ||                   CloseFunctionalCycles, the op recording a rule)
 ||-------> combine              (Combine, condition nodes folded by their kind's join, as
 ||          ||                   `ModelReading` answers it; Split and Extract, a requirement
 ||          ||                   taken apart into its kind's atoms)
 \/          \/
architectures                    (Architecture, its two scopes Monolithic and Coupled, the
 ||                               four levels and their finals MDF, IDF, SAND, MDA; Boxes,
 ||                               each box's body and whether it may be one; ByReading,
 ||                               both asked of the problem's ModelReading: Bodies,
 ||                               Disciplines, Solves; Resolution)
 ||
 ||   links                      (what a part links: targets, reads_of, not_produced)
 ||    ||
 \/    \/
parts                            (Part, as the user lists it; Parts, the boxes of a partition;
 ||                               the remainder; stage 1's ops, `built`; `check_parts`, R38
 ||                               last, with the hooks only the language answers)
 \/
distributed                      (Distributed, the stages; ASO, CO, ATC, ALC, the presets;
 ||                               PartsUnderTop, PartsInTurn, the placings over parts)
 \/
part <-- declaration.interface   (part: Architecting, the architectures as a surface's
                                  methods, closed by the closing it holds, linked by its
                                  linking)

interface_types                  (At, AtFirstMember: where a closure binds, what a closing
                                  is built on)

'''

from .interface_types import Atom, AtFirstMember
from .closing import CloseFunctionalCycles, closed
from .combine import Combine, Extract, Split
from .part import Architecting
from .architectures import (
    IDF, MDA, MDF, SAND, Analysis, Architecture, Bodies, Boxes, ByReading, Coupled, Disciplines,
    IndividualFeasible, Monolithic, MultidisciplinaryFeasible, OnCycle, Resolution, Simultaneous,
    Solves,
)
from .parts import Part, Parts
from .distributed import ALC, ASO, ATC, CO, Distributed, PartsInTurn, PartsUnderTop

__all__ = [
    'Architecture', 'Monolithic', 'Coupled',
    'MultidisciplinaryFeasible', 'IndividualFeasible', 'Simultaneous', 'Analysis',
    'MDF', 'IDF', 'SAND', 'MDA',
    'Boxes', 'ByReading', 'Bodies', 'Disciplines', 'Solves', 'OnCycle', 'Resolution',
    'Part', 'Parts', 'Distributed', 'ASO', 'CO', 'ATC', 'ALC', 'PartsUnderTop', 'PartsInTurn',
    'AtFirstMember', 'Atom', 'closed', 'CloseFunctionalCycles', 'Combine', 'Split', 'Extract',
    'Architecting',
]
