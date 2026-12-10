'''
The MDO architectures of Martins & Lambe (2013) that solve the original problem, and the
augmented Lagrangian coordination (ALC) of Tosserams et al. (2008), each as a plan on Sellar: a
function of the declared base (`sellar_helpers.sellar()`), returning it with the
architecture's ops applied, cottax's own and nothing else. `RUNS` says how each is run and how
close it must come to the literature's optimum; `distributed_architectures_i.ipynb` runs them.

SAND and IDF are cottax's presets under the Jacobi rule, MDF under its default, Gauss-Seidel.
CO, ATC, ALC and ASO are its distributed presets, each on a partition of Sellar's models and
requirements (`flat.part`), with the bodies it inserts handed in. Every other plan is written
out against Martins & Lambe's equations and figure. MDOIS is no plan: it needs no shared design
variable, and Sellar shares `z`.

Sellar declares its objective as its terms, each minimised by a condition of its own. A problem
that takes several objectives (both terms, or a term and a penalty) has them folded by
`weighted_sum`, last, at equal weights: Sellar's `f = f1 + f2`.

A hand-written plan is a recipe of graph operations, applied one at a time: `Cut`,
`Undetermine`, `Determine`, `Rename`, `Delete`, `Insert` of one node, `Combine`, `Nest`, and,
where they fit, the ops the presets are built of: `LinkCut`, `Relax` (through `Penalising`),
`Hold`, `Scalarise`. It has three steps:

1. Remove: the declared graph made acyclic. Every cut first, while the declared optimiser still
   determines the design variables (a cut needs its variable produced); then what the
   architecture replaces deleted.
2. Assemble: each new node inserted, a condition node determining nothing; then each
   requirement combined into the condition node that will own its variables; then what each
   problem relaxes.
3. Add: the declared optimiser undetermined (bare, it relates something only once step 2 has
   combined into it); each problem determined, innermost first, then the problems directly
   inside it nested in it. Problems at one depth go in binding order. Last, each problem's
   objectives folded.

Nodes are bound, and requirements combined, in the order of Martins & Lambe's diagrams: the
system level first, then discipline i = 1, ..., N, its subproblem before its functions. The
presets and AAO are outside these steps.

What the plans stand in for, until cottax ships it:

- WORKAROUND(FR-10): a plain jax body for each inserted function.
- WORKAROUND(FR-6): forward differences at a system subproblem over nested constrained
  subproblems.
'''

import dataclasses

import jax.numpy as jnp

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import flat
from cottax.core import ConditionalNode
from cottax.core.frozen import OrderedMap
from cottax.core.plan import Cut, Delete, Insert, Nest, Rename
from cottax.consumers.architectures import Combine
from cottax.relational import Determine, Undetermine

from sellar_helpers import (
    ALC_NAMES, BOUND_NODES, CONSISTENCY, D1_NODE, D2_NODE, F2_NODE, G1_NODE, G2_NODE,
    MIN_F1_NODE, MIN_F2_NODE, SUBPROBLEM_1, SUBPROBLEM_2, SYSTEM,
    Budget, ElasticMinus, ElasticPlus, ElasticResidual, Loosened, Margin, Multiplier, Response,
    SubproblemObjective, Weight,
    augmented_lagrangian, barrier, f1, function_node, g1, l1_penalty_with_barrier,
    multiplier_update, multiply, place, qsd_margins, quadratic_penalty, run_staged,
    squared_norm, weight, weighted_sum, x1, xdsm, y1, y1_hat, y2, y2_hat, z1, z1_copy1,
    z1_copy2, z2, z2_copy1, z2_copy2,
)


# ---------------------------------------------------------------- one operation at a time

def insert(name, node):
    '''`node` inserted at `name`: an `Insert` of one binding.'''
    return Insert(OrderedMap(((name, node),)))


def condition(relations=(), objectives=(), parameters=()):
    '''A condition node determining nothing, as a distributed plan inserts one (not a graph
    operation).'''
    return ConditionalNode(cx.RelationalCondition(
        relations=tuple(relations), objectives=tuple(objectives), owns_inside=(),
        reads_outside=tuple(parameters)))


def combine(into, *requirements):
    '''`requirements` combined into the condition node at `into`, which keeps its binding.'''
    return Combine(into, (into, *requirements), cx.RelationalCondition)


def problem(name, *requirements):
    '''A problem at `name` made of `requirements`, determining nothing yet: one `Combine`.'''
    return Combine(name, requirements, cx.RelationalCondition)


def fold(at):
    '''The objectives of the problem at `at` folded into one by `weighted_sum`.'''
    return flat.scalarise(at, weighted_sum)


FOLD = cx.WeightedScalarising(weighted_sum)
'''How a preset folds a problem's objectives: `weighted_sum`, as `fold` does.'''

PENALTY = cx.Penalising(quadratic_penalty, (weight,))
'''A quadratic penalty `w · Σ (copy − original)²`, at `^discrepancy.<the problem>` (IPD, ATC).'''


# ---------------------------------------------------------------- the monolithic architectures
#
# SAND, IDF and MDF are cottax's presets under the declared optimiser `opt`, which takes both
# terms and folds them. Martins & Lambe's IDF copies every coupling, so it takes the Jacobi rule;
# the presets' default, Gauss-Seidel, copies only what breaks the cycle. Sellar's disciplines
# are explicit, so a coupling has no state, and SAND builds IDF's graph: the optimiser owns a
# copy `ŷ_i` and holds `ŷ_i = y_i` where Eq. 2 has it own `y_i` and hold `y_i = Y_i`. AAO
# (Eq. 1) owns both, so it is written out: each discipline's output becomes its response
# `Y_i`, the optimiser owns the couplings and their copies, and holds the residuals `y_i = Y_i`
# and the consistency `ŷ_i = y_i`.

def sand(base): return base + flat.sand('opt', cx.Jacobi()) + fold(SYSTEM)
def idf(base):  return base + flat.idf('opt', cx.Jacobi()) + fold(SYSTEM)
def mdf(base):  return base + flat.mdf('opt') + fold(SYSTEM)


def aao(base):
    Y1, Y2 = Response()(y1), Response()(y2)
    return (base
            # each discipline reads the optimiser's targets, and computes its response
            + Cut(y2, (D1_NODE,), cx.Copy()) + Cut(y1, (D2_NODE,), cx.Copy())
            + Rename(D1_NODE, ((y1, Y1),)) + Rename(D2_NODE, ((y2, Y2),))
            # the declared optimiser holds the consistency and the residuals, takes every
            # requirement and both terms, and owns the couplings and their copies as well
            + cx.Hold(SYSTEM, ((y1_hat, y1), (y2_hat, y2), (y1, Y1), (y2, Y2)))
            + combine(SYSTEM, MIN_F1_NODE, MIN_F2_NODE, G1_NODE, G2_NODE, *BOUND_NODES.values())
            + Undetermine(SYSTEM)
            + Determine(SYSTEM, (z1, z2, x1, y1_hat, y2_hat, y1, y2))
            + fold(SYSTEM))


# ---------------------------------------------------------------- CO1, CO2 (Eqs. 9-10, Fig. 9)
#
# Collaborative optimisation, the preset. Each subproblem lists its discipline and constraint
# (and subproblem 1 `x1` with its bound); `F1`, `F2` and the terms stay with the system
# subproblem, which owns `z` and its own copies of `x1`, `y1`, `y2` (the targets), and minimises
# `f` at them. Each subproblem owns its own copy of `z` and minimises its inconsistency `J_i`
# with the system subproblem (`squared_norm`) under its own constraint. CO2's system subproblem
# holds each `J*_i = 0`; CO1's each consistency on its own, more equalities than unknowns, as
# Martins & Lambe warn.

CO_PARTS = (flat.part('subproblem_1', ('D1', 'G1'), ('x1',),
                      (cx.require('G1'), cx.N['bounds']['x1'])),
            flat.part('subproblem_2', ('D2', 'G2'), (), (cx.require('G2'),)))


def co(base, version: int = 2):
    return base + flat.co(CO_PARTS, 'opt', relaxing=cx.Penalising(squared_norm), version=version,
                          scalarising=FOLD)


# ---------------------------------------------------------------- IPD, EPD (Eqs. 20-21, Fig. 14)
#
# Penalty decomposition. Nested: the system subproblem owns `z` and the targets `ŷ` and
# minimises the subproblems' penalties `Σ Φ*_i`, held only to the bounds of `z`, its own
# variables. Each subproblem owns its own copy of `z` (and `x1`) and minimises `f_i + Φ_i`
# under its own constraint. IPD's `Φ_i` is a quadratic penalty, relaxed into each subproblem
# over its consistencies and into the system subproblem over all of them: the same sum, the
# penalty being one per pair. EPD's `Φ_i` is an L1 one over elastic parts, each consistency the
# difference `plus − minus` of two non-negative unknowns, so its subproblems own more than
# their copies, and the system subproblem minimises each `Φ_i` as its subproblem computes it.

def ipd(base):
    every = CONSISTENCY['D1'] + CONSISTENCY['D2']
    return (base
            # 1. the system subproblem's targets read in place of the couplings, each
            #    subproblem's own copy of z
            + Cut(y2, (D1_NODE,), cx.Copy())
            + Cut(y1, (D2_NODE,), cx.Copy())
            + Cut(z1, (D1_NODE,), cx.Local(SUBPROBLEM_1)) + Cut(z2, (D1_NODE,), cx.Local(SUBPROBLEM_1))
            + Cut(z1, (D2_NODE,), cx.Local(SUBPROBLEM_2))
            + Cut(z2, (D2_NODE, F2_NODE), cx.Local(SUBPROBLEM_2))
            # 2. each requirement and term into the problem owning its variables; each
            #    problem's penalty
            + combine(SYSTEM, BOUND_NODES['z1'], BOUND_NODES['z2'])
            + problem(SUBPROBLEM_1, G1_NODE, BOUND_NODES['x1'], MIN_F1_NODE)
            + problem(SUBPROBLEM_2, G2_NODE, MIN_F2_NODE)
            + PENALTY(SYSTEM, place('opt'), every, ())
            + PENALTY(SUBPROBLEM_1, place('subproblem_1'), CONSISTENCY['D1'], ())
            + PENALTY(SUBPROBLEM_2, place('subproblem_2'), CONSISTENCY['D2'], ())
            # 3. the subproblems, then the system subproblem solving them in every evaluation;
            #    each subproblem's term and penalty folded
            + Undetermine(SYSTEM)
            + Determine(SUBPROBLEM_1, (z1_copy1, z2_copy1, x1))
            + Determine(SUBPROBLEM_2, (z1_copy2, z2_copy2))
            + Determine(SYSTEM, (z1, z2, y1_hat, y2_hat))
            + Nest(SUBPROBLEM_1, SYSTEM) + Nest(SUBPROBLEM_2, SYSTEM)
            + fold(SUBPROBLEM_1) + fold(SUBPROBLEM_2))


def epd(base):
    own = {'D1': ('subproblem_1', (z1_copy1, z2_copy1, x1)),
           'D2': ('subproblem_2', (z1_copy2, z2_copy2))}
    subproblems, penalties, determines, phis = [], [], [], []
    for d, (name, copies) in own.items():
        sub, pairs = flat.node(name), CONSISTENCY[d]
        phi = place(cx.discrepancy(name))
        parts = [(ElasticPlus()(place(f'{d}_{k}')), ElasticMinus()(place(f'{d}_{k}')))
                 for k in range(len(pairs))]
        gaps  = tuple(ElasticResidual()(place(f'{d}_{k}')) for k in range(len(pairs)))
        elastic = tuple(v for pm in parts for v in pm)
        holds = (*(cx.Relation(g, None, cx.Eq) for g in gaps),
                 *(cx.Relation(None, v, cx.Le) for v in elastic))
        subproblems.append(insert(sub, condition(holds, (cx.Objective(phi, cx.Min),))))
        penalties.append(insert(flat.node(cx.discrepancy(name)), function_node(
            l1_penalty_with_barrier,
            (weight, barrier, *(v for (a, b), (p, m) in zip(pairs, parts) for v in (a, b, p, m))),
            (phi, *gaps))))
        determines.append(Determine(sub, (*copies, *elastic)))
        phis.append(phi)
    penalties_held = flat.node('penalties')
    return (base
            # 1. as IPD's
            + Cut(y2, (D1_NODE,), cx.Copy())
            + Cut(y1, (D2_NODE,), cx.Copy())
            + Cut(z1, (D1_NODE,), cx.Local(SUBPROBLEM_1)) + Cut(z2, (D1_NODE,), cx.Local(SUBPROBLEM_1))
            + Cut(z1, (D2_NODE,), cx.Local(SUBPROBLEM_2))
            + Cut(z2, (D2_NODE, F2_NODE), cx.Local(SUBPROBLEM_2))
            # 2. the subproblems' penalties the system subproblem minimises, each subproblem
            #    and its penalty functions; each requirement and term into the problem owning
            #    its variables
            + insert(penalties_held, condition(objectives=tuple(cx.Objective(p, cx.Min) for p in phis)))
            + subproblems[0] + penalties[0] + subproblems[1] + penalties[1]
            + combine(SYSTEM, penalties_held, BOUND_NODES['z1'], BOUND_NODES['z2'])
            + combine(SUBPROBLEM_1, G1_NODE, BOUND_NODES['x1'], MIN_F1_NODE)
            + combine(SUBPROBLEM_2, G2_NODE, MIN_F2_NODE)
            # 3. the subproblems, then the system subproblem solving them in every evaluation;
            #    every problem's objectives folded
            + Undetermine(SYSTEM)
            + determines[0] + determines[1]
            + Determine(SYSTEM, (z1, z2, y1_hat, y2_hat))
            + Nest(SUBPROBLEM_1, SYSTEM) + Nest(SUBPROBLEM_2, SYSTEM)
            + fold(SYSTEM) + fold(SUBPROBLEM_1) + fold(SUBPROBLEM_2))


# ---------------------------------------------------------------- ATC (Eqs. 18-19, Fig. 13)
#
# Analytical target cascading with a quadratic penalty, the preset. Each subproblem lists its
# discipline, its term and its constraint (and subproblem 1 `x1` with its bound); the system
# subproblem keeps the bounds of `z` and no term (`f0 = 0`, no `c0`, so no `Φ0`). The system
# subproblem and the subproblems are solved in turn (Algorithm 7), so the top is a fixed point
# owning copies of what the subproblems read of the system subproblem, the problems inside it.
# The system subproblem owns `z` and its own copies of `y1`, `y2` (the targets) and minimises
# its penalty over every consistency; each subproblem owns its own copy of `z` and minimises
# `f_i + Φ_i` under its own constraint. The weight's update is the example's (`run_staged`).

ATC_PARTS = (flat.part('subproblem_1', ('D1', 'F1', 'G1'), ('x1',),
                       (cx.require('G1'), cx.N['bounds']['x1'], 'min_f1')),
             flat.part('subproblem_2', ('D2', 'F2', 'G2'), (), (cx.require('G2'), 'min_f2')))


def atc(base):
    return base + flat.atc(ATC_PARTS, 'opt', relaxing=PENALTY, scalarising=FOLD)


# ---------------------------------------------------------------- ALC (Tosserams et al. 2008, Eqs. 17-20, 24)
#
# Augmented Lagrangian coordination, distributed variant (Section 4), the preset. No master
# problem: the linking variables `z1, z2` go to subsystem 1 (they are its, and Sellar's bounds
# on them with it), and each subsystem owns its own copy of each linking variable it reads and
# does not own: subsystem 1 its copy `y2^(1)`, subsystem 2 its copies `z^(2)` and `y1^(2)`.
# Each subproblem minimises its objective term plus the augmented Lagrangian penalty
# `φ = vᵀc + ‖w ∘ c‖²` on every consistency `c = copy − original` (Eq. 20), and holds its own
# constraint and bounds. Sellar has no `f0`, `g0`, `h0`, so nothing else is relaxed. The
# decomposed problem is solved by Section 5's two loops, both in the graph:
#
# - inner, block coordinate descent (nonlinear Gauss-Seidel): a fixed point over the two
#   subproblems, owning copies of what subproblem 1 reads of subproblem 2;
# - outer, the method of multipliers (Eq. 24): a fixed point owning the vector `v` of
#   multiplier estimates, holding `v = v⁺` where `v⁺ = v + 2 w² c` at the inner loop's answer,
#   the inner loop nested in it. Its Picard iteration is that update.
#
# The weight `w` is an input, fixed: Eq. 25 raises it only when `c` does not fall fast enough,
# which needs the previous outer iteration's `c`, and the method of multipliers converges for a
# fixed weight large enough. Tosserams et al. write `c` as subsystem 1's value against
# subsystem 2's; here it is each copy against its original, so `v` has the opposite sign on the
# consistencies subsystem 1 copies.

ALC_PARTS = (flat.part('subproblem_1', ('D1', 'F1', 'G1'), ('x1',),
                       (cx.require('G1'), cx.N['bounds']['x1'], cx.N['bounds']['z1'],
                        cx.N['bounds']['z2'], 'min_f1')),
             flat.part('subproblem_2', ('D2', 'F2', 'G2'), (), (cx.require('G2'), 'min_f2')))

MULTIPLIERS = Multiplier()(place('c'))


def alc(base):
    return base + flat.alc(
        ALC_PARTS, 'opt', relaxing=cx.Penalising(augmented_lagrangian, (weight, MULTIPLIERS)),
        update=cx.MultiplierUpdating(multiplier_update, MULTIPLIERS, flat.node('multipliers'),
                                     (weight,)),
        scalarising=FOLD)


# ---------------------------------------------------------------- QSD (Eqs. 23-24, Fig. 16)
#
# Quasi-separable decomposition, `D1` its only discipline: `D2` has no local design variable,
# so it is the system level's, `f2` and `g2` its system terms, and `y2` is not copied. Nested:
# the system subproblem owns `z`, the target `ŷ1` and the budget `b1`, minimises `f2 + b1` (the
# term and the budget, folded) and holds `g2 ≤ 0` and `0 ≤ s1`. The subproblem owns `x1` and its
# margin `s1`, minimises `−s1`, and holds `g1 + s1 ≤ 0`, `f1 − b1 + s1 ≤ 0`, `x1`'s bounds
# loosened alike (`s1 ≤ x1`, `x1 + s1 ≤ 10`), and `ŷ1 = y1`, its margins one node ("Discipline
# i Functions"). Every local constraint is held through the margin (Eq. 24: `c_ik − s_i ≥ 0`),
# `x1`'s bounds included, so the subproblem is feasible at every system point although
# `ŷ1 = y1` fixes `x1`; their declared requirements go, and the term `f1`, which the budget
# bounds. A problem reads its objective and may not read what it owns, so `−s1` is that node's
# output, as Martins & Lambe write it ("minimize −s_i").

def qsd(base):
    b1, s1 = Budget()(place('D1')), Margin()(place('D1'))
    g1_loose, f1_loose, x1_loose = Loosened()(g1), Loosened()(f1), Loosened()(x1)
    upper_x1 = place(cx.upper('x1'))
    objective_1 = SubproblemObjective()(place('subproblem_1'))
    margin, budget = flat.node('margin'), flat.node('budget')
    return (base
            # 1. the system subproblem's target read in place of the coupling; the
            #    requirements the margins replace go, and the term the budget bounds
            + Cut(y1, (D2_NODE,), cx.Copy())
            + Delete((MIN_F1_NODE, G1_NODE, BOUND_NODES['x1']))
            # 2. the margin the system subproblem holds and the budget it minimises, the
            #    subproblem and its margins; each requirement into the problem owning its
            #    variables
            + insert(margin, condition((cx.Relation(None, s1, cx.Le),)))
            + insert(budget, condition(objectives=(cx.Objective(b1, cx.Min),)))
            + insert(SUBPROBLEM_1, condition(
                (cx.Relation(g1_loose, None, cx.Le), cx.Relation(f1_loose, None, cx.Le),
                 cx.Relation(s1, x1, cx.Le), cx.Relation(x1_loose, upper_x1, cx.Le),
                 cx.Relation(y1_hat, y1, cx.Eq)),
                (cx.Objective(objective_1, cx.Min),), (y1_hat, upper_x1)))
            + insert(flat.node('margins_1'), function_node(
                qsd_margins, (g1, f1, b1, x1, s1), (g1_loose, f1_loose, x1_loose, objective_1)))
            + combine(SYSTEM, margin, G2_NODE, MIN_F2_NODE, budget,
                      BOUND_NODES['z1'], BOUND_NODES['z2'])
            # 3. the system subproblem's term and budget folded first, since it owns the
            #    budget and a problem may not read what it owns; the subproblem, then the
            #    system subproblem solving it in every evaluation
            + fold(SYSTEM)
            + Undetermine(SYSTEM)
            + Determine(SUBPROBLEM_1, (x1, s1))
            + Determine(SYSTEM, (z1, z2, y1_hat, b1))
            + Nest(SUBPROBLEM_1, SYSTEM))


# ---------------------------------------------------------------- ASO (Eqs. 25-26, Fig. 17)
#
# Asymmetric subspace optimisation, the preset: one discipline optimised inside the MDA, the
# other only analysed there. Sellar's `D2` has no local design variable, so `D1` is optimised:
# the one part, owning `x1` and holding `g1`. The system optimiser owns `z`, minimises `f`, and
# holds `g2`, the constraint of the discipline not optimised. The MDA owns the copy `ŷ1`, read
# by `D2`, and holds `ŷ1 = y1`; each MDA iteration runs `D2`, then the subproblem, each of whose
# iterations runs `D1` alone, as Martins & Lambe's Algorithm 11 runs them. The subproblem
# minimises the system optimiser's `f` with `ŷ1` fixed, where `f2` is a constant: it minimises
# `f1`, restated here for it, since the declared `min f1` is the system optimiser's.

ASO_PARTS = (flat.part('subproblem_1', ('D1', 'F1', 'G1'), ('x1',),
                       (cx.require('G1'), cx.N['bounds']['x1'], 'subproblem_1_f1')),)


def aso(base):
    return (base
            + insert(flat.node('subproblem_1_f1'), condition(objectives=(cx.Objective(f1, cx.Min),)))
            + flat.aso(ASO_PARTS, 'opt', cx.GaussSeidelOrdered((D2_NODE, SUBPROBLEM_1)),
                       scalarising=FOLD))


# ---------------------------------------------------------------- BLISS-2000 (Eqs. 16-17, Fig. 12)
#
# NOT THE SAME METHOD. Published BLISS-2000 exchanges surrogate models of the subproblem
# optima, and Martins & Lambe call it equivalent only "provided the weighting coefficients
# accurately capture the influence of the coupling variables on the objective". This plan
# solves the subproblems exactly instead of through surrogates, and Sellar's `D2`, with no
# local design variable, has no subproblem: it is evaluated at the system subproblem, which
# holds its `g2`. Nested: the system subproblem owns `z`, the targets `ŷ` and the weight `w1`,
# minimises `f` at the subproblem's optimum, and holds `ŷ_i = y_i`, the link its targets are
# cut with. The subproblem owns `x1`, minimises `w1 · y1`, and holds `g1`.

def bliss2000(base):
    w1, objective_1 = Weight()(place('D1')), SubproblemObjective()(place('subproblem_1'))
    held = flat.node('consistency')
    return (base
            # 1. the system subproblem's targets read in place of the couplings, held equal to
            #    them by the link that owns them
            + cx.LinkCut((Cut(y2, (D1_NODE,), cx.Copy()), Cut(y1, (D2_NODE,), cx.Copy())), held)
            # 2. the subproblem and its weighted response; each requirement and term into the
            #    problem owning its variables
            + combine(SYSTEM, MIN_F1_NODE, MIN_F2_NODE, G2_NODE,
                      BOUND_NODES['z1'], BOUND_NODES['z2'])
            + insert(SUBPROBLEM_1, condition(objectives=(cx.Objective(objective_1, cx.Min),)))
            + insert(flat.node('weighted_1'), function_node(multiply, (w1, y1), (objective_1,)))
            + combine(SUBPROBLEM_1, G1_NODE, BOUND_NODES['x1'])
            # 3. the subproblem, then the system subproblem, owning the weight too and taking
            #    the link with its targets, solving it in every evaluation; its terms folded
            + Undetermine(SYSTEM)
            + Determine(SUBPROBLEM_1, (x1,))
            + Determine(SYSTEM, (z1, z2, w1))
            + combine(SYSTEM, held)
            + Nest(SUBPROBLEM_1, SYSTEM)
            + fold(SYSTEM))


# ---------------------------------------------------------------- how each plan runs
#
# Whether the system subproblem takes finite differences (it reads a nested constrained
# solve), where the run starts if not at `START`, the starts of the unknowns `START` does not
# hold, the inputs a plan adds, the outer loop of a penalty method, and how close the answer
# must come. Every copy starts where what it copies does, and every fold weighs its objectives
# equally (`sellar_helpers.values_of`).

@dataclasses.dataclass(frozen=True)
class Run:
    differences : bool = False
    '''Whether the system subproblem's SLSQP takes finite differences.'''
    starts : dict = dataclasses.field(default_factory=dict)
    inputs : dict = dataclasses.field(default_factory=dict)
    tol : float = 1e-4
    strict : bool = True
    '''Whether a nested subproblem that does not converge stops the run.'''
    system_strict : bool = True
    '''Whether a system subproblem that does not meet its own convergence test stops the
    run.'''
    system_tol : float = 1e-7
    '''The system subproblem's SLSQP tolerance.'''
    stages : tuple[dict, ...] = ()
    '''A penalty method's outer loop: the inputs of each stage, each run warm-started from the
    last.'''
    names : dict = dataclasses.field(default_factory=dict)
    '''How the drawing writes a name this plan means differently.'''
    note : str = ''
    '''What the overview says beside its result.'''
    state : dict = dataclasses.field(default_factory=dict)
    '''Where the run starts, over `START`.'''

    @property
    def solvers(self) -> dict:
        return dict(differences=self.differences, strict=self.strict,
                    system_strict=self.system_strict, system_tol=self.system_tol)

    def answer(self, model):
        '''`model` run as this says: its answer at each of the optimum's names.'''
        return run_staged(model, state=self.state, starts=self.starts, inputs=self.inputs,
                          stages=self.stages, **self.solvers)

    def xdsm(self, model):
        '''`model`'s XDSM, with the solvers this runs it with.'''
        return xdsm(model, self.names, **self.solvers)


# WORKAROUND(FR-12): the outer loops as data, run outside the graph.
WEIGHTS = tuple({weight: w} for w in (1.0, 10.0, 100.0, 1000.0, 10000.0))
'''Martins & Lambe's weight update (Algorithms 7, 8): the weight raised tenfold per stage.'''

BARRIERS = tuple({barrier: mu} for mu in (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6))
'''EPD's barrier on its elastic variables, lowered tenfold per stage, its weight fixed.'''

ELASTIC_STARTS = {v: 1.0 for d in ('D1', 'D2') for k in range(3)
                  for v in (ElasticPlus()(place(f'{d}_{k}')), ElasticMinus()(place(f'{d}_{k}')))}

CO_NAMES = {'^discrepancy.subproblem_1': 'J_1', '^discrepancy.subproblem_2': 'J_2'}
'''CO's discrepancies are its inconsistencies.'''


RUNS = {
    'SAND':       Run(),
    'IDF':        Run(),
    'AAO':        Run(),
    'MDF':        Run(),
    'CO1':        Run(True, tol=1e-3, names=CO_NAMES),
    'CO2':        Run(True, tol=2e-3, names=CO_NAMES),
    'IPD':        Run(True, tol=5e-3, stages=WEIGHTS),
    'EPD':        Run(True, ELASTIC_STARTS, {weight: 10.0}, tol=1e-3, stages=BARRIERS,
                      names={'^weighted.opt': r'\Sigma\Phi'}),
    'ATC':        Run(False, tol=1e-3, stages=WEIGHTS),
    'ALC':        Run(False, {MULTIPLIERS: jnp.zeros(4)}, {weight: 1.0}, names=ALC_NAMES,
                      note='weight fixed at 1; the multipliers are updated in the graph'),
    'QSD':        Run(True, {Budget()(place('D1')): 4.0, Margin()(place('D1')): 0.0},
                      tol=1e-3, system_strict=False,
                      names={'^weighted.opt': r'f_2 + b_1',
                             '^subproblemobjective.subproblem_1': r'-s_1'},
                      note='system subproblem stopped at its iteration limit'),
    'ASO':        Run(True, tol=1e-3, state={'z1': 3.0, 'z2': 1.0},
                      note='started from z = (3, 1)'),
    'BLISS-2000': Run(True, {Weight()(place('D1')): 1.0}, tol=1e-3,
                      names={'^subproblemobjective.subproblem_1': r'w_1 y_1'},
                      note='subproblems solved exactly, without surrogates'),
}
'''Each plan by its name, and how it runs.'''
