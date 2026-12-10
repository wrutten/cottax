'''
Sellar (Sellar, Batill & Renaud 1996) and what running its architectures takes: the base every
plan starts from; for the plans written out op by op, the names of what they insert, the nodes
they insert and the bodies of their functions; how a plan is drawn; a finite-difference Jacobian
for a system subproblem over nested constrained solves; and running a plan against the
literature's optimum. `distributed_architectures_i.ipynb` writes out every plan and runs it.
'''

import dataclasses

import jax.numpy as jnp

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import flat
from cottax.consumers.visualization.interface_types import Around
from cottax.consumers.visualization.latex import LatexFormatter
from cottax.consumers.visualization.latex.xdsm import LATIN_MODERN
from cottax.core import ConditionalNode, FunctionalNode, Mint, mint_of
from cottax.core.frozen import OrderedMap
from cottax.core.plan import Insert
from cottax.core.realisation import implemented


# ---------------------------------------------------------------- the base
#
# Sellar declared as Martins & Lambe (2013, Eq. 1) state the MDO problem: the two disciplines;
# the objective as its discipline terms, each minimised by a condition of its own; each design
# constraint and the bounds of each design variable a requirement of its own; one optimiser,
# bare, whose unknowns are the design variables. Nothing in it chooses an architecture, so
# every plan, monolithic or distributed, starts from `sellar()`; how the terms are summed is the
# plan's (its fold). `D2` takes `√|y1|`, Sellar's form in GEMSEO and OpenMDAO, defined for
# every target `ŷ1` an optimiser may try.

@flat.function('y1')
def D1(z1, z2, x1, y2):
    return z1**2 + z2 + x1 - 0.2 * y2


@flat.function('y2')
def D2(z1, z2, y1):
    return jnp.sqrt(jnp.abs(y1)) + z1 + z2


@flat.function('f1')
def F1(x1, y1):
    return x1**2 + y1


@flat.function('f2')
def F2(z2, y2):
    return z2 + jnp.exp(-y2)


@flat.inequality_constraint('g1')
def G1(y1):
    return 1.0 - y1 / 3.16


@flat.inequality_constraint('g2')
def G2(y2):
    return y2 / 24.0 - 1.0


BOUNDS = {'z1': (-10.0, 10.0), 'z2': (0.0, 10.0), 'x1': (0.0, 10.0)}
'''Each design variable's `(lo, hi)`.'''


# WORKAROUND(FR-8): a constraint over a place nothing wraps, written by hand with its values.
def bound(name: str, lo: float, hi: float) -> tuple[cx.RelationalCondition, dict]:
    '''`lo <= x <= hi` as a requirement of its own, so it goes wherever `x` does, and the
    values it reads: a side of zero is no place, any other a place minted at `^lower` or
    `^upper`.'''
    x, given = flat.place(name), {}
    def side(value, purpose):
        if value == 0:
            return None
        at = flat.place(purpose(name))
        given[at] = value
        return at
    low, high = side(lo, cx.lower), side(hi, cx.upper)
    requirement = ConditionalNode(cx.RelationalCondition(
        (cx.Relation(low, x, cx.Le), cx.Relation(x, high, cx.Le)), (), (),
        tuple(p for p in (low, high) if p is not None)))
    return requirement, given


def sellar() -> cx.Declared:
    '''Sellar as declared: the models, the requirements, the optimiser at `opt` over `z1`,
    `z2`, `x1`, relating nothing, and the objective's terms minimised beside it at `min_f1`
    and `min_f2`. An architecture combines into the optimiser what its design reaches.'''
    bounds = {name: bound(name, *pair) for name, pair in BOUNDS.items()}
    model  = flat.declare(D1, D2, F1, F2, G1, G2, {
        'opt': flat.satisfy(design=tuple(BOUNDS)),
        'min_f1': flat.optimise(design=(), minimise='f1'),
        'min_f2': flat.optimise(design=(), minimise='f2'),
        'bounds': {name: r for name, (r, _) in bounds.items()}})
    return model.using({at: v for _, given in bounds.values() for at, v in given.items()})


OPTIMUM = {'f': 3.18339, 'z1': 1.97764, 'z2': 0.0, 'x1': 0.0, 'y1': 3.16, 'y2': 3.75528}
'''The literature's optimum.'''

LOCAL = {'f': 4.13076, 'z1': -1.71714, 'z2': 0.13846, 'x1': 0.11276, 'y1': 3.16, 'y2': 0.19895}
'''Sellar's other local minimum, where MDF stays when started there.'''

START = {'z1': 5.0, 'z2': 2.0, 'x1': 1.0, 'y1': 1.0, 'y2': 1.0}
'''One state every plan starts from: a copy's start is read at what it copies, a problem's
own copy's (`Local`) as well.'''


# ---------------------------------------------------------------- the names the plans write
#
# Sellar's places and nodes, as the base declares them, and every name an architecture
# derives. A derived name is a `Mint`, a purpose by its class, worn by the name it is derived
# from. cottax ships `Copy`, one copy per variable, and `Local(owner)`, a problem's own copy,
# one per problem; the presets name what they insert with the shipped `Discrepancy`,
# `Weighted` and `Updated`. The mints below name what the written-out plans insert.

class Response(Mint):
    '''What a discipline computes for a coupling the optimiser owns, AAO's `Y_i`.'''

class SubproblemObjective(Mint):
    '''What a problem minimises, where it is no declared term: QSD's `−s_1`, BLISS-2000's
    `w_1 y_1`.'''

class Weight(Mint):
    '''A weight: a penalty's, or BLISS-2000's on a discipline's response.'''

class Budget(Mint):
    '''The budget the system subproblem gives a discipline's objective term, QSD's `b_i`.'''

class Margin(Mint):
    '''A subproblem's constraint margin, QSD's `s_i`.'''

class Loosened(Mint):
    '''A constraint loosened by the margin, QSD's `c_i + s_i` and `f_i − b_i + s_i`.'''

class ElasticPlus(Mint):
    '''The positive part of an elastic consistency, EPD's.'''

class ElasticMinus(Mint):
    '''The negative part of an elastic consistency, EPD's.'''

class ElasticResidual(Mint):
    '''A consistency less its elastic split, `(a − b) − (plus − minus)`, held at zero (EPD).'''

class Barrier(Mint):
    '''The barrier on the elastic variables, lowered in EPD's outer loop.'''


place = flat.place
z1, z2, x1, y1, y2, f1, g1 = map(place, ('z1', 'z2', 'x1', 'y1', 'y2', 'f1', 'g1'))
D1_NODE, D2_NODE, F2_NODE = map(flat.node, ('D1', 'D2', 'F2'))
G1_NODE, G2_NODE = flat.node(cx.require('G1')), flat.node(cx.require('G2'))
MIN_F1_NODE, MIN_F2_NODE = flat.node('min_f1'), flat.node('min_f2')
BOUND_NODES = {k: flat.node(cx.N['bounds'][k]) for k in BOUNDS}
SYSTEM = flat.node('opt')
'''The declared optimiser: a monolithic architecture's one optimiser, a distributed one's
system subproblem.'''
SUBPROBLEM_1, SUBPROBLEM_2 = flat.node('subproblem_1'), flat.node('subproblem_2')

z1_copy1, z2_copy1 = cx.Local(SUBPROBLEM_1)(z1), cx.Local(SUBPROBLEM_1)(z2)
z1_copy2, z2_copy2 = cx.Local(SUBPROBLEM_2)(z1), cx.Local(SUBPROBLEM_2)(z2)
y1_hat, y2_hat = cx.Copy()(y1), cx.Copy()(y2)
barrier = Barrier()(place('mu'))

CONSISTENCY = {'D1': ((z1_copy1, z1), (z2_copy1, z2), (y1_hat, y1)),
               'D2': ((z1_copy2, z1), (z2_copy2, z2), (y2_hat, y2))}
'''Each subproblem's consistency with the system subproblem: its copies of `z`, and the
system subproblem's target against its response.'''


# ---------------------------------------------------------------- how the drawings write names
#
# The drawings set names in LaTeX in Martins & Lambe's notation, as the graph paper's figures
# do: a declared name as it stands (`z1` is `z_1`), a copy with a hat over its letter alone
# (`\hat{y}_1`), a subproblem's own copy with its index (`\hat{z}_1^{(1)}`), a fixed point's
# copy of what the subproblems read with a prime (`z_1^\prime`), a start with `(0)`, a bound
# with `L` or `U`, and every name an architecture adds by its symbol. A problem is named by its
# kind (`Opt`, `Opt_i`, `FP`), a requirement by the relation it holds (`g_1 \leq 0`), a
# problem's own objective by its formula, an inserted function by what it computes. Every
# drawing types a condition node's reads in slots (`min`, `≤ 0`, `= 0`), as the paper's
# figures do.

def copy_names(*copies: tuple[str, str, str]) -> dict[str, str]:
    '''Each copy `(spelling, body, superscript)` drawn as `body^{superscript}`, and its start
    with `(0)` added to the superscript.'''
    names = {}
    for spelled, body, sup in copies:
        names[spelled] = f'{body}^{{{sup}}}' if sup else body
        names[f'^start.{spelled}'] = f'{body}^{{{sup + "," if sup.startswith("(") else sup}(0)}}'
    return names


COPIES = copy_names(
    *((f'^local[subproblem_{i}].z{k}', rf'\hat{{z}}_{k}', f'({i})') for i in (1, 2) for k in (1, 2)),
    *((f'^local[opt].{v}', rf'\hat{{{v[0]}}}_{v[1]}', '') for v in ('x1', 'y1', 'y2')),
    *((f'^copy.y{k}', rf'\hat{{y}}_{k}', '') for k in (1, 2)),
    *((f'^copy.z{k}', f'z_{k}', r'\prime') for k in (1, 2)),
    *((f'^copy.^local[opt].y{k}', rf'\hat{{y}}_{k}', r'\prime') for k in (1, 2)),
)
'''Every copy a plan draws, and its start: a subproblem's own copy of `z` with its index, the
system subproblem's (its targets) and an MDA's with a hat alone, and a fixed point's copy of what
the subproblems read with a prime.'''


NAMES = {
    'opt': r'\text{Opt}', 'subproblem_1': r'\text{Opt}_1', 'subproblem_2': r'\text{Opt}_2',
    '^require.G1': r'g_1 \,\leq\, 0', '^require.G2': r'g_2 \,\leq\, 0',
    'bounds.z1': r'z_1^L \,\leq\, z_1 \,\leq\, z_1^U',
    'bounds.z2': r'0 \,\leq\, z_2 \,\leq\, z_2^U',
    'bounds.x1': r'0 \,\leq\, x_1 \,\leq\, x_1^U',
    'min_f1': r'\min f_1', 'min_f2': r'\min f_2', '^closure.D1': r'\text{FP}',
    '^discrepancy.opt': r'\Sigma\Phi',
    '^discrepancy.subproblem_1': r'\Phi_1', '^discrepancy.subproblem_2': r'\Phi_2',
    '^weighted.opt': 'f',
    '^weighted.subproblem_1': r'f_1 + \Phi_1', '^weighted.subproblem_2': r'f_2 + \Phi_2',
    '^weights.opt': r'\lambda',
    '^weights.subproblem_1': r'\lambda_1', '^weights.subproblem_2': r'\lambda_2',
    'margins_1': 'S_1', 'weighted_1': r'w_1 y_1',
    '^response.y1': 'Y_1', '^response.y2': 'Y_2',
    '^weight.D1': 'w_1', '^barrier.mu': r'\mu',
    '^budget.D1': 'b_1', '^margin.D1': 's_1',
    '^loosened.g1': r'\bar{g}_1', '^loosened.f1': r'\bar{f}_1', '^loosened.x1': r'\bar{x}_1',
    **{f'^{part}.D{i}_{k}': f'{symbol}_{{{i},{k + 1}}}'
       for part, symbol in (('elasticplus', 'p'), ('elasticminus', 'n'),
                            ('elasticresidual', 'r'))
       for i in (1, 2) for k in range(3)},
    **COPIES,
}
'''Each name drawn outright, by its plain spelling. A fold is named by what it computes at equal
weights, its weights `λ`. A plan whose own objectives differ says so in its `Run.names`.'''


def formatter(names: dict[str, str] | None = None) -> LatexFormatter:
    '''The LaTeX formatter of every drawing: `NAMES` and a plan's own `names` outright (every
    copy among them, so its hat sits over the letter, not the subscript), and the notation of
    each other purpose a drawing meets over the name it stands for.'''
    return LatexFormatter({**NAMES, **(names or {})}, notation={
        type(cx.start.mint): Around(r'{}^{{(0)}}'),
        type(cx.lower.mint): Around(r'{}^L'),
        type(cx.upper.mint): Around(r'{}^U'),
    })


# ---------------------------------------------------------------- what the inserted functions compute
#
# The bodies the written-out plans give the nodes they insert; the fold and the quadratic
# penalty they share with the presets are the notebook's. One body per function block of
# Martins & Lambe's figures, so a block is one node, not a chain of arithmetic. A node calls its
# body with one argument per read, in order: its parameters, then each pair's two places,
# `copy, original, copy, original, …`.
#
# WORKAROUND(FR-10): plain bodies, where a preset would insert formulas.

def l1_penalty_with_barrier(w, mu, *quads):
    '''A subproblem's L1 penalty with a barrier on its elastic variables,
    `Φ = w · Σ (plus + minus) − mu · Σ (log plus + log minus)`, and each consistency less its
    elastic split, `(a − b) − (plus − minus)`, over `a, b, plus, minus, …` (EPD). SLSQP is no
    interior-point method and may clip an elastic variable onto its bound at zero, so the
    logarithm is taken of at least `1e-300`.'''
    a, b, plus, minus = (quads[k::4] for k in range(4))
    # WORKAROUND(FR-11): the clip, for an active-set method on a barrier.
    log = lambda v: jnp.log(jnp.maximum(v, 1e-300))
    phi = (w * sum(p + m for p, m in zip(plus, minus))
           - mu * sum(log(p) + log(m) for p, m in zip(plus, minus)))
    return (phi, *((ai - bi) - (p - m) for ai, bi, p, m in zip(a, b, plus, minus)))


def qsd_margins(g, term, budget, x, s):
    '''A subproblem's constraint, budget and upper bound loosened by its margin, and the
    margin's negative, which it minimises: `g + s`, `term − budget + s`, `x + s`, `−s` (QSD).'''
    return g + s, term - budget + s, x + s, -s


def multiply(a, b):
    '''`a · b`.'''
    return a * b


# ---------------------------------------------------------------- the nodes they insert, one at a time

def function_node(body, reads, owns):
    '''A function node's definition (not a graph operation): `body` over `reads`, owning
    `owns`.'''
    return implemented(FunctionalNode(tuple(reads), tuple(owns)), body)


def condition(relations=(), objectives=(), parameters=()):
    '''A condition node determining nothing, as a distributed plan inserts one (not a graph
    operation).'''
    return ConditionalNode(cx.RelationalCondition(
        relations=tuple(relations), objectives=tuple(objectives), owns_inside=(),
        reads_outside=tuple(parameters)))


def insert(name, node):
    '''`node` inserted at `name`: an `Insert` of one binding.'''
    return Insert(OrderedMap(((name, node),)))


def combine(into, *requirements):
    '''`requirements` combined into the condition node at `into`, which keeps its binding.'''
    return cx.Combine(into, (into, *requirements), cx.RelationalCondition)


def problem(name, *requirements):
    '''A problem at `name` made of `requirements`, determining nothing yet: one `Combine`.'''
    return cx.Combine(name, requirements, cx.RelationalCondition)


# ---------------------------------------------------------------- derivatives through a nested solve
#
# A system subproblem whose conditions are read through a nested constrained subproblem needs
# their post-optimal derivatives, which no shipped driver gives yet. Until one does, its SLSQP
# takes this forward-difference Jacobian. SLSQP asks it under `jit`, so it is written in
# `jax.numpy`; the nested solves run on the host through their callbacks.
#
# WORKAROUND(FR-6): this class, until cottax ships it in `jax_solvers`.

@dataclasses.dataclass(frozen=True)
class FiniteDifferences:
    '''A Jacobian by forward differences of `step`, for `ScipyMinimize(jacobian=...)`: a
    function of `g`, as `jax.jacfwd`, with `has_aux` as it takes it.'''

    step : float = 1e-6

    def __call__(self, g, has_aux=False):
        value = (lambda x: g(x)[0]) if has_aux else g
        def jacobian(x):
            base = value(x)
            jac = jnp.stack([(value(x + self.step * e) - base) / self.step
                             for e in jnp.eye(x.size, dtype=x.dtype)], axis=-1)
            return (jac, g(x)[1]) if has_aux else jac
        return jacobian


# ---------------------------------------------------------------- running a plan
#
# A plan is driven by the shipped solvers: SLSQP for every optimiser (the system subproblem over
# nested constrained subproblems by finite differences), Picard for a fixed point, Newton for a
# root find, each converged tightly enough for those finite differences; then run from `START`
# and whatever else a plan's own unknowns and inputs need. A penalty method runs Martins &
# Lambe's outer loop (Algorithms 7, 8): once per stage of its weight (or barrier), each run
# warm-started from the last one's answer. The loop is the example's, not the graph's: a nested
# solve cannot yet start from its previous answer. A nested subproblem that does not converge
# either stops the run (`strict`) or returns what it has: a failure cannot yet reach the system
# subproblem as a failed evaluation.
#
# WORKAROUND(FR-12): `run_staged`'s loop over the stages, outside the graph.
# WORKAROUND(FR-1): its warm start, each run from the last one's answer.
# WORKAROUND(FR-3): `strict`, the choice between the two; every plan stops the run.

def equal_weights(model: cx.Declared) -> dict:
    '''Every fold's weights, one per objective it folds, all one: the input `^weights.<the
    problem>` that a fold reads first.'''
    weights = type(cx.weights.mint)
    return {d.reads[0]: jnp.ones(len(d.reads) - 1)
            for d in model.graph.definitions_of(FunctionalNode).values()
            if d.reads and isinstance(mint_of(d.reads[0]), weights)}


def with_solvers(model: cx.Declared, differences: bool = False, strict: bool = True,
                 system_strict: bool = True, system_tol: float = 1e-7) -> cx.Declared:
    '''`model` with every problem answered by the shipped solvers, and with `differences` the
    system subproblem by SLSQP over finite differences.'''
    if differences:
        model = (model + flat.assign(SYSTEM, cx.ConstrainedMinimisation)
                 + flat.implement({SYSTEM: cx.ScipyMinimize(jacobian=FiniteDifferences(),
                                                            tol=system_tol, strict=system_strict)}))
    tight = dict(rtol=1e-12, atol=1e-12, max_steps=1000)
    return model + flat.drive(cx.ScipyMinimize(strict=strict),
                              cx.Picard(**tight), cx.Newton(**tight))


def values_of(model: cx.Declared, starts: dict, inputs: dict) -> dict:
    '''The values a run of `model` is given by name: `starts`, and `inputs` with every fold's
    weights equal.'''
    inputs = {**equal_weights(model), **inputs}
    return {key: given for key, given in ((cx.Start, starts), (cx.Inputs, inputs)) if given}


def run_once(model: cx.Declared, state: dict, starts: dict, inputs: dict, **solvers):
    '''`model` with its solvers, run from `state`, and `starts` and `inputs` by name: every
    value.'''
    return flat.run(with_solvers(model, **solvers), values_of(model, starts, inputs),
                    read_from={cx.Start: state})


def run_staged(model: cx.Declared, *, state=None, starts=None, inputs=None, stages=(),
               **solvers) -> dict[str, float]:
    '''`model` run from `START` (`state` over it), `starts` and `inputs` by name, once per
    stage of `stages` (each stage's inputs added to `inputs`, each run warm-started from the
    last one's answer: `START`'s names in `state`, and by name what `starts` holds and each
    problem's own copy, which `state` would start where its original stands); the answer at
    each of the optimum's names, as the run computes it there. Sellar's objective is declared
    as its terms, so `f` is reported as `f1 + f2`; in CO, it is computed at the system
    subproblem's targets and `x1`, `y` are the subproblems'.'''
    state, starts = {**START, **(state or {})}, dict(starts or {})
    own = tuple(p for p in model.graph.variables if isinstance(mint_of(p), cx.Local))
    for stage in stages or ({},):
        out = run_once(model, state, starts, {**(inputs or {}), **stage}, **solvers)
        state  = {name: float(out[name]) for name in START}
        starts = {u: jnp.asarray(out[u]) for u in (*starts, *own)}   # a vector unknown, ALC's `v`
    answer = {name: float(out[name]) for name in OPTIMUM if name != 'f'}
    answer['f'] = float(out['f1']) + float(out['f2'])
    return {name: answer[name] for name in OPTIMUM}


def compare(answer: dict[str, float], tol: float = 1e-4) -> str:
    '''The optimum, `answer`'s error against it, and whether every error is within `tol`.'''
    error = {k: answer[k] - OPTIMUM[k] for k in OPTIMUM}
    worst = max(abs(e) for e in error.values())
    head  = ''.join(f'{k:>11}' for k in OPTIMUM)
    ref   = ''.join(f'{v:>11.5f}' for v in OPTIMUM.values())
    row   = ''.join(f'{e:>11.1e}' for e in error.values())
    return (f'{"":8}{head}\n{"optimum":8}{ref}\n{"error":8}{row}\n'
            + (f'within {tol:g}' if worst < tol else f'off by {worst:.1e} (tolerance {tol:g})'))


@dataclasses.dataclass(frozen=True)
class Run:
    '''How a plan runs: whether the system subproblem takes finite differences (it reads a
    nested constrained solve), where the run starts if not at `START`, the starts of the unknowns
    `START` does not hold, the inputs a plan adds, the outer loop of a penalty method, and how
    close the answer must come. Every copy starts where what it copies does, and every fold
    weighs its objectives equally (`values_of`).'''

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


# ---------------------------------------------------------------- drawing a plan

XDSM_SETTINGS = dict(blocks=True, condition_slots=True, stack_inputs=True, box_scale=0.8,
                     var_box_scale=0.5, font=LATIN_MODERN)
'''The graph paper's settings for an XDSM.'''


def xdsm(model: cx.Declared, names: dict[str, str] | None = None, **solvers) -> str:
    '''`model`'s XDSM, with its solvers, so each optimiser's start comes in from Coor as in
    Martins & Lambe's figures.'''
    return cx.render_xdsm_svg(with_solvers(model, **solvers), formatter=formatter(names),
                              **XDSM_SETTINGS)


def declared_xdsm(model: cx.Declared) -> str:
    '''The declared problem's XDSM, as declared: no solver, so the optimiser is drawn tinted
    and each requirement hollow, named by the relation it holds (so without slots, which would
    repeat it), and the diagonal in the order written.'''
    return cx.render_xdsm_svg(model, formatter=formatter(), **{
        **XDSM_SETTINGS, 'condition_slots': False, 'problem_first': False})


# ---------------------------------------------------------------- the overview
#
# Each architecture's outcome, gathered as the notebook runs them: its answer, or why it failed,
# in one table.

def failure(error: Exception) -> str:
    '''Why a run failed, in one line: the solver's own message and the node it was raised at.'''
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    said  = [line for line in lines if 'converge' in line] or lines[-1:] or [type(error).__name__]
    at    = [line for line in lines if line.startswith('raised at')]
    return said[-1].split('RuntimeError: ')[-1] + (f' ({at[-1]})' if at else '')


def overview(results: dict) -> str:
    '''A Markdown table of `results`, each `(answer, tolerance, note)`, or `(None, why it
    failed, note)`.'''
    rows = ['| architecture | result | largest error | error in `f` | tolerance | note |',
            '|---|---|---|---|---|---|']
    for name, (answer, said, note) in results.items():
        if answer is None:
            rows.append(f'| {name} | failed: {said} | | | | {note} |')
            continue
        error = {k: answer[k] - OPTIMUM[k] for k in OPTIMUM}
        worst = max(abs(e) for e in error.values())
        local = max(abs(answer[k] - LOCAL[k]) for k in LOCAL) < said
        result = ('within tolerance' if worst < said else
                  'the other local minimum, f = 4.131' if local else 'off')
        rows.append(f'| {name} | {result} | {worst:.1e} | {error["f"]:+.1e} | {said:g} '
                    f'| {note} |')
    return '\n'.join(rows)
