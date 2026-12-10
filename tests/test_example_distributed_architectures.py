'''The Sellar plans (`docs/source/examples/distributed_architectures.py`) against the
current API: every recipe in `RUNS` built, driven by the example's solvers, given its values
and drawn, as the notebook does it, without solving anything; and, slow, MDF and each
distributed preset run to the literature's optimum within its `RUNS` tolerance. Whether the
other plans converge is the notebook's.'''

import sys
from pathlib import Path

import jax
import pytest

jax.config.update('jax_enable_x64', True)
pytest.importorskip('scipy')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'docs' / 'source' / 'examples'))

import cottax.assemblies.jax as cx                                    # noqa: E402
from cottax.assemblies.jax import flat                                # noqa: E402
from sellar_helpers import (                                           # noqa: E402
    OPTIMUM, START, declared_xdsm, sellar, values_of, with_solvers,
)
from distributed_architectures import (                               # noqa: E402
    RUNS, aao, alc, aso, atc, bliss2000, co, epd, idf, ipd, mdf, qsd, sand,
)

RECIPES = {
    'SAND': sand, 'IDF': idf, 'AAO': aao, 'MDF': mdf,
    'CO1': lambda base: co(base, version=1), 'CO2': co,
    'IPD': ipd, 'EPD': epd, 'ATC': atc, 'ALC': alc, 'QSD': qsd, 'ASO': aso,
    'BLISS-2000': bliss2000,
}
'''Each plan of `RUNS` and the recipe the notebook builds it with.'''


def test_every_run_has_a_recipe():
    assert RECIPES.keys() == RUNS.keys()


def test_the_declared_problem_draws():
    assert declared_xdsm(sellar()).startswith('<svg')


@pytest.mark.parametrize('name', RUNS)
def test_a_recipe_builds_drives_takes_its_values_and_draws(name):
    how = RUNS[name]
    model = RECIPES[name](sellar())
    inputs = {**how.inputs, **(how.stages[0] if how.stages else {})}
    flat.valued(with_solvers(model, **how.solvers), values_of(model, how.starts, inputs),
                read_from={cx.Start: {**START, **how.state}})
    assert how.xdsm(model).startswith('<svg')


@pytest.mark.slow
@pytest.mark.parametrize('name', ('MDF', 'CO2', 'ATC', 'ALC', 'ASO'))
def test_mdf_and_each_distributed_preset_reach_the_optimum(name):
    '''CO1 is left out: its system subproblem holds more equalities than it has unknowns, which
    SLSQP refuses, as Martins & Lambe warn.'''
    how = RUNS[name]
    answer = how.answer(RECIPES[name](sellar()))
    assert {k: abs(answer[k] - OPTIMUM[k]) < how.tol for k in OPTIMUM} == {k: True for k in OPTIMUM}
