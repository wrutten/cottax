'''The Sellar example (`docs/source/examples/`) against the current API: every plan
`distributed_architectures_i.ipynb` builds, the presets in its own cells and the written-out
plans from `distributed_architectures.py`, built, driven by the example's solvers, given its
values and drawn, as the notebook runs it, without solving anything; and, slow, MDF and each
distributed preset run to the literature's optimum within its tolerance. Whether the other plans
converge is the notebook's.

The notebook's code cells run in order as one program, with `solve` keeping each plan and how it
runs instead of running it, and nothing displayed.'''

import functools
import json
import sys
import types
from pathlib import Path

import jax
import pytest

jax.config.update('jax_enable_x64', True)
pytest.importorskip('scipy')

EXAMPLES = Path(__file__).resolve().parents[1] / 'docs' / 'source' / 'examples'
NOTEBOOK = EXAMPLES / 'distributed_architectures_i.ipynb'
sys.path.insert(0, str(EXAMPLES))

import cottax.assemblies.jax as cx                                    # noqa: E402
from cottax.assemblies.jax import flat                                # noqa: E402
from sellar_helpers import (                                           # noqa: E402
    OPTIMUM, START, declared_xdsm, sellar, values_of, with_solvers,
)
from distributed_architectures import RUNS                            # noqa: E402

PRESETS = ('SAND', 'IDF', 'MDF', 'CO1', 'CO2', 'ATC', 'ALC', 'ASO')
'''The plans the notebook builds from cottax's presets, in its order; `RUNS` holds the rest.'''


@functools.cache
def plans() -> dict:
    '''Each plan the notebook builds, by name: its model and how it runs.'''
    kept = {}
    def keep(name, model, how):
        kept[name] = (model, how)
    shown = types.ModuleType('IPython.display')
    shown.SVG = shown.Markdown = str
    shown.display = lambda *objects: None
    namespace = {'__name__': '__notebook__'}
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, 'IPython', types.ModuleType('IPython'))
        patch.setitem(sys.modules, 'IPython.display', shown)
        for cell in json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']:
            if cell['cell_type'] == 'code':
                exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), namespace)
                namespace['solve'] = keep
    return kept


def test_the_notebook_builds_each_preset_and_each_written_out_plan():
    assert list(plans()) == [*PRESETS, *RUNS]


def test_the_declared_problem_draws():
    assert declared_xdsm(sellar()).startswith('<svg')


@pytest.mark.parametrize('name', (*PRESETS, *RUNS))
def test_a_plan_builds_drives_takes_its_values_and_draws(name):
    model, how = plans()[name]
    inputs = {**how.inputs, **(how.stages[0] if how.stages else {})}
    flat.valued(with_solvers(model, **how.solvers), values_of(model, how.starts, inputs),
                read_from={cx.Start: {**START, **how.state}})
    assert how.xdsm(model).startswith('<svg')


@pytest.mark.slow
@pytest.mark.parametrize('name', ('MDF', 'CO2', 'ATC', 'ALC', 'ASO'))
def test_mdf_and_each_distributed_preset_reach_the_optimum(name):
    '''CO1 is left out: its system subproblem holds more equalities than it has unknowns, which
    SLSQP refuses, as Martins & Lambe warn.'''
    model, how = plans()[name]
    answer = how.answer(model)
    assert {k: abs(answer[k] - OPTIMUM[k]) < how.tol for k in OPTIMUM} == {k: True for k in OPTIMUM}
