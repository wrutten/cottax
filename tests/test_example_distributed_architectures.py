'''The Sellar example (`docs/source/examples/`) against the current API: every plan
`distributed_architectures_i.ipynb` writes out, from a preset or op by op, built, driven by the
example's solvers, given its values and drawn, as the notebook runs it, without solving anything;
and, slow, MDF and each distributed preset run to the literature's optimum within its tolerance.
Whether the other plans converge is the notebook's.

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
from sellar_helpers import OPTIMUM, START, declared_xdsm, values_of, with_solvers  # noqa: E402

PRESETS = ('SAND', 'IDF', 'MDF', 'CO1', 'CO2', 'ATC', 'ALC', 'ASO')
'''The plans the notebook builds from cottax's presets, in its order.'''

WRITTEN_OUT = ('AAO', 'QSD', 'BLISS-2000', 'IPD', 'EPD')
'''The plans it writes out op by op, in its order.'''


@functools.cache
def notebook() -> tuple[dict, dict]:
    '''What the notebook's code cells define, and each plan it builds, by name: its model and how
    it runs.'''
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
    return namespace, kept


def plans() -> dict:
    '''Each plan the notebook builds, by name: its model and how it runs.'''
    return notebook()[1]


def test_the_notebook_builds_each_preset_and_each_written_out_plan():
    assert list(plans()) == [*PRESETS, *WRITTEN_OUT]


def test_the_declared_problem_draws():
    assert declared_xdsm(notebook()[0]['base']).startswith('<svg')


@pytest.mark.parametrize('name', (*PRESETS, *WRITTEN_OUT))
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
