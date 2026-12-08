'''
The WavSets' parameter defaults, which psi evaluates as expressions: a
string default must be a quoted string (e.g., "'vowels/v5'"), or the
paradigm cannot start without saved preferences that set it.
'''
import ast
import inspect

import pytest

import psilbhb.stim.wav_set as wav_set


def string_defaults():
    for name, cls in inspect.getmembers(wav_set, inspect.isclass):
        if not issubclass(cls, wav_set.WavSet):
            continue
        for p in cls.default_parameters:
            if p.get('type', 'Parameter') == 'Parameter' and \
                    isinstance(p.get('default'), str):
                yield pytest.param(p['default'], id=f'{name}.{p["name"]}')


@pytest.mark.parametrize('default', list(string_defaults()))
def test_string_defaults_are_expressions(default):
    tree = ast.parse(default, mode='eval')
    assert isinstance(tree.body, ast.Constant)


def test_default_values_evaluates_string_defaults():
    assert wav_set.VowelSet.default_values()['sound_path'] == 'vowels/v5'
    assert wav_set.BigNat.default_values()['sound_path'] == 'BigNat/v2'
    assert wav_set.FgBgSet.default_values()['prb_bg_path'] == ''
