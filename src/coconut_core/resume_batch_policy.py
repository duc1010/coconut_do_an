import os
from copy import deepcopy

def resume_config_matches(saved, current, name):
    if saved == current:
        return True

    if os.environ.get('COCONUT_ALLOW_BATCH8_RESUME') != '1':
        return False

    if name != 'resnet50':
        return False

    if saved['batch'][name] != 2:
        return False

    if current['batch'][name] != 8:
        return False

    expected = deepcopy(saved)
    expected['batch'][name] = 8

    return expected == current
