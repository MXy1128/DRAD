"""Common physical score and bounded model-score fusion."""
import numpy as np


def physical_scores(train, validation, test):
    def channels(part):
        loss = (part.feeder_input_kw - part.metered_load_kw).abs()
        return np.column_stack([loss, -part.max_voltage_pu])

    observed = channels(train)
    median = np.median(observed, axis=0)
    iqr = np.maximum(np.diff(np.quantile(observed, [.25, .75], axis=0), axis=0)[0], 1e-8)
    return tuple(((channels(part) - median) / iqr).max(axis=1) for part in (validation, test))


def fuse_scores(physical, validation_model, test_model):
    center = np.median(validation_model)
    scale = max(np.quantile(validation_model, .75) - np.quantile(validation_model, .25), 1e-8)
    return tuple(phys + .2 * np.tanh((model - center) / scale)
                 for phys, model in zip(physical, (validation_model, test_model)))
