"""Package src avec chargement paresseux pour préserver une image API légère."""
from __future__ import annotations

from importlib import import_module

_EXPORTS: dict[str, str] = {
    "load_and_clean": ".preprocess",
    "split_data": ".preprocess",
    "CATEGORICAL_COLS": ".preprocess",
    "NUMERIC_COLS": ".preprocess",
    "TARGET_COL": ".preprocess",
    "build_pipeline": ".features",
    "get_feature_names": ".features",
    "preprocessor": ".features",
    "compare_models": ".train",
    "train_best_model": ".train",
    "save_model": ".train",
    "load_model": ".train",
    "MODELS": ".train",
    "evaluate": ".evaluate",
    "plot_all": ".evaluate",
    "get_explainer": ".explain",
    "get_shap_values": ".explain",
    "plot_summary": ".explain",
    "plot_bar": ".explain",
    "plot_waterfall": ".explain",
    "get_top_factors": ".explain",
    "predict_single": ".predict",
    "predict_batch": ".predict",
    "get_default_customer": ".predict",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
