"""Package src avec chargement paresseux des modules."""

from __future__ import annotations

from importlib import import_module


_EXPORTS: dict[str, str] = {
    # Préparation des données
    "load_and_clean": ".preprocess",
    "split_data": ".preprocess",
    "CATEGORICAL_COLS": ".preprocess",
    "NUMERIC_COLS": ".preprocess",
    "TARGET_COL": ".preprocess",

    # Feature engineering
    "build_pipeline": ".features",
    "get_feature_names": ".features",
    "preprocessor": ".features",

    # Entraînement et gestion des modèles
    "compare_models": ".train",
    "train_best_model": ".train",
    "save_model": ".train",
    "load_model": ".train",
    "MODELS": ".train",

    # Évaluation
    "evaluate": ".evaluate",
    "plot_all": ".evaluate",

    # Explicabilité SHAP
    "get_explainer": ".explain",
    "get_shap_values": ".explain",
    "plot_summary": ".explain",
    "plot_bar": ".explain",
    "plot_waterfall": ".explain",
    "get_top_factors": ".explain",

    # Prédiction
    "predict_single": ".predict",
    "predict_batch": ".predict",
    "get_default_customer": ".predict",
}


__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """Charge un module uniquement lorsqu'il est nécessaire."""

    module_name = _EXPORTS.get(name)

    if module_name is None:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )

    value = getattr(
        import_module(module_name, __name__),
        name,
    )

    globals()[name] = value

    return value