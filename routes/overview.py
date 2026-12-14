"""
routes/overview.py
==================
Rota inicial (`/`): resumo executivo da base e dicionário de metadados.
"""

from __future__ import annotations

from flask import Flask, render_template

from src.data_prep import DATA_DICTIONARY, format_df_for_display
from src.data_store import get_clean_df, get_quality_audit, get_raw_df, get_target_variables, get_teams


def register(app: Flask) -> None:
    """Registra a rota inicial `/`."""

    @app.route("/", endpoint="index")
    def index():
        """Resumo da base de dados e dicionário de metadados."""
        raw_df = get_raw_df()
        df = get_clean_df()
        teams = get_teams()
        target_vars = get_target_variables()
        audit = get_quality_audit()
        temporal = audit.get("temporal", {})

        total_cells = df.size or 1
        summary = {
            "n_raw_rows": len(raw_df),
            "n_raw_cols": raw_df.shape[1],
            "n_rows": len(df),
            "n_cols": df.shape[1],
            "n_teams": len(teams),
            "n_games": int(df["GAME_ID"].nunique()) if "GAME_ID" in df else None,
            "n_missing": int(df.isna().sum().sum()),
            "pct_missing": df.isna().sum().sum() / total_cells * 100,
            "min_date": temporal.get("min_date"),
            "max_date": temporal.get("max_date"),
            "n_invalid_dates": temporal.get("n_invalid", 0),
        }

        dictionary = [
            {"column": col, **meta, "is_target": col in target_vars}
            for col, meta in DATA_DICTIONARY.items()
            if col in df.columns
        ]

        raw_preview = format_df_for_display(raw_df.head(8))
        preview = format_df_for_display(df.head(8))

        return render_template(
            "index.html",
            summary=summary,
            temporal=temporal,
            dictionary=dictionary,
            raw_preview_cols=raw_preview.columns.tolist(),
            raw_preview_rows=raw_preview.values.tolist(),
            preview_cols=preview.columns.tolist(),
            preview_rows=preview.values.tolist(),
            target_vars=target_vars,
        )
