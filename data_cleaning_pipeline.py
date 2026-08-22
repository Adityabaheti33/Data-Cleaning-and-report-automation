

import re
import numpy as np
import pandas as pd
from datetime import datetime


class DataCleaningPipeline:

    # Tokens that should be treated as "missing" no matter how they were typed
    MISSING_TOKENS = {"n/a", "na", "-", "unknown", "none", "null", "", "nan"}

    def __init__(self, source, column_config=None):
        """
        source: path to a .csv or .xlsx file, or an existing DataFrame
        column_config: optional dict describing how to treat each column, e.g.

            {
              "Quantity":   {"type": "numeric",     "fill": "median", "min_value": 0},
              "UnitPrice":  {"type": "currency",    "fill": "median", "min_value": 0},
              "OrderDate":  {"type": "date"},
              "Product":    {"type": "categorical", "fill": "mode"},
              "Category":   {"type": "categorical", "fill": "mode"},
              "Region":     {"type": "categorical", "fill": "mode"},
              "CustomerName": {"type": "text", "fill": "flag"},
              "Email":      {"type": "text",  "fill": "flag"},
            }

        If column_config is omitted, the pipeline infers reasonable
        defaults from each column's dtype.
        """
        if isinstance(source, pd.DataFrame):
            self.raw_df = source.copy()
        elif str(source).lower().endswith((".xlsx", ".xls")):
            self.raw_df = pd.read_excel(source)
        else:
            self.raw_df = pd.read_csv(source)

        self.df = self.raw_df.copy()
        self.column_config = column_config or {}
        self.log = []                # human-readable change log
        self.before_profile = None
        self.after_profile = None

    # ------------------------------------------------------------------ #
    # Logging helper
    # ------------------------------------------------------------------ #
    def _log(self, message):
        self.log.append(message)

    # ------------------------------------------------------------------ #
    # 1. Profiling
    # ------------------------------------------------------------------ #
    def profile(self, df=None):
        df = self.df if df is None else df
        missing_counts = df.isna().sum()
        # also count string-token missingness ("N/A", "unknown", etc.)
        token_missing = {}
        for col in df.select_dtypes(include="object").columns:
            token_missing[col] = df[col].astype(str).str.strip().str.lower().isin(
                self.MISSING_TOKENS
            ).sum()

        profile = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing_na": missing_counts,
            "missing_tokens": pd.Series(token_missing).reindex(df.columns).fillna(0).astype(int),
            "unique_values": df.nunique(),
        })
        profile["total_missing"] = profile["missing_na"] + profile["missing_tokens"]
        profile["pct_missing"] = (profile["total_missing"] / max(len(df), 1) * 100).round(2)
        return profile

    # ------------------------------------------------------------------ #
    # 2. Standardize text / categorical columns
    # ------------------------------------------------------------------ #
    def _normalize_missing_tokens(self):
        obj_cols = self.df.select_dtypes(include="object").columns
        for col in obj_cols:
            before_na = self.df[col].isna().sum()
            mask = self.df[col].astype(str).str.strip().str.lower().isin(self.MISSING_TOKENS)
            n_converted = mask.sum()
            self.df.loc[mask, col] = np.nan
            if n_converted:
                self._log(f"'{col}': converted {n_converted} placeholder values "
                           f"(e.g. 'N/A', 'unknown', '-') to proper missing (NaN).")

    def standardize_text(self, columns=None):
        """Trim whitespace and fix inconsistent casing for text/categorical columns."""
        columns = columns or [
            c for c in self.df.select_dtypes(include="object").columns
        ]
        for col in columns:
            cfg = self.column_config.get(col, {})
            if cfg.get("type") == "email":
                continue
            before = self.df[col].copy()
            self.df[col] = self.df[col].astype(str).str.strip()
            self.df[col] = self.df[col].where(~self.df[col].isin(["nan", "None"]), np.nan)
            changed = (self.df[col] != before).sum()
            if changed:
                self._log(f"'{col}': trimmed whitespace on {changed} values.")

    def title_case_text(self, columns):
        """
        Light-touch casing fix for free-text fields that shouldn't be forced
        into a fixed category set (e.g. customer names) but should still
        read consistently ("JOHN smith" / "john SMITH" -> "John Smith").
        """
        for col in columns:
            if col not in self.df.columns:
                continue
            before = self.df[col].copy()
            self.df[col] = self.df[col].apply(
                lambda v: v.title() if isinstance(v, str) else v
            )
            changed = ((self.df[col] != before) & before.notna()).sum()
            if changed:
                self._log(f"'{col}': normalized capitalization on {changed} free-text values "
                          f"(e.g. 'JOHN smith' -> 'John Smith').")

    def standardize_categorical(self, columns, alias_map=None):
        """
        For known categorical columns, collapse case/spacing variants into a
        single canonical label using a normalized-key match (case-insensitive,
        whitespace/punctuation-insensitive). Picks the most frequent original
        spelling as the canonical form.

        alias_map: optional {column: {raw_value_or_abbreviation: canonical_label}}
        applied first, so abbreviations like "N." -> "North" or "Access." ->
        "Accessories" are resolved before the automatic case/spacing pass.
        """
        alias_map = alias_map or {}
        for col in columns:
            if col not in self.df.columns:
                continue

            col_aliases = alias_map.get(col)
            if col_aliases:
                norm_aliases = {str(k).strip().lower(): v for k, v in col_aliases.items()}
                mapped = self.df[col].astype(str).str.strip().str.lower().map(norm_aliases)
                n_aliased = mapped.notna().sum()
                self.df[col] = mapped.where(mapped.notna(), self.df[col])
                if n_aliased:
                    self._log(f"'{col}': resolved {n_aliased} abbreviated/aliased values "
                              f"(e.g. 'N.' -> 'North') using a lookup table.")

            def norm_key(v):
                if pd.isna(v):
                    return v
                s = re.sub(r"[^a-z0-9]", "", str(v).lower())
                return s

            def is_proper_case(v):
                v = str(v)
                return v == v.title() and v == " ".join(v.split())

            def pick_canonical(s):
                counts = s.value_counts()
                # Prefer a properly-capitalized, single-spaced spelling if one exists
                # among the observed variants (e.g. "Footwear" over "FOOTWEAR"/"foot wear"),
                # tie-broken by frequency then shortest length. Falls back to the most
                # frequent raw spelling if no proper-case variant was ever seen.
                proper = [c for c in counts.index if is_proper_case(c)]
                pool = proper if proper else list(counts.index)
                top_count = counts[pool].max()
                candidates = [c for c in pool if counts[c] == top_count]
                return sorted(candidates, key=lambda v: len(str(v)))[0]

            keys = self.df[col].apply(norm_key)
            # pick most common original spelling per normalized key as canonical
            canon_map = (
                self.df.assign(_key=keys)
                .dropna(subset=[col])
                .groupby("_key")[col]
                .agg(pick_canonical)
                .to_dict()
            )
            new_col = keys.map(canon_map)
            changed = (new_col.fillna("") != self.df[col].fillna("")).sum()
            self.df[col] = new_col
            if changed:
                self._log(f"'{col}': standardized {changed} inconsistent labels "
                           f"into {self.df[col].nunique()} canonical categories.")

    # ------------------------------------------------------------------ #
    # 3. Dates
    # ------------------------------------------------------------------ #
    def standardize_dates(self, columns):
        for col in columns:
            if col not in self.df.columns:
                continue
            before_na = self.df[col].isna().sum()
            parsed = pd.to_datetime(self.df[col], errors="coerce", format="mixed")
            newly_failed = parsed.isna().sum() - before_na
            self.df[col] = parsed
            self._log(f"'{col}': parsed mixed date formats into ISO datetime "
                      f"({newly_failed} values could not be parsed and are now missing).")

    # ------------------------------------------------------------------ #
    # 4. Numeric / currency cleanup
    # ------------------------------------------------------------------ #
    def clean_numeric(self, columns, min_value=None):
        for col in columns:
            if col not in self.df.columns:
                continue
            series = self.df[col].astype(str).str.replace(r"[\$,]", "", regex=True)
            series = pd.to_numeric(series, errors="coerce")
            self.df[col] = series

            if min_value is not None:
                bad = self.df[col] < min_value
                n_bad = bad.sum()
                if n_bad:
                    self.df.loc[bad, col] = np.nan
                    self._log(f"'{col}': found {n_bad} invalid values below the allowed "
                              f"minimum ({min_value}); treated as missing pending imputation.")
            self._log(f"'{col}': stripped currency symbols/commas and coerced to numeric.")

    # ------------------------------------------------------------------ #
    # 5. Missing-value imputation
    # ------------------------------------------------------------------ #
    def fill_missing(self, strategy_map):
        """
        strategy_map: {"ColumnName": "median" | "mean" | "mode" | "flag" | <constant>}
        "flag" leaves the value missing but adds a boolean '<col>_missing' indicator column,
        which is often the right choice for identifiers like names/emails you shouldn't guess.
        """
        for col, strategy in strategy_map.items():
            if col not in self.df.columns:
                continue
            n_missing = self.df[col].isna().sum()
            if n_missing == 0:
                continue

            if strategy == "median":
                fill_value = self.df[col].median()
            elif strategy == "mean":
                fill_value = self.df[col].mean()
            elif strategy == "mode":
                fill_value = self.df[col].mode(dropna=True)
                fill_value = fill_value.iloc[0] if not fill_value.empty else None
            elif strategy == "flag":
                self.df[f"{col}_missing"] = self.df[col].isna()
                self._log(f"'{col}': {n_missing} missing values left as-is and flagged "
                          f"via new column '{col}_missing' (not safe to guess/impute).")
                continue
            else:
                fill_value = strategy  # treat as a literal constant

            if fill_value is not None:
                self.df[col] = self.df[col].fillna(fill_value)
                display_val = (
                    round(fill_value, 2) if isinstance(fill_value, float) else fill_value
                )
                self._log(f"'{col}': filled {n_missing} missing values using "
                          f"'{strategy}' strategy (value used: {display_val}).")

    # ------------------------------------------------------------------ #
    # 6. Duplicates
    # ------------------------------------------------------------------ #
    def remove_exact_duplicates(self):
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        removed = before - len(self.df)
        if removed:
            self._log(f"Removed {removed} exact duplicate rows.")
        return removed

    def resolve_duplicate_keys(self, key_column, keep="first"):
        """
        For columns that should be unique (e.g. OrderID), flags and resolves
        rows sharing the same key by keeping the first occurrence and
        recording the rest in a conflicts log for manual review.
        """
        if key_column not in self.df.columns:
            return
        dup_mask = self.df.duplicated(subset=[key_column], keep=False)
        n_conflicts = dup_mask.sum()
        if n_conflicts:
            self.conflicts = self.df[dup_mask].sort_values(key_column)
            before = len(self.df)
            self.df = self.df.drop_duplicates(subset=[key_column], keep=keep)
            removed = before - len(self.df)
            self._log(f"'{key_column}': found {n_conflicts} rows sharing a duplicate key; "
                      f"kept the '{keep}' record for each and removed {removed} conflicting "
                      f"rows (full conflict list retained in `pipeline.conflicts`).")
        else:
            self.conflicts = pd.DataFrame()

    # ------------------------------------------------------------------ #
    # Full default pipeline (sensible for most tabular business data)
    # ------------------------------------------------------------------ #
    def run(self, date_columns=None, numeric_columns=None, categorical_columns=None,
             key_column=None, fill_strategy=None, categorical_alias_map=None,
             title_case_columns=None):
        self.before_profile = self.profile(self.raw_df)

        self._normalize_missing_tokens()
        self.standardize_text()

        if title_case_columns:
            self.title_case_text(title_case_columns)

        if categorical_columns:
            self.standardize_categorical(categorical_columns, alias_map=categorical_alias_map)

        if date_columns:
            self.standardize_dates(date_columns)

        if numeric_columns:
            for col, min_val in numeric_columns.items():
                self.clean_numeric([col], min_value=min_val)

        self.remove_exact_duplicates()

        if key_column:
            self.resolve_duplicate_keys(key_column)

        if fill_strategy:
            self.fill_missing(fill_strategy)

        self.after_profile = self.profile(self.df)
        self._log(f"Pipeline complete: {len(self.raw_df)} raw rows -> {len(self.df)} clean rows.")
        return self.df

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    def summary_stats(self):
        return {
            "raw_rows": len(self.raw_df),
            "clean_rows": len(self.df),
            "rows_removed": len(self.raw_df) - len(self.df),
            "raw_missing_cells": int(self.before_profile["total_missing"].sum()) if self.before_profile is not None else None,
            "clean_missing_cells": int(self.after_profile["total_missing"].sum()) if self.after_profile is not None else None,
            "columns": len(self.df.columns),
        }
