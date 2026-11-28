"""Per-variable provenance sidecars for the curate stage.

Each reconciled/inferred canonical column gets a categorical ``{column}_source``
sidecar recording which data source, model, or decision determined the value.
The label is a short string (e.g. ``parcel``, ``nsi``, ``geometry``,
``keyword``, ``imputed from class``); steps that re-decide a value overwrite
the earlier label.

**A value that was not read off an original source must say so, and say
how**, in plain words: ``imputed from <phrase>``, with the source and what
qualifies the fill in brackets (``imputed from different year (fldor)``,
``imputed from area rate (massgis, via parcel)``), so the distinction
survives every downstream step that only ever copies the label forward.
The methods, their phrases and their one-line definitions are one list,
:data:`~openplaces.core.provenance.IMPUTATION_METHODS`. :func:`mark_imputed`
is the one place the word is written, and it refuses a method outside
that list; :func:`is_imputed` and :func:`read_label` are the places it is
read, because the whole guarantee rests on writer and readers agreeing.
Files curated or exported before 2026-11-27 carry the earlier form
(``fldor+imputed``, ``<version>+open+imputed``); the readers take both.

**The marker means openplaces filled this cell, not that the number is
modeled.** A value read from a dataset keeps that dataset's name even when
the dataset is itself a model: ``nsi`` is a FEMA-modeled structure value and
stays plain ``nsi``, because the token already names exactly what produced
it and a reader can judge it from there. What the marker exists to catch is
the opposite case -- a cell no source ever filled, that openplaces computed
and then labeled with the *route* it arrived by, so it reads as though a
source had supplied it. That was the defect: a delivered
``structure_value_source`` of ``parcel`` on a dollar figure no assessor
wrote.

Two consequences of drawing the line there. A classification vote is not
marked -- ``nsi``/``keyword``/``classifier`` each name the evidence that
won, which is already the honest answer. And apportioning a reference's
value across the entities on it is not marked either: the parcel's total is
a real assessed figure and apportionment divides it, rather than inventing a
value where none existed. Only estimation of a genuinely missing value
counts.
"""

from __future__ import annotations

import pandas as pd

from openplaces.core.attribute_registry import (
    PROVENANCE_SOURCE_SUFFIX as SOURCE_SUFFIX,
)

# Spelled at layer 0 (openplaces.core.provenance) so the harmonize
# stage, which may not import this module, writes the same marker
# rather than a second copy. Re-exported here, where it is set out.
from openplaces.core.provenance import (  # noqa: F401
    IMPUTATION_METHODS,
    IMPUTED_MARKER,
    TOKEN_SEPARATOR,
    ImputationMethod,
    ProvenanceLabel,
    check_imputation_method,
    describe_imputation_methods,
    find_imputation_methods,
    is_imputed,
    label_parts,
    mark_imputed,
    mark_open,
    read_label,
)


def source_column(column: str) -> str:
    """Return the provenance sidecar name for *column*."""
    return f'{column}{SOURCE_SUFFIX}'


def _object_sidecar(existing: pd.Series | None, index: pd.Index) -> pd.Series:
    """Return a writable object-dtype sidecar series for *index*.

    Creates one when *existing* is ``None``; casts an existing Categorical
    sidecar back to object first (``cast_categoricals`` re-applies the
    Categorical dtype at format time); otherwise copies *existing* so the
    caller's own series is never mutated.
    """
    if existing is None:
        return pd.Series(pd.NA, index=index, dtype=object)
    if isinstance(existing.dtype, pd.CategoricalDtype):
        return existing.astype(object)
    return existing.copy()


def _apply_source_mask(
    existing: pd.Series | None, index: pd.Index, mask, token: str
) -> pd.Series:
    """Return a ``_source`` sidecar series with *token* set for *mask* rows.

    Pure, allocation-only core shared by :func:`record_source` (writes
    in-place onto a live DataFrame) and any caller that must defer the
    actual DataFrame write itself (e.g.
    :func:`~openplaces.io.curator.evidence.merge_enrichments`, batching
    many columns into a single concat to avoid fragmenting a wide frame
    -- see its docstring).
    """
    existing = _object_sidecar(existing, index)
    existing.loc[mask] = token
    return existing


def record_source(
    curated,
    column: str,
    mask,
    token: str | None,
    method: ImputationMethod | str | None = None,
):
    """Set the ``{column}_source`` sidecar to *token* for the *mask* rows.

    Creates the sidecar (object dtype) when absent; later calls overwrite earlier
    decisions for the rows they touch. *mask* may be a boolean Series aligned to
    ``curated.index`` or an index of rows. The sidecar is cast to Categorical by
    ``cast_categoricals`` at format time.

    Parameters
    ----------
    token : str or None
        The route token; may be None only with a *method*.
    method : ImputationMethod or str, optional
        How the step filled these cells (default None: the value was
        read, not filled). Given, the token is marked imputed with this
        method (:func:`mark_imputed`); never write the marker into
        *token* by hand.
    """
    side = source_column(column)
    curated[side] = _apply_source_mask(
        curated[side] if side in curated.columns else None,
        curated.index,
        mask,
        token if method is None else mark_imputed(token, method),
    )
    return curated


def _mark_tokens(tokens: pd.Series, method, imputed: bool) -> pd.Series:
    """*tokens* marked imputed, each distinct value once.

    With *method*, every token, a missing one included, is marked with
    it. Without, each token must already name a method (a step that
    knows the method per row writes it into the route), so the marker
    never lands on a token that does not say how the cell was filled.
    """
    if method is None and not imputed:
        return tokens
    if method is not None:
        name = check_imputation_method(method)
        lookup = {t: mark_imputed(t, name) for t in tokens.dropna().unique()}
        out = tokens.map(lookup).astype(object)
        return out.where(tokens.notna(), mark_imputed(None, name))
    lookup = {}
    for t in tokens.dropna().unique():
        if not find_imputation_methods(t):
            raise ValueError(
                f'Token {t!r} names no imputation method; pass method= '
                'or write the method into the token first.'
            )
        lookup[t] = mark_imputed(t)
    return tokens.map(lookup).astype(object)


def record_sources(
    curated,
    column: str,
    tokens,
    mask=None,
    method: ImputationMethod | str | None = None,
    imputed: bool = False,
    clear_missing: bool = False,
):
    """Set the ``{column}_source`` sidecar from a per-row *tokens* series.

    The row-varying counterpart of :func:`record_source`, for a step that
    carries an upstream sidecar forward rather than deciding one token for
    a whole group of rows. Rows whose token is missing are left untouched,
    so a partially-known provenance never blanks what an earlier step
    recorded, unless *clear_missing* asks otherwise.

    Parameters
    ----------
    tokens : Series or array-like
        Per-row provenance token, aligned to ``curated.index``.
    mask : Series or array-like of bool, optional
        Restrict the write to these rows (default: every row with a token).
    method : ImputationMethod or str, optional
        Mark every written token as filled by this method (default
        None). A row whose token is missing then gets
        `<method>+imputed`.
    imputed : bool, optional
        Mark every written token as filled, where each token already
        names its method in its route (default False). Raises
        ValueError on a token that names none; use *method* otherwise.
    clear_missing : bool, optional
        Empty the sidecar on *mask* rows whose token is missing (default
        False). For a step that wrote those rows' values: the label they
        held named the value it replaced, and would credit the wrong
        source.
    """
    tokens = _mark_tokens(
        pd.Series(tokens, index=curated.index).astype(object), method, imputed
    )
    rows = pd.Series(True, index=curated.index)
    if mask is not None:
        rows = pd.Series(mask, index=curated.index).fillna(False).astype(bool)
    write = tokens.notna() & rows
    side = source_column(column)
    clear = rows & tokens.isna() if clear_missing and side in curated.columns else None
    if not write.any() and (clear is None or not clear.any()):
        return curated

    existing = _object_sidecar(
        curated[side] if side in curated.columns else None, curated.index
    )
    existing.loc[write] = tokens.loc[write]
    if clear is not None:
        existing.loc[clear] = pd.NA
    curated[side] = existing
    return curated
