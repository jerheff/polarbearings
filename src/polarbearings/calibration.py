"""Calibration curve (reliability-diagram) data as a tidy Polars frame.

A calibration curve bins predictions by their predicted probability and compares,
per bin, the mean predicted probability against the observed positive fraction. A
well-calibrated model sits on the diagonal. The returned frame is plot-ready: feed
``prob_pred`` (x) and ``prob_true`` (y) straight to Plotly/matplotlib, with
``count`` for bin weighting and ``bin_lower``/``bin_upper`` for tooltips.

Mirrors scikit-learn's ``calibration_curve`` for the ``"uniform"`` and
``"quantile"`` strategies, and additionally accepts explicit bin edges — useful
for fixed, comparable bins across models or for domain-specific score bands.

It accepts a ``DataFrame`` or ``LazyFrame`` and **always returns a LazyFrame**
(call ``.collect()`` to materialize). The only step that is not deferred is
computing ``"quantile"`` bin edges, which needs concrete edge values to build the
binning expression and so triggers a scoped collect of those quantiles (the
``"uniform"`` and explicit-``bins`` strategies add no collect of their own).
"""

import functools
from collections.abc import Sequence
from typing import Literal, TypeAlias

import polars as pl

from polarbearings._common import (
    ByInput,
    IntoExpr,
    PosLabel,
    WeightInput,
    by_columns,
    col_expr,
    col_name,
    guarded,
    resolve_weight,
    row_has_missing,
    weight_suffix,
)

BinStrategy: TypeAlias = Literal["uniform", "quantile"]


@functools.cache
def _supports_over_in_agg() -> bool:
    """Whether an elementwise ``Expr.over`` composes inside ``group_by().agg()``.

    Added in Polars 1.36.0 (pola-rs/polars#25402, "Allow elementwise Expr.over in
    aggregation context"). On older Polars a window expression inside an aggregation
    raises ``window expression not allowed in aggregation``. When available it lets
    the per-bin calibration means be a single ``O(n)`` hashed window pass that works
    in both ``select`` and ``group_by().agg()``; otherwise we fall back to the
    per-bin ``filter`` form (``O(n · n_bins)``) which composes on every version.
    Feature-detected (not version-parsed) to be robust to dev builds, and cached
    since the probe result is constant for the process.
    """
    try:
        probe = pl.DataFrame({"_g": [0, 0], "_b": [0, 1], "_x": [1.0, 2.0]})
        probe.group_by("_g").agg(pl.col("_x").mean().over(pl.col("_b")).mean())
    except Exception:
        return False  # Polars < 1.36 (floor/mid CI)
    return True  # Polars >= 1.36 (latest CI; #25402)


# Shared validation messages (raised from both the eager-edge and lazy-setup paths).
_BINS_MIN_EDGES_MSG = "`bins` must contain at least two edges."
_NBINS_MIN_MSG = "`n_bins` must be >= 1."


def _unknown_strategy_msg(strategy: object) -> str:
    """The shared 'unknown strategy' error message for both binning paths."""
    return f"Unknown strategy {strategy!r}; use 'uniform' or 'quantile'."


def _bin_id(prob_f: pl.Expr, interior: Sequence[float | pl.Expr]) -> pl.Expr:
    """Per-row bin id: the number of interior edges strictly below the prediction.

    Reproduces numpy's ``searchsorted(interior, p, side="left")`` exactly, and works
    for both fixed float edges and lazy per-context quantile expressions.
    """
    binid: pl.Expr = pl.lit(0, dtype=pl.Int64)
    for edge in interior:
        binid = binid + (prob_f > edge).cast(pl.Int64)
    return binid


def _bin_edges(
    lf: pl.LazyFrame,
    prob: IntoExpr,
    n_bins: int,
    strategy: BinStrategy,
    bins: Sequence[float] | None,
) -> list[float]:
    """Resolve the monotonic bin edges (length ``n_bins + 1``).

    Raises:
        ValueError: If ``bins`` has fewer than two edges, ``n_bins < 1``, the
            ``"quantile"`` strategy meets an empty column, or ``strategy`` is unknown.
    """
    if bins is not None:
        edges = sorted(float(b) for b in bins)
        if len(edges) < 2:
            raise ValueError(_BINS_MIN_EDGES_MSG)
        return edges
    if n_bins < 1:
        raise ValueError(_NBINS_MIN_MSG)
    if strategy == "uniform":
        return [i / n_bins for i in range(n_bins + 1)]
    if strategy == "quantile":
        qs = [i / n_bins for i in range(n_bins + 1)]
        prob_f = col_expr(prob).cast(pl.Float64)
        row = (
            lf.select(
                [prob_f.quantile(q, interpolation="linear").alias(str(i)) for i, q in enumerate(qs)]
            )
            .collect()
            .row(0)
        )
        if any(v is None for v in row):
            msg = "Cannot compute quantile bins on an empty column."
            raise ValueError(msg)
        return [float(v) for v in row]
    raise ValueError(_unknown_strategy_msg(strategy))


def calibration_curve(
    frame: pl.DataFrame | pl.LazyFrame,
    target: IntoExpr,
    prob: IntoExpr,
    *,
    n_bins: int = 5,
    strategy: BinStrategy = "uniform",
    bins: Sequence[float] | None = None,
    weight: WeightInput = None,
    pos_label: PosLabel = 1,
    by: ByInput = None,
) -> pl.LazyFrame:
    """Compute calibration-curve data, one row per non-empty bin.

    Predictions are assigned to bins by ``prob`` (using the same left-edge
    convention as scikit-learn), then each bin reports its mean predicted
    probability and observed positive fraction. Rows with a missing (null/NaN)
    ``prob``, ``target``, or ``weight`` are dropped and the curve is computed on
    the complete cases — unlike the scalar metrics, which null on any missing.

    Args:
        frame: ``DataFrame`` or ``LazyFrame`` holding the columns.
        target: Column with class labels.
        prob: Column with predicted probabilities in ``[0, 1]``.
        n_bins: Number of bins (ignored when ``bins`` is given). Defaults to 5.
        strategy: ``"uniform"`` for equal-width bins over ``[0, 1]`` or
            ``"quantile"`` for equal-frequency bins. Ignored when ``bins`` is given.
        bins: Explicit, monotonic bin edges (length ``k + 1`` for ``k`` bins).
            Overrides ``n_bins``/``strategy`` — has no scikit-learn equivalent.
        weight: Optional column with sample weights. When given, ``count`` is the
            summed weight per bin and the means are weighted.
        pos_label: Value in ``target`` treated as the positive class (default 1).
        by: Optional column(s) for a separate curve per group, all in one pass. The
            bin edges are shared across groups (computed over the whole frame, so a
            ``"quantile"`` strategy uses whole-frame quantiles) — this keeps the
            bins comparable across groups, which is the point of segmenting.

    Returns:
        A ``LazyFrame`` with columns ``[*by, bin, bin_lower, bin_upper, count,
        prob_pred, prob_true]`` — ``bin`` 0-indexed, ``prob_pred`` the mean
        predicted probability, ``prob_true`` the observed positive fraction —
        sorted by ``by`` then ``bin``. Empty bins are omitted. Call ``.collect()``
        to materialize.

    Examples:
        >>> import polars as pl
        >>> from polarbearings import calibration_curve
        >>> df = pl.DataFrame({
        ...     "y": [0, 0, 1, 0, 1, 1, 1, 1],
        ...     "p": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        ... })
        >>> calibration_curve(df, "y", "p", n_bins=2).collect().columns
        ['bin', 'bin_lower', 'bin_upper', 'count', 'prob_pred', 'prob_true']
    """
    # Drop rows with a missing prob/target/weight, then bin the complete cases
    # (so quantile edges are computed on clean data). Differs from the scalar
    # metrics, which null the whole result on any missing input.
    lf = frame.lazy().filter(~row_has_missing(values=[prob], labels=[target], weight=weight))
    edges = _bin_edges(lf, prob, n_bins, strategy, bins)
    n = len(edges) - 1
    interior = edges[1:-1]

    by_list = by_columns(by)
    by_names = [col_name(b) for b in by_list]
    by_proj = [col_expr(b).alias(name) for b, name in zip(by_list, by_names, strict=True)]

    prob_f = col_expr(prob).cast(pl.Float64)
    binid = _bin_id(prob_f, interior)
    is_pos = (col_expr(target) == pos_label).cast(pl.Float64)

    w = resolve_weight(weight)
    if w is None:
        agg = (
            lf.select(*by_proj, binid.alias("bin"), prob_f.alias("_pb_p"), is_pos.alias("_pb_t"))
            .group_by([*by_names, "bin"])
            .agg(
                pl.len().alias("count"),
                pl.col("_pb_p").mean().alias("prob_pred"),
                pl.col("_pb_t").mean().alias("prob_true"),
            )
        )
    else:
        agg = (
            lf.select(
                *by_proj,
                binid.alias("bin"),
                prob_f.alias("_pb_p"),
                is_pos.alias("_pb_t"),
                w.alias("_pb_w"),
            )
            .group_by([*by_names, "bin"])
            .agg(
                pl.col("_pb_w").sum().alias("count"),
                (pl.col("_pb_p") * pl.col("_pb_w")).sum().alias("_pb_ps"),
                (pl.col("_pb_t") * pl.col("_pb_w")).sum().alias("_pb_ts"),
            )
            .filter(pl.col("count") > 0)
            .with_columns(
                (pl.col("_pb_ps") / pl.col("count")).alias("prob_pred"),
                (pl.col("_pb_ts") / pl.col("count")).alias("prob_true"),
            )
            .drop("_pb_ps", "_pb_ts")
        )

    edge_df = pl.LazyFrame(
        {
            "bin": list(range(n)),
            "bin_lower": edges[:-1],
            "bin_upper": edges[1:],
        },
        schema={"bin": pl.Int64, "bin_lower": pl.Float64, "bin_upper": pl.Float64},
    )
    return (
        agg.join(edge_df, on="bin", how="left")
        .sort([*by_names, "bin"])
        .select(*by_names, "bin", "bin_lower", "bin_upper", "count", "prob_pred", "prob_true")
    )


def _bin_setup(
    target: IntoExpr,
    prob: IntoExpr,
    n_bins: int,
    strategy: BinStrategy,
    bins: Sequence[float] | None,
    pos_label: PosLabel,
) -> tuple[pl.Expr, pl.Expr, pl.Expr, int]:
    """Shared binning setup: ``(prob_f, is_pos, bin_id, n_used)``.

    Resolves the interior bin edges (fixed floats, or per-group quantile
    expressions for the ``"quantile"`` strategy) with the same left-edge convention
    as :func:`calibration_curve`, validates them, and builds the per-row bin id
    (number of interior edges strictly below the prediction). ``n_used`` is the
    number of bins, needed only by the per-bin ``filter`` fallback.

    Raises:
        ValueError: If ``bins`` has fewer than two edges, ``n_bins < 1``, or
            ``strategy`` is unknown.
    """
    prob_f = col_expr(prob).cast(pl.Float64)
    is_pos = (col_expr(target) == pos_label).cast(pl.Float64)

    if bins is not None:
        edges = sorted(float(b) for b in bins)
        if len(edges) < 2:
            raise ValueError(_BINS_MIN_EDGES_MSG)
        n_used = len(edges) - 1
        interior: list[float | pl.Expr] = list(edges[1:-1])
    elif n_bins < 1:
        raise ValueError(_NBINS_MIN_MSG)
    elif strategy == "uniform":
        n_used = n_bins
        interior = [i / n_bins for i in range(1, n_bins)]
    elif strategy == "quantile":
        # Lazy per-context quantile edges: under group_by().agg() they resolve within
        # each group, so ECE/MCE bin every group at its OWN quantiles — unlike
        # calibration_curve, which shares whole-frame edges across by= groups.
        n_used = n_bins
        interior = [prob_f.quantile(i / n_bins, interpolation="linear") for i in range(1, n_bins)]
    else:
        raise ValueError(_unknown_strategy_msg(strategy))

    return prob_f, is_pos, _bin_id(prob_f, interior), n_used


def _gap_over(prob_f: pl.Expr, is_pos: pl.Expr, binid: pl.Expr, w: pl.Expr | None) -> pl.Expr:
    """Per-row absolute calibration gap of the row's bin, via a windowed mean.

    A single hashed ``O(n)`` pass: ``Expr.over(binid)`` broadcasts each bin's mean
    predicted probability and observed positive fraction back to its rows, so every
    row carries its own bin's gap. Requires :func:`_supports_over_in_agg` (Polars
    1.36+). A bin whose summed weight is 0 has an undefined mean; its gap is forced
    to 0 so it neither pollutes ``ECE`` (its rows carry weight 0 anyway) nor wins
    ``MCE`` (0 is the minimum gap) — matching the per-bin fallback's ``count > 0``
    gate.
    """
    if w is None:
        return (prob_f.mean().over(binid) - is_pos.mean().over(binid)).abs()
    wsum = w.sum().over(binid)
    gap = ((prob_f * w).sum().over(binid) / wsum - (is_pos * w).sum().over(binid) / wsum).abs()
    return pl.when(wsum > 0).then(gap).otherwise(0.0)


def _gap_terms_perbin(
    prob_f: pl.Expr, is_pos: pl.Expr, binid: pl.Expr, n_used: int, w: pl.Expr | None
) -> tuple[list[pl.Expr], list[pl.Expr]]:
    """Per-bin ``(effective count, |mean_pred - mean_true|)`` lists, one per bin.

    The Polars-1.0.0-floor-compatible fallback: one ``filter`` aggregation per bin
    (``O(n · n_bins)``). Unlike :func:`_gap_over` it composes inside
    ``group_by().agg()`` on every supported version (no window expression), so it is
    used whenever :func:`_supports_over_in_agg` is False.
    """
    counts: list[pl.Expr] = []
    gaps: list[pl.Expr] = []
    for b in range(n_used):
        mask = binid == b
        if w is None:
            count = mask.sum()
            pred = prob_f.filter(mask).mean()
            true = is_pos.filter(mask).mean()
        else:
            count = w.filter(mask).sum()
            pred = (prob_f * w).filter(mask).sum() / count
            true = (is_pos * w).filter(mask).sum() / count
        counts.append(count)
        gaps.append((pred - true).abs())
    return counts, gaps


def _bin_suffix(n_bins: int, strategy: BinStrategy, bins: Sequence[float] | None) -> str:
    """Alias fragment distinguishing two calls that differ only in their binning.

    Without it, an ECE at 10 bins and an ECE at 20 bins produce the same output name
    and collide with a ``DuplicateError`` inside one ``select`` — which is exactly
    how a bin-count sensitivity check is written.

    Explicit ``bins`` override ``n_bins``/``strategy``, so they are tagged by edge
    count alone (``_e<k>``); two *different* edge lists of the same length still
    collide and need a manual ``.alias()``. Otherwise a non-default bin count gives
    ``_b<n>`` and the quantile strategy adds ``_q``, so the default 10-bin uniform
    binning keeps its existing column name.

    Args:
        n_bins: Bin count (ignored when ``bins`` is given).
        strategy: ``"uniform"`` or ``"quantile"`` (ignored when ``bins`` is given).
        bins: Explicit monotonic bin edges, or ``None``.

    Returns:
        The alias fragment, empty for the default binning.
    """
    if bins is not None:
        return f"_e{len(bins) - 1}"
    count = "" if n_bins == 10 else f"_b{n_bins}"
    return count if strategy == "uniform" else f"{count}_q"


def _calibration_alias(
    name: str,
    target: IntoExpr,
    prob: IntoExpr,
    weight: WeightInput,
    pos_label: PosLabel,
    param: str = "",
) -> str:
    """Build the output-column alias for a calibration-error metric.

    ``param`` is the binning fragment from :func:`_bin_suffix`, placed right after
    the metric name (matching ``fbeta_score``'s ``fbeta_2_y_p`` shape) and empty for
    the default binning, so existing column names are unchanged.
    """
    alias = f"{name}{param}_{col_name(target)}_{col_name(prob)}{weight_suffix(weight)}"
    if pos_label != 1:
        alias += f"_pos{pos_label}"
    return alias


def expected_calibration_error(
    target: IntoExpr,
    prob: IntoExpr,
    *,
    n_bins: int = 10,
    strategy: BinStrategy = "uniform",
    bins: Sequence[float] | None = None,
    weight: WeightInput = None,
    pos_label: PosLabel = 1,
) -> pl.Expr:
    """Expected Calibration Error (ECE) as a Polars expression.

    Bins predictions by ``prob`` and returns the count-weighted average absolute gap
    between each bin's mean predicted probability and its observed positive fraction:
    ``sum_b (n_b / N) * |pred_b - true_b|`` (0 is perfectly calibrated). It is a plain
    expression, so it drops into ``select`` and ``group_by().agg()`` alongside any
    other metric, on every supported Polars version.

    Rows with a missing (null/NaN) ``prob``, ``target``, or ``weight`` make the whole
    result null — like the other scalar metrics, and unlike :func:`calibration_curve`,
    which drops incomplete rows.

    Under ``group_by().agg()`` with ``strategy="quantile"``, each group is binned at
    its **own** quantile edges (the edges are lazy per-context expressions), whereas
    :func:`calibration_curve` computes a single set of whole-frame quantile edges and
    shares them across ``by=`` groups. Both are defensible but not interchangeable, so
    a per-group ECE and a ``by=`` calibration curve on the same segments can use
    different bins. ``strategy="uniform"`` and explicit ``bins`` are identical either
    way.

    Args:
        target: Column with class labels.
        prob: Column with predicted probabilities in ``[0, 1]``.
        n_bins: Number of bins (ignored when ``bins`` is given). Defaults to 10.
        strategy: ``"uniform"`` (equal-width over ``[0, 1]``) or ``"quantile"``
            (equal-frequency). Ignored when ``bins`` is given.
        bins: Explicit monotonic bin edges (length ``k + 1`` for ``k`` bins),
            overriding ``n_bins``/``strategy``.
        weight: Optional sample-weight column; the bins, per-bin means, and the
            average are all weighted.
        pos_label: Value in ``target`` treated as the positive class (default 1).

    Returns:
        A Polars expression yielding the ECE (null if any input is missing or the
        frame/group is empty).

    Raises:
        ValueError: For an unknown ``strategy``, ``n_bins < 1``, or fewer than two
            ``bins`` edges.

    Examples:
        >>> import polars as pl
        >>> from polarbearings import expected_calibration_error
        >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.6, 0.9]})
        >>> df.select(expected_calibration_error("y", "p", n_bins=2))  # doctest: +SKIP
    """
    prob_f, is_pos, binid, n_used = _bin_setup(target, prob, n_bins, strategy, bins, pos_label)
    w = resolve_weight(weight)
    total = pl.len() if w is None else w.sum()
    if _supports_over_in_agg():  # Polars >= 1.36 windowed fast path (else: per-bin filter)
        gap = _gap_over(prob_f, is_pos, binid, w)
        # mean of the per-row bin gap == sum_b (n_b / N) * gap_b (weighted: by w).
        mean_gap = gap.mean() if w is None else (gap * w).sum() / w.sum()
        ece = pl.when(total > 0).then(mean_gap).otherwise(None)
    else:
        counts, gaps = _gap_terms_perbin(prob_f, is_pos, binid, n_used, w)
        terms = [
            pl.when(c > 0).then(c * g).otherwise(0.0) for c, g in zip(counts, gaps, strict=True)
        ]
        ece = pl.when(total > 0).then(pl.sum_horizontal(terms) / total).otherwise(None)
    alias = _calibration_alias(
        "expected_calibration_error",
        target,
        prob,
        weight,
        pos_label,
        _bin_suffix(n_bins, strategy, bins),
    )
    return guarded(ece, values=[prob], labels=[target], weight=weight).alias(alias)


def maximum_calibration_error(
    target: IntoExpr,
    prob: IntoExpr,
    *,
    n_bins: int = 10,
    strategy: BinStrategy = "uniform",
    bins: Sequence[float] | None = None,
    weight: WeightInput = None,
    pos_label: PosLabel = 1,
) -> pl.Expr:
    """Maximum Calibration Error (MCE) as a Polars expression.

    The worst bin's absolute calibration gap: ``max_b |pred_b - true_b|`` over the
    non-empty bins (0 is perfectly calibrated). Shares all binning options and
    semantics with :func:`expected_calibration_error` — including per-group quantile
    edges under ``group_by().agg()`` (see its note) — and likewise composes in
    ``select`` and ``group_by().agg()``.

    Args:
        target: Column with class labels.
        prob: Column with predicted probabilities in ``[0, 1]``.
        n_bins: Number of bins (ignored when ``bins`` is given). Defaults to 10.
        strategy: ``"uniform"`` or ``"quantile"``. Ignored when ``bins`` is given.
        bins: Explicit monotonic bin edges, overriding ``n_bins``/``strategy``.
        weight: Optional sample-weight column.
        pos_label: Value in ``target`` treated as the positive class (default 1).

    Returns:
        A Polars expression yielding the MCE (null if any input is missing or the
        frame/group is empty).

    Raises:
        ValueError: For an unknown ``strategy``, ``n_bins < 1``, or fewer than two
            ``bins`` edges.

    Examples:
        >>> import polars as pl
        >>> from polarbearings import maximum_calibration_error
        >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.6, 0.9]})
        >>> df.select(maximum_calibration_error("y", "p", n_bins=2))  # doctest: +SKIP
    """
    prob_f, is_pos, binid, n_used = _bin_setup(target, prob, n_bins, strategy, bins, pos_label)
    w = resolve_weight(weight)
    total = pl.len() if w is None else w.sum()
    if _supports_over_in_agg():  # Polars >= 1.36 windowed fast path (else: per-bin filter)
        gap = _gap_over(prob_f, is_pos, binid, w)
        mce = pl.when(total > 0).then(gap.max()).otherwise(None)
    else:
        counts, gaps = _gap_terms_perbin(prob_f, is_pos, binid, n_used, w)
        terms = [pl.when(c > 0).then(g).otherwise(None) for c, g in zip(counts, gaps, strict=True)]
        mce = pl.max_horizontal(terms)
    alias = _calibration_alias(
        "maximum_calibration_error",
        target,
        prob,
        weight,
        pos_label,
        _bin_suffix(n_bins, strategy, bins),
    )
    return guarded(mce, values=[prob], labels=[target], weight=weight).alias(alias)
