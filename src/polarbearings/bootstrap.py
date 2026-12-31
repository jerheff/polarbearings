"""Bootstrap confidence intervals for any metric.

A bootstrap replicate reweights the rows; because every polarbearings metric accepts
a ``weight`` expression, B replicates are just the metric evaluated against B
random weight vectors. This module uses the **Bayesian bootstrap**: each row's
weight is an ``Exp(1)`` draw (``-log(u)``), generated *in-engine* from a per-row
hash so the distribution stays a single composable expression — it runs inside
``select`` and ``group_by().agg()``. Any existing sample weights are folded in
multiplicatively (``base_weight * Exp(1)``).

Interval methods (``method=``):
    - ``"percentile"`` — raw empirical quantiles (default).
    - ``"basic"`` — reverse-percentile, reflects quantiles through the estimate.
    - ``"normal"`` — ``estimate ± z * bootstrap_std`` (assumes normality).
    - ``"bc"`` — bias-corrected; shifts the quantile levels to remove the median
      bias of the bootstrap distribution. Whole-frame only (see below).

Entry points:
    - :func:`bootstrap` returns the full distribution as a ``List[f64]`` column
      (composable; works in ``select`` and ``group_by().agg()``).
    - :func:`bootstrap_ci` computes a whole-frame ``{estimate, low, high}`` CI, or
      one CI per group when given ``by=``. It takes the frame, materializes the
      (small) distribution, and reduces it in Python — so all four methods are exact
      and cheap (``bc`` is whole-frame only).
    - :func:`ci_from_distribution` derives ``{low, high}`` from an already
      *materialized* distribution column (the per-group two-step). Supports
      ``percentile``/``basic``/``normal``; ``bc`` is whole-frame only because a
      per-group bias correction can't be expressed without re-materialization.
"""

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from statistics import NormalDist, stdev
from typing import Final, Literal, TypedDict, get_args, overload

import polars as pl

from polarbearings._common import IntoExpr, WeightInput, col_expr, resolve_weight
from polarbearings.split import hash_uniform

_Method = Literal["percentile", "basic", "normal", "bc"]
_VALID_METHODS = get_args(_Method)

_BootKind = Literal["bayesian", "poisson"]
_VALID_KINDS = get_args(_BootKind)

_WeightKind = Literal["importance", "frequency"]
_VALID_WEIGHT_KINDS = get_args(_WeightKind)

# Poisson(1) CDF ``P(X <= k)`` for ``k = 0..10``. The inverse-CDF count of a uniform
# is the number of these levels it exceeds; ``P(X > 10) ~ 1e-8``, negligible as a
# bootstrap multiplicity, so unrolling to 10 is exact for all practical purposes.
_POISSON1_CDF: Final = tuple(
    sum(math.exp(-1.0) / math.factorial(j) for j in range(k + 1)) for k in range(11)
)

# Salt mixed into the seed to derive a second independent uniform from the same row
# id (the Box-Muller normal behind the Gamma draw for frequency weights).
_NORMAL_SALT: Final = 0x9E3779B1
_TWO_PI: Final = 2.0 * math.pi
# Materialized row index the whole-result helpers hash for the replicate weights in
# place of a positional ``int_range`` (see bootstrap_ci and _bootstrap_ci_by).
_ROW_INDEX: Final = "__pb_row_index"


class BootstrapCI(TypedDict):
    """The whole-frame interval returned by :func:`bootstrap_ci`.

    All three fields are ``None`` when the metric is undefined on the data (e.g.
    single-class ROC AUC), mirroring the null-for-undefined convention every metric
    expression follows.
    """

    estimate: float | None
    low: float | None
    high: float | None


_PPF_CLAMP: Final = 1e-12


def _metric_name(metric: Callable[..., pl.Expr]) -> str:
    """Return a display name for a metric callable (handles functools.partial)."""
    name = getattr(metric, "__name__", None)
    if isinstance(name, str):
        return name
    func = getattr(metric, "func", None)  # functools.partial
    name = getattr(func, "__name__", None)
    return name if isinstance(name, str) else "metric"


def _is_weightable(metric: Callable[..., pl.Expr]) -> bool:
    """Whether ``metric`` accepts a ``weight`` argument (required for weighted bootstrap).

    Determined from the signature rather than a hand-maintained name set, so the
    friendly "needs a weightable metric" error can never drift as new unweightable
    metrics land (``max_error``, ``median_absolute_error``, ``dcg_score``,
    ``ndcg_score``, ``d2_absolute_error_score``, ``d2_pinball_score``).
    ``inspect.signature`` transparently unwraps ``functools.partial``, the
    ``metric_kwargs`` binding pattern used throughout this module.
    """
    return "weight" in inspect.signature(metric).parameters


def bootstrap_weight(
    id_col: IntoExpr | None = None,
    *,
    seed: int = 0,
    kind: _BootKind = "bayesian",
    weight: WeightInput = None,
    weight_kind: _WeightKind = "importance",
) -> pl.Expr:
    """One bootstrap replicate as a per-row weight expression.

    A bootstrap replicate reweights the rows, and every polarbearings metric and
    curve accepts a ``weight``, so this is the bridge: pass it as ``weight=`` to any
    metric/curve to compute that statistic on one resample. Loop over ``seed`` (and
    ``pl.collect_all``) for the full sampling distribution — e.g. a bootstrapped ROC
    band — and it pairs with :func:`bootstrap_ci`, which uses the same draws.

    Each row's weight is an independent draw whose randomness comes from hashing a
    per-row id with ``seed``, computed entirely in-engine:

    - ``kind="bayesian"`` (default): an ``Exp(1)`` weight (``-log(u)``) — the smooth
      Bayesian bootstrap.
    - ``kind="poisson"``: a ``Poisson(1)`` integer multiplicity — the classic
      with-replacement bootstrap (exact in the large-``n`` limit).

    Pass ``id_col`` — a **stable integer row identifier** (column name or
    expression) — to hash that instead of row position:

    - **Reproducible** — a given ``(id, seed)`` yields the same draw across runs, row
      orderings, and every supported Polars version (the hash uses a fixed SplitMix64
      mix, via :func:`~polarbearings.split.hash_uniform`).
    - **Survives ``group_by``** — an ordinary id column can be hashed inside a grouped
      aggregation, where the positional ``int_range`` fallback goes list-valued. With
      no ``id_col``, row position is used: fine in a whole-frame ``select`` or the
      default (exact) curves, but inside ``group_by``/``by=`` add one with
      ``df.with_row_index("id")`` and pass ``id_col="id"``.
    - **Integer only** — for a string/UUID id, materialize a stable integer key first
      (see :func:`~polarbearings.split.hash_uniform`).

    ``weight_kind`` says what an existing ``weight`` *means*:

    - ``"importance"`` (default): a precision/scale weight — the draw is scaled,
      ``weight * draw``.
    - ``"frequency"``: ``weight`` is a **case count** (e.g. rows de-duplicated to
      unique cases). The count then *parameterizes the draw* instead of scaling it,
      so a row standing in for ``w`` cases gets the weight those ``w`` independent
      draws would sum to: a ``Gamma(w, 1)`` (mean ``w``, variance ``w`` — not the
      ``variance w**2`` that scaling by ``w`` would give). Bayesian only; the Gamma
      is generated by a Wilson-Hilferty transform of a normal (very accurate for
      ``w >= 1``). ``kind="poisson"`` with frequency weights raises, because
      ``Poisson(w)`` is not lazily expressible.

    Args:
        id_col: Stable per-row id to hash (column name or expression). ``None`` uses
            ``int_range(0, len())`` (row position).
        seed: Replicate seed. Different seeds give independent resamples; the same
            ``(id, seed)`` always gives the same weight.
        kind: ``"bayesian"`` (``Exp(1)``) or ``"poisson"`` (``Poisson(1)`` counts).
        weight: Optional existing sample weights (column or expression). Interpreted
            per ``weight_kind``.
        weight_kind: ``"importance"`` (scale the draw by ``weight``) or
            ``"frequency"`` (``weight`` is a case count parameterizing the draw).

    Returns:
        A ``Float64`` Polars expression: the per-row replicate weight.

    Raises:
        ValueError: If ``kind`` / ``weight_kind`` is invalid, or ``weight_kind``
            is ``"frequency"`` without a ``weight``.
        NotImplementedError: For ``kind="poisson"`` with ``weight_kind="frequency"``.

    Examples:
        >>> import polars as pl
        >>> from polarbearings import bootstrap_weight, roc_auc
        >>>
        >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.6, 0.9]}).with_row_index("id")
        >>> df.select(roc_auc("y", "p", weight=bootstrap_weight("id", seed=3)))
        shape: (1, 1)
        ┌───────────────┐
        │ roc_auc_y_p_w │
        │ ---           │
        │ f64           │
        ╞═══════════════╡
        │ 1.0           │
        └───────────────┘
    """
    if kind not in _VALID_KINDS:
        msg = f"kind must be one of {_VALID_KINDS}, got {kind!r}."
        raise ValueError(msg)
    if weight_kind not in _VALID_WEIGHT_KINDS:
        msg = f"weight_kind must be one of {_VALID_WEIGHT_KINDS}, got {weight_kind!r}."
        raise ValueError(msg)
    idx = pl.int_range(0, pl.len()) if id_col is None else col_expr(id_col)

    if weight_kind == "frequency":
        freq = resolve_weight(weight)
        if freq is None:
            msg = "weight_kind='frequency' needs a `weight` column holding the case counts."
            raise ValueError(msg)
        if kind == "poisson":
            msg = (
                "Poisson frequency weights aren't lazily expressible — Poisson(w)'s support "
                "grows with w. Use kind='bayesian' for a Gamma(w, 1) dedup draw."
            )
            raise NotImplementedError(msg)
        # Gamma(w, 1) via Wilson-Hilferty on a Box-Muller normal: a row representing
        # w cases gets what w independent Exp(1) draws would sum to (mean w, var w).
        u1 = hash_uniform(seed, idx)
        u2 = hash_uniform(seed + _NORMAL_SALT, idx)
        z = (-2.0 * u1.log()).sqrt() * (_TWO_PI * u2).cos()
        c = 9.0 * freq
        gamma = freq * (1.0 - 1.0 / c + z / c.sqrt()) ** 3
        # Preserve null/NaN weights so downstream metrics' missing-value guard fires
        # (max_horizontal silently turns null — and NaN on Polars 2.x — into 0.0),
        # and map zero case-counts cleanly to 0.0 (avoiding 0 * inf = NaN from 1/c).
        clamped = pl.when(gamma > 0.0).then(gamma).otherwise(0.0)
        return (
            pl.when(freq.is_null() | freq.is_nan())
            .then(freq)
            .when(freq <= 0.0)
            .then(0.0)
            .otherwise(clamped)
        )

    u = hash_uniform(seed, idx)
    if kind == "bayesian":
        draw = -u.log()
    else:  # poisson: inverse-CDF count = number of CDF levels the uniform exceeds
        draw = pl.lit(0, dtype=pl.Int64)
        for level in _POISSON1_CDF[:-1]:
            draw = draw + (u > level).cast(pl.Int64)
        draw = draw.cast(pl.Float64)
    base_expr = resolve_weight(weight)
    return draw if base_expr is None else base_expr * draw


def _boot_weight(base: WeightInput, seed: int, row_index: IntoExpr | None = None) -> pl.Expr:
    """Internal Bayesian replicate weight (see :func:`bootstrap_weight`).

    Thin wrapper kept for the existing call sites: ``row_index=None`` hashes row
    position (fine in a whole-frame ``select``), a ``row_index`` column is hashed
    inside ``group_by`` (where ``int_range`` is unstable; the ``by=`` helper sets it).
    """
    return bootstrap_weight(row_index, seed=seed, weight=base)


def _quantile_sorted(sorted_list: pl.Expr, length: pl.Expr, q: float) -> pl.Expr:
    """Linear-interpolated quantile of a pre-sorted list expression (NumPy 'linear').

    Uses ``list.get`` with an expression index (a scalar in both ``select`` and
    ``group_by`` contexts) and reads the length from the data, so per-group lists of
    differing sizes work.
    """
    n = length.cast(pl.Float64)
    pos = q * (n - 1.0)
    lo = pos.floor().cast(pl.Int64)
    frac = pos - lo.cast(pl.Float64)
    hi = pl.min_horizontal(lo + 1, length.cast(pl.Int64) - 1)
    return sorted_list.list.get(lo) * (1.0 - frac) + sorted_list.list.get(hi) * frac


def _validate_n_resamples(n_resamples: int, *, min_resamples: int = 1) -> None:
    """Validate ``n_resamples`` against the minimum required by the caller.

    Raises:
        ValueError: If ``n_resamples < min_resamples``.
    """
    if n_resamples < min_resamples:
        msg = f"n_resamples must be >= {min_resamples}, got {n_resamples!r}."
        raise ValueError(msg)


def _validate_level(level: float) -> None:
    """Validate a confidence level strictly inside ``(0, 1)``.

    Raises:
        ValueError: If ``level`` is not strictly between 0 and 1 (or is NaN).
    """
    if not 0.0 < level < 1.0:
        msg = f"level must be strictly between 0 and 1, got {level!r}."
        raise ValueError(msg)


def bootstrap(
    metric: Callable[..., pl.Expr],
    *cols: str,
    weight: WeightInput = None,
    n_resamples: int = 200,
    seed: int = 0,
    row_index: IntoExpr | None = None,
    **metric_kwargs: object,
) -> pl.Expr:
    """Bootstrap a metric's sampling distribution as a ``List[f64]`` expression.

    Each of ``n_resamples`` replicates evaluates ``metric`` against fresh Bayesian
    (``Exp(1)``) bootstrap weights; the results are collected into one list-valued
    column. Composes inside ``select`` and ``group_by().agg()``.

    Replicate weights depend only on row position and seed (not the metric), so two
    metrics bootstrapped with the same ``seed`` on the same rows are *paired* — their
    replicates use identical resamples, which is what enables paired comparisons.

    Args:
        metric: A polarbearings metric function (or ``functools.partial`` of one) that
            accepts column names, a ``weight`` argument, and any extra params.
        *cols: Column names forwarded positionally to ``metric``.
        weight: Optional existing sample weights (column name or expression),
            folded in multiplicatively. None for an unweighted base.
        n_resamples: Number of bootstrap replicates (B).
        seed: Base seed; replicate ``b`` uses ``seed + b``.
        row_index: Optional column holding a stable per-row index to hash for the
            weights. None hashes the positional ``int_range``, which is fine in an
            eager ``DataFrame.select``. Set it (to a column added via
            ``with_row_index``) when bootstrapping inside ``group_by``, where
            ``int_range`` is unstable on some Polars versions, and for a lazy query
            on Polars 2.0+, whose default streaming engine runs ``n_resamples``
            ``int_range`` replicates in quadratic time. Same weights either way.
            :func:`bootstrap_ci` sets this automatically.
        **metric_kwargs: Extra keyword arguments forwarded to ``metric`` (e.g.
            ``threshold``, ``beta``, ``pos_label``).

    Returns:
        A Polars expression yielding a ``List[f64]`` of length ``n_resamples``.

    Raises:
        ValueError: If ``metric`` has no ``weight`` parameter (e.g. ``max_error``)
            or ``n_resamples < 1``.

    Examples:
        >>> import polars as pl
        >>> from polarbearings import bootstrap, roc_auc
        >>>
        >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.6, 0.9]})
        >>> dist = df.select(bootstrap(roc_auc, "y", "p", n_resamples=100))
        >>> dist.to_series().dtype
        List(Float64)
    """
    _validate_n_resamples(n_resamples)
    name = _metric_name(metric)
    if not _is_weightable(metric):
        msg = (
            f"bootstrap() needs a weightable metric; {name!r} has no weight parameter. "
            "Index-resampling for such metrics is not yet supported."
        )
        raise ValueError(msg)

    reps = [
        metric(*cols, weight=_boot_weight(weight, seed + b, row_index), **metric_kwargs).alias(
            f"_rep{b}"
        )
        for b in range(n_resamples)
    ]
    return pl.concat_list(reps).alias(f"bootstrap_{name}_{'_'.join(cols)}")


def _quantile_py(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile of a sorted Python list (matches NumPy 'linear')."""
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(pos)
    frac = pos - lo
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _reduce_ci(
    dist: Sequence[float], estimate: float, level: float, method: _Method
) -> tuple[float, float]:
    """Compute (low, high) from a materialized distribution in pure Python."""
    s = sorted(dist)
    alpha = (1.0 - level) / 2.0
    if method == "percentile":
        return _quantile_py(s, alpha), _quantile_py(s, 1.0 - alpha)
    if method == "basic":
        return 2.0 * estimate - _quantile_py(s, 1.0 - alpha), 2.0 * estimate - _quantile_py(
            s, alpha
        )
    if method == "normal":
        z = NormalDist().inv_cdf(1.0 - alpha)
        se = stdev(dist)
        return estimate - z * se, estimate + z * se
    # method == "bc": bias-corrected
    below = sum(1 for v in dist if v < estimate) / len(dist)
    z0 = NormalDist().inv_cdf(min(max(below, _PPF_CLAMP), 1.0 - _PPF_CLAMP))
    za = NormalDist().inv_cdf(alpha)
    lo_level = NormalDist().cdf(2.0 * z0 + za)
    hi_level = NormalDist().cdf(2.0 * z0 - za)
    return _quantile_py(s, lo_level), _quantile_py(s, hi_level)


def _bootstrap_ci_by(
    data: pl.DataFrame | pl.LazyFrame,
    metric: Callable[..., pl.Expr],
    cols: tuple[str, ...],
    weight: WeightInput,
    n_resamples: int,
    level: float,
    method: _Method,
    by: Sequence[str],
    seed: int,
    metric_kwargs: Mapping[str, object],
) -> pl.DataFrame:
    """Per-group confidence intervals, returned as a DataFrame.

    The per-group distribution is generated as a list column, materialized, then
    reduced by a single vectorized expression over all groups (never a Python
    per-group loop). We deliberately do **not** fuse generation and reduction into
    one ``group_by().agg()``: that fused plan makes Polars 1.42 materialize an
    ~150 MB-per-replicate intermediate *independent of row count* (≈15 GB at
    ``n_resamples=100``, enough to OOM-kill CI), while the two-step is a few hundred
    MB for an identical result. The raw ``bootstrap`` expression stays composable —
    only this whole-result helper takes the materialization boundary, and it returns
    a DataFrame anyway.
    """
    keys = list(by)
    framed = data.lazy().with_row_index(_ROW_INDEX)
    estimate = metric(*cols, weight=weight, **metric_kwargs)
    # Hash a materialized row index for the weights (int_range is unstable in agg
    # on some Polars versions); see _boot_weight.
    dist = bootstrap(
        metric,
        *cols,
        weight=weight,
        n_resamples=n_resamples,
        seed=seed,
        row_index=_ROW_INDEX,
        **metric_kwargs,
    )
    # Generate the per-group distribution as a list column and materialize it, then
    # reduce the real list column. See the docstring: fusing these into one agg is a
    # multi-GB memory pathology on Polars 1.42.
    materialized = (
        framed.group_by(keys).agg(estimate.alias("estimate"), dist.alias("_dist")).collect()
    )
    out = (
        materialized.with_columns(
            ci_from_distribution("_dist", level=level, method=method, estimate="estimate").alias(
                "_ci"
            )
        )
        .drop("_dist")
        .unnest("_ci")
    )
    return out.sort(keys)


@overload
def bootstrap_ci(
    data: pl.DataFrame | pl.LazyFrame,
    metric: Callable[..., pl.Expr],
    *cols: str,
    weight: WeightInput = ...,
    n_resamples: int = ...,
    level: float = ...,
    method: _Method = ...,
    by: None = ...,
    seed: int = ...,
    **metric_kwargs: object,
) -> BootstrapCI: ...


@overload
def bootstrap_ci(
    data: pl.DataFrame | pl.LazyFrame,
    metric: Callable[..., pl.Expr],
    *cols: str,
    weight: WeightInput = ...,
    n_resamples: int = ...,
    level: float = ...,
    method: _Method = ...,
    by: str | Sequence[str],
    seed: int = ...,
    **metric_kwargs: object,
) -> pl.DataFrame: ...


def bootstrap_ci(
    data: pl.DataFrame | pl.LazyFrame,
    metric: Callable[..., pl.Expr],
    *cols: str,
    weight: WeightInput = None,
    n_resamples: int = 200,
    level: float = 0.95,
    method: _Method = "percentile",
    by: str | Sequence[str] | None = None,
    seed: int = 0,
    **metric_kwargs: object,
) -> BootstrapCI | pl.DataFrame:
    """Compute a whole-frame bootstrap confidence interval for a metric.

    Returns ``{estimate, low, high}``: ``estimate`` is the metric on the observed
    data; ``low``/``high`` are the interval bounds at confidence ``level`` using
    ``method`` (see the module docstring). The distribution is materialized and the
    interval reduced in Python, so all four methods are exact and cheap. For
    **per-group** intervals, pass ``by=``; the manual two-step (:func:`bootstrap`
    inside ``group_by().agg()`` then :func:`ci_from_distribution`) stays available for
    custom pipelines.

    Args:
        data: The DataFrame or LazyFrame to bootstrap over.
        metric: A polarbearings metric function (or ``functools.partial`` of one).
        *cols: Column names forwarded positionally to ``metric``.
        weight: Optional existing sample weights, folded in multiplicatively.
        n_resamples: Number of bootstrap replicates (B).
        level: Confidence level (e.g. 0.95 for a 95% interval).
        method: Interval method — ``"percentile"``, ``"basic"``, ``"normal"``, or
            ``"bc"`` (bias-corrected). ``"bc"`` is whole-frame only.
        by: Optional grouping column(s). When given, returns one CI per group as a
            DataFrame instead of a single whole-frame dict. The per-group distribution
            is materialized once, then reduced by a single vectorized expression over
            all groups (no Python loop).
        seed: Base seed; replicate ``b`` uses ``seed + b``.
        **metric_kwargs: Extra keyword arguments forwarded to ``metric``.

    Returns:
        Without ``by``: a dict ``{"estimate": ..., "low": ..., "high": ...}``. All
        three are ``None`` when the metric is undefined on the data (e.g.
        single-class ROC AUC), following the null-for-undefined convention.
        With ``by``: a DataFrame with columns ``[*by, estimate, low, high]``; a group
        on which the metric is undefined gets null estimate/low/high.

    Raises:
        ValueError: If ``method`` is not one of the supported methods, ``level`` is
            not strictly between 0 and 1, or ``n_resamples`` is too small
            (``< 2`` for ``method="normal"``, ``< 1`` otherwise).
        NotImplementedError: If ``by`` is given with ``method="bc"``.

    Examples:
        >>> import polars as pl
        >>> from polarbearings import bootstrap_ci, roc_auc
        >>>
        >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.6, 0.9]})
        >>> ci = bootstrap_ci(df, roc_auc, "y", "p", n_resamples=200, method="bc")
    """
    if method not in _VALID_METHODS:
        msg = f"method must be one of {_VALID_METHODS}, got {method!r}."
        raise ValueError(msg)
    _validate_level(level)
    _validate_n_resamples(n_resamples, min_resamples=2 if method == "normal" else 1)
    if by is not None:
        if method == "bc":
            msg = (
                "per-group method='bc' is not yet supported; use 'percentile', 'basic', "
                "or 'normal' per group, or whole-frame bc (by=None)."
            )
            raise NotImplementedError(msg)
        keys: Sequence[str] = (by,) if isinstance(by, str) else tuple(by)
        return _bootstrap_ci_by(
            data, metric, cols, weight, n_resamples, level, method, keys, seed, metric_kwargs
        )
    # Hash a materialized row index, not the positional int_range: Polars 2.0's
    # default (streaming) engine runs B hashed int_range replicates in O(B^2) time
    # (~400x slower at B=40). hash_uniform keys on the integer value, so the
    # replicate weights — and the interval — are identical either way.
    materialized = (
        data.lazy()
        .with_row_index(_ROW_INDEX)
        .select(
            bootstrap(
                metric,
                *cols,
                weight=weight,
                n_resamples=n_resamples,
                seed=seed,
                row_index=_ROW_INDEX,
                **metric_kwargs,
            ).alias("_dist"),
            metric(*cols, weight=weight, **metric_kwargs).alias("_estimate"),
        )
        .collect()
    )
    estimate_val = materialized.get_column("_estimate").item()
    if estimate_val is None:
        # The metric is undefined on this data (single-class AUC, constant-target
        # R^2, ...). Bayesian weights are strictly positive, so every replicate is
        # null too; reducing them would crash. Degrade to null like the expressions.
        return {"estimate": None, "low": None, "high": None}
    dist = materialized.get_column("_dist").item().to_list()
    estimate = float(estimate_val)
    low, high = _reduce_ci(dist, estimate, level, method)
    return {"estimate": estimate, "low": low, "high": high}


def ci_from_distribution(
    distribution: IntoExpr,
    *,
    level: float = 0.95,
    method: _Method = "percentile",
    estimate: IntoExpr | None = None,
) -> pl.Expr:
    """Build a ``{low, high}`` confidence-interval struct from a bootstrap distribution.

    Use this for the per-group pattern: compute the distribution inside
    ``group_by().agg()`` with :func:`bootstrap`, then derive the interval in a
    follow-up ``with_columns``/``select`` on the materialized list column.

    Args:
        distribution: A ``List[f64]`` column name or expression (e.g. from
            :func:`bootstrap`). Must be a *materialized* column, not a raw
            :func:`bootstrap` expression.
        level: Confidence level (e.g. 0.95 for a 95% interval).
        method: Interval method — ``"percentile"``, ``"basic"``, or ``"normal"``.
            ``"bc"`` is whole-frame only (use :func:`bootstrap_ci`).
        estimate: The point-estimate column/expression. Required for ``"basic"``
            and ``"normal"``.

    Returns:
        A Polars expression yielding a struct ``{low, high}``.

    Raises:
        ValueError: If ``method`` is unsupported, ``level`` is not strictly between
            0 and 1, or a method needs ``estimate`` and none is given.
        NotImplementedError: If ``method="bc"`` (use :func:`bootstrap_ci`).
    """
    if method not in _VALID_METHODS:
        msg = f"method must be one of {_VALID_METHODS}, got {method!r}."
        raise ValueError(msg)
    _validate_level(level)
    if method == "bc":
        msg = (
            "method='bc' is not supported per-group; a per-group bias correction "
            "can't be expressed without re-materialization. Use "
            "bootstrap_ci(df, ..., method='bc') for a whole-frame bias-corrected CI."
        )
        raise NotImplementedError(msg)
    dist = pl.col(distribution) if isinstance(distribution, str) else distribution
    est: pl.Expr | None = None
    if estimate is not None:
        est = pl.col(estimate) if isinstance(estimate, str) else estimate
    if method != "percentile" and est is None:
        msg = f"method={method!r} requires the point estimate; pass `estimate=`."
        raise ValueError(msg)

    alpha = (1.0 - level) / 2.0
    s = dist.list.sort()
    n = dist.list.len()
    if method == "percentile":
        low, high = _quantile_sorted(s, n, alpha), _quantile_sorted(s, n, 1.0 - alpha)
    elif method == "basic":
        assert est is not None
        low = 2.0 * est - _quantile_sorted(s, n, 1.0 - alpha)
        high = 2.0 * est - _quantile_sorted(s, n, alpha)
    else:  # normal
        assert est is not None
        z = NormalDist().inv_cdf(1.0 - alpha)
        se = dist.list.std()
        low, high = est - z * se, est + z * se
    return pl.struct(low.alias("low"), high.alias("high"))
