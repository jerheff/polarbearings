"""Average precision metric implemented as a Polars expression."""

import polars as pl

from polarbearings._common import (
    IntoExpr,
    PosLabel,
    WeightInput,
    col_expr,
    col_name,
    guarded,
    resolve_weight,
    weight_suffix,
)


def average_precision(
    target: IntoExpr,
    score: IntoExpr,
    *,
    weight: WeightInput = None,
    pos_label: PosLabel = 1,
) -> pl.Expr:
    """Compute average precision (non-interpolated) for binary classification.

    Uses the non-interpolated formula: AP = Σ (Rₙ - Rₙ₋₁) × Pₙ, matching
    scikit-learn's average_precision_score. This avoids the trapezoidal rule
    which uses linear interpolation and can be too optimistic.

    Args:
        target: Column name or expression containing class labels.
        score: Column name or expression containing prediction scores (higher = more likely positive).
        weight: Optional name of the column containing sample weights.
        pos_label: Value in ``target`` treated as the positive class (default 1).
            Every other value counts as negative (one-vs-rest), so a target with
            more than two classes yields a one-vs-rest score rather than an error —
            unlike scikit-learn, which raises on a multiclass target.

    Returns:
        A Polars expression that computes the average precision score.

    Examples:
        >>> import polars as pl
        >>> from polarbearings import average_precision
        >>>
        >>> df = pl.DataFrame({
        ...     "label": [0, 0, 1, 1],
        ...     "score": [0.1, 0.4, 0.35, 0.8]
        ... })
        >>> df.select(average_precision("label", "score"))
        shape: (1, 1)
        ┌───────────────────────────────┐
        │ average_precision_label_score │
        │ ---                           │
        │ f64                           │
        ╞═══════════════════════════════╡
        │ 0.833333                      │
        └───────────────────────────────┘

    Notes:
        - Returns null when no positive examples exist (AP is undefined).
        - Handles tied scores correctly by grouping them at the same threshold.
        - Higher is better (1.0 is perfect).
        - Binary (one-vs-rest) only. A target with more than two classes is scored
          ``pos_label`` against everything else and returns a number;
          ``sklearn.metrics.average_precision_score`` instead raises on a
          multiclass target.
    """
    target_float = (col_expr(target) == pos_label).cast(pl.Float64)
    score_col = col_expr(score)

    # Sort by score descending
    # NOTE: use explicit sort_by on each derived column rather than
    # arithmetic on sorted expressions (e.g. `1 - sorted_target`) because
    # Polars does not propagate sort_by through arithmetic in group_by context.
    sorted_target = target_float.sort_by(score_col, descending=True)
    sorted_score = score_col.sort(descending=True)

    weight_col = resolve_weight(weight)
    if weight_col is not None:
        sorted_weight = weight_col.sort_by(score_col, descending=True)
        total_pos = (target_float * weight_col).sum()
        sorted_tp_weight = (target_float * weight_col).sort_by(score_col, descending=True)
        cum_tp = sorted_tp_weight.cum_sum()
        cum_total = sorted_weight.cum_sum()
        delta_recall = sorted_tp_weight / total_pos
    else:
        total_pos = target_float.sum()
        cum_tp = sorted_target.cum_sum()
        # cum_tp + cum_fp is just the running row count (every row is positive or
        # negative), so derive it directly instead of a second sort + cum_sum of
        # (1 - target).
        cum_total = pl.int_range(1, pl.len() + 1).cast(pl.Float64)
        delta_recall = sorted_target / total_pos

    no_positives = total_pos == 0

    # Handle ties: at each unique score threshold, use the precision computed
    # at the LAST occurrence of that score (all tied samples are predicted
    # positive together). Backward-fill assigns boundary values to all rows
    # in a tie group.
    is_boundary = sorted_score != sorted_score.shift(-1)
    is_boundary = is_boundary.fill_null(True)

    cum_tp_adj = pl.when(is_boundary).then(cum_tp).otherwise(None).backward_fill()
    cum_total_adj = pl.when(is_boundary).then(cum_total).otherwise(None).backward_fill()

    if weight_col is not None:
        prec = pl.when(cum_total_adj > 0).then(cum_tp_adj / cum_total_adj).otherwise(0.0)
    else:
        prec = cum_tp_adj / cum_total_adj

    # AP = Σ (precision × delta_recall)
    # delta_recall is nonzero only where target == 1, so the sum naturally
    # weights each threshold's precision by the recall gained there.
    ap = (prec * delta_recall).sum()

    alias = f"average_precision_{col_name(target)}_{col_name(score)}"
    alias += weight_suffix(weight)
    if pos_label != 1:
        alias += f"_pos{pos_label}"

    result = pl.when(no_positives).then(None).otherwise(ap)
    return guarded(result, values=[score], labels=[target], weight=weight).alias(alias)
