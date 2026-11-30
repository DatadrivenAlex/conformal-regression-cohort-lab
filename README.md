# Conformal Regression Cohort Lab

An offline Python experiment on uncertainty intervals for regression. A scikit-learn random forest is trained on synthetic data with two different noise levels, then calibrated on a disjoint split. Compare pooled split-conformal intervals with separate cohort-calibrated intervals on a held-out test split.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
conformal-lab --seed 42 --alpha 0.1 --n 1200
pytest -q
ruff check .
```

## Method

- Split rows into training, calibration and test subsets before fitting. The model sees training rows only; absolute residuals are computed on calibration rows.
- For `n` calibration residuals and error rate `alpha`, use the `ceil((n+1)*(1-alpha))`-th sorted residual. If this rank is greater than `n`, the conservative radius is infinite, not the largest residual. Report infinite intervals separately rather than emitting invalid JSON.
- Compare a pooled residual threshold with one threshold per known cohort. Groups with fewer than `--min-group-size` calibration examples and unseen groups fall back to the pooled threshold; the report counts fallback uses.
- Test metrics report empirical coverage, mean width of finite intervals, infinite-interval counts, sample counts and fallback counts, overall and per cohort.

## Interpretation and limitations

The nominal split-conformal guarantee concerns marginal coverage under exchangeability of calibration and test examples; it does not automatically hold under distribution shift or arbitrary conditional subgroups. Per-cohort calibration can provide within-cohort marginal coverage under exchangeability within that cohort, but only where a cohort-specific threshold is used. Pooled fallback gives no within-cohort guarantee. Small groups can yield infinite intervals. Coverage measured on a small test set is an estimate, not a guarantee; wider intervals can increase coverage. Synthetic features and noise do not represent a medical or business dataset. No LLM, external API or production data is involved.
