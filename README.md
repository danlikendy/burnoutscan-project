# BurnoutScan

[Email activity and survey scores](https://danlikendy.github.io/burnoutscan-project/) · [Reconstruction code](audit.py) · [Aggregate reports](reports.json)

Can email activity identify records in the upper third of a burnout questionnaire? The best recall among three historical configurations was **2 out of 8**. That configuration also flagged **7 out of 20** negatives. This result gives no basis for ranking employees or making health or employment decisions.

## Reproduce the historical comparison

Run `python3 audit.py` with Python 3.10 or later. The calculation uses the standard library and reads only aggregate data. No model file, spreadsheet or network connection is required.

| Configuration | True negatives | False positives | False negatives | True positives |
| --- | ---: | ---: | ---: | ---: |
| Weighted random forest | 15 | 5 | 7 | 1 |
| Random forest with SMOTE | 13 | 7 | 6 | 2 |
| XGBoost with SMOTE | 9 | 11 | 7 | 1 |
| Always negative | 20 | 0 | 8 | 0 |

The original notebook used a single stratified 70/30 split with seed 42 and nine email features. The three reports come from zero-based cells 58, 67 and 72 of `burnout_scan.ipynb` at revision `ccf56d7aa74dbc1bdb4b33b496fa3704526c6bb8`. The class labels in the extract are translated. The last row is a calculated baseline.

For 20 negatives and 8 positives there are 21 × 9 possible confusion matrices. The script tests both classes' precision, recall and F1 plus accuracy at the original two-decimal precision. It rejects missing or ambiguous solutions. Each saved report has exactly one match. These are reconstructed counts from the saved run. No model was retrained.

## Limits and next experiment

- Survey scores were attached to demographic IDs by row order. Verify a shared key before fitting another model.
- The original target used the full survey distribution before splitting. Verify item direction and missing answers, then fit any relative cutoff on training data alone.
- The message window has no demonstrated prospective cutoff. A future prediction requires an earlier observation window and later outcome measurement.
- The forest comparison changed class weights and resampling together. Test all four combinations on identical folds. Keep SMOTE inside each training fold.
- The final notebook ranking reused training rows. It cannot serve as an out-of-sample result. The historical notebook includes file-writing cells and old application code. Do not run it as a setup script.

## Optional local integration tests

Use a clean virtual environment and run `python -m pip install -r requirements.txt` followed by `python -m pytest -q`. The suite checks the published table and both API paths using synthetic fixtures.

Start the API with `python -m uvicorn api.main:app --host 127.0.0.1`. See [local request schemas](http://127.0.0.1:8000/docs). Without a model both endpoints return HTTP 503. Only set `BURNOUTSCAN_MODEL` to a trusted local joblib artifact from a compatible environment. Loading untrusted serialized objects can execute code.

The API accepts the nine fields in `api/main.py`. Unexpected fields, including IDs, are rejected. The response now uses numeric class codes and unrounded class-1 scores. The strict cutoff is 0.5. The field named `probability` contains a model score with no established calibration. Bulk requests accept 1–1000 rows.

Use `streamlit run apps/streamlit_app.py` or `streamlit run apps/bulk_prediction_app.py` locally to exercise the endpoints. These clients use fixed synthetic inputs. The old ID lookup, CSV upload and ranking views have been retired.

[Related publication](https://esj.today/PDF/04FAVN325.pdf)
