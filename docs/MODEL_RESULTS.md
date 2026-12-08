# Model results (synthetic data)

Produced by `python scripts/train.py` on 2026-12-08 (models `footfall_prophet_v3`, `demand_xgb_v3`; the run is reproducible: same seed, same numbers).
Walk-forward backtest: 4 folds × 28 days at the end of the history (2026-08-17 to 2026-12-07),
retraining before each fold. **Synthetic data: these numbers show the pipeline works; they
are not evidence of accuracy at a real complex.**

## WAPE (lower is better)

| Target | Scope | Model | Seasonal naive | Moving avg 28 |
|---|---|---|---|---|
| Footfall | all days | **Prophet 5.8 %** | 15.1 % | 22.8 % |
| Item demand | all items | **XGBoost 20.4 %** | 33.2 % | 29.8 % |
| Item demand | Food Court | **XGBoost 20.0 %** | 32.7 % | 29.1 % |
| Item demand | Housekeeping | **XGBoost 20.6 %** | 33.6 % | 32.2 % |
| Item demand | Facility Maintenance | **XGBoost 39.9 %** | 56.8 % | 40.4 % |

- XGBoost does **not** beat the best baseline for 1 of 21 items: FM03 LED tube lights.
- P10–P90 interval coverage: footfall 73 %, demand 73 % (ideal 80 %), see LIMITATIONS.md.

## Demo scenario forecast (P50, takeaway boxes FC01)

An ordinary weekday is about 300–340 units. Convention days: 18 Dec **715**, 19 Dec **821**, 20 Dec **859**.

SHAP explanation for FC01 on 18 Dec: base value 345 units; footfall (21,574 forecast visitors)
+262, item +48, convention day 1 +38, department +32, 28-day average −21, … → forecast 715.

## Global feature importance (mean |SHAP|, P50 model)

footfall 0.239 · department 0.043 · item 0.031 · convention_day 0.028 · dow 0.020 · rmean_7 0.018 ·
rmean_28 0.017 · lag_14 0.016 · month 0.012 · lag_7 0.011 · cinema_day 0.007 · is_festival 0.003 · is_weekend 0.002

## RAG retrieval accuracy (20 labelled questions, `inventory_ai/rag/evaluation.py`)

| Retriever | hit@1 | hit@3 |
|---|---|---|
| ChromaDB + all-MiniLM-L6-v2 embeddings (default) | **95 %** (19/20) | **100 %** (20/20) |
| TF-IDF fallback | 85 % (17/20) | 95 % (19/20) |

The questions avoid the documents' exact words on purpose. Example: "Who signs off big orders?" gets
POL-002 (approvals) from the embeddings but POL-003 (pack sizes) from TF-IDF, which only matches words.
Both missed hit@1 on "How likely should housekeeping be to avoid running out?" (expected POL-001, got POL-007).
The question set was written by us, so the scores are optimistic (see LIMITATIONS.md).
