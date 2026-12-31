# Handoff

Cross-session state for ai-chip-counts. Keep under about 40 lines; git history is the journal.

## In flight (back-end refactor, merged to `main`)

- **Canonical schema** (`docs/schema.md`, decided 2026-09-24) lives in `pipeline/chip_schema.py`.
  Each model family passes unit samples through it into `outputs/canonical/<family>/`; legacy
  CSV exports and the hand import are untouched.
- **`pipeline/build_staging.py`** merges those with the converted Nvidia "Other" and CoreWeave
  files and `staging/curated/` into `staging/`, the stand-in for Airtable. `hub/` and
  `staging/viewer-*.html` show it; `pipeline/tools/audit_vs_published.py` checks it.
- **Next:** the website switch. The six new tables are live in the real base (seeded
  2026-09-25; IDs in `pipeline/airtable_tables.json`) but nothing reads them yet
  (`docs/refactor_plan.md`). Airtable owns curated rows, chip_types and organizations; the repo
  writes only modelled rows, after a one-time transition.

## Recent changes

- 2026-12-31 (branch `tpu-q4-fy26`): TPU rerun with Broadcom Q4 FY26: 3.19M H100e (v7 1.71M, v8i
  1.48M), matching Venkat's separate run within 1%. Earlier fiscal quarters unchanged. `p_rack` may now
  differ by quarter (sheet: Q3 0.25, Q4 0.15): each draw keeps one booking percentile per customer,
  compared with each quarter's chance. Staging rebuilt. Google TPU rows pushed the same day to the three
  sales tables in both the older (live site) and new Airtable sets; owners tables and Trainium rows not pushed.
  Backups: `staging/_snapshots/*-20261231-170928.json` (local only).
- 2026-12-31: TPU v8i power now uses an unofficial 1,050 W TDP (Google's "up to 2x" Ironwood performance per
  watt; derivation in chip_types Notes), set in Airtable, `staging/chip_types.csv` and `models/tpu.py`. Google
  cumulative power through Q3 2026: 3,865 -> 4,106 MW. Pushed to the same sales tables.
- 2026-11-03: TPU model reads new `rack_prices` and `customer_mix` tabs: Anthropic's Q3 FY26 v7
  revenue may be booked as racks (`adjust_units` hook in `chip_utils`); no median-pinning blend, unlike
  the data insight's notebook.
- 2026-11-05: TPU prices are rank-matched per quarter (`quarter_price_distribution` in `chip_utils`):
  a draw keeps its price percentile across quarters, but each quarter uses its own margin range. The
  old rescaled-deflation method gave every quarter Q1 FY23's 55-70% spread. FY26 intervals narrow;
  medians move <=1.3% (v8i +3% from the Q3 revenue edit). Exports and staging rerun; validate says
  REVIEW only for v6e Q2 2026 p5 (145 vs 0 units). notebooks/tpu.ipynb not re-executed.
- 2026-10-16: merged main (Trainium H1 2026, Colab cells). `trainium_model.export_canonical`
  replaces the notebook's export cell; Trainium3 added to `pipeline/chip_type_map.csv`.
- 2026-09-30: TPU rerun with Broadcom Q3 FY26 and the new TPU v8i. v8i's 8-bit OP/s is
  Google's FP4 figure (1.01e16, kept deliberately).
  Legacy TPU by-chip exports now carry `Total TDP (W)` columns for the manual import, and
  `pipeline/validate.py` compares them. Not yet pushed to the new Airtable tables.
- 2026-09-30: `chip_schema` designer totals undercount instead of blanking when a chip lacks a
  spec (H100e, power or cost), naming the chips left out in Notes. Curated Cambricon rows keep
  Airtable's blank cost.
- 2026-09-24: schema decisions settled; ownership rule in `docs/schema.md`, section 8.
  Converted and curated rows now keep their source Notes and generation stamps, so
  rebuilding staging without new model output changes nothing.
- 2026-09-24: dropped the Quarter and Cumulative through columns; cumulative Names now read
  "… cumulative Q1 2022 through Q3 2025". The rehearsal base's tables predate this.
- 2026-09-25: real base seeded with `push_airtable --transition`; read-back matches staging
  cell for cell, and the six old tables are untouched.
- 2026-09-23: TPU cost uses the model's own prices (`models/tpu.py` `tpu_prices`, via `prices=`).
- 2026-09-22: `nvidia_owners.ipynb` drops quarters with no ownership shares (Edu's fix) and
  bases its incomplete flag on the last kept quarter; AMD canonical owners likewise stop at
  the last year with shares. Legacy outputs are unchanged.

## Open decisions

- TPU Q4 FY26 mix: the sheet's notes call the v7/v8i ranges shares of *unit shipments*, but the model
  applies them to revenue. Read as unit shares, Q4 is about 3.3M H100e (v7 1.5M, v8i 1.8M). Ask Venkat; if
  units, convert the sheet's ranges, rerun and re-push.
- AMD: the sheet's FY26 Q2 revenue range changed after the 8/28 export and the committed
  owners CSVs date from April; a rerun changes both. Owners updates for 2026 are deferred.
- Cost for Nvidia, AMD and Trainium uses `chip_types` list prices, as production does. Using the
  models' own sampled prices is a methodology change to scope separately.

- Converge with Edu's `epochutils` setup later (`docs/refactor_plan.md`, "Converging");
  `pipeline/push_airtable.py` is interim, for testing the new tables and website switch.

## Known production issues (staging is correct)

- Except: `staging/curated/` stops at Q4 2025, but Huawei and Cambricon sales through Q2 2026
  were added in Airtable on Oct 8-9 (old and new tables). Needs the pull-from-Airtable step.

- AMD power is 0 in the published cumulative-by-chip table: its chips link to the empty
  `MI300X`-style stub rows in chip_types. Delete the stubs before the transition.
- Amazon's designer-level unit median is its 5th percentile (hand-import column mapping).
- Google owner rows are from a 3/27 run; the June TPU update was never imported.

## Gotchas

- Run notebooks with `python3.11 -m pipeline.tools.run_notebook <nb>` (nbconvert is broken
  here); `python3.11 -m pipeline.tools.diff_exports --restore --only <prefix>` then restores
  legacy files whose only change is the Notes timestamp.
