# Sequential Joint Configuration (SJC) for saline–alkali land classification

## Included

- `sjc_selection.py`: candidate seasonal combinations and neighborhood sizes, source-window split rule, F1/AP ranking and sequential selection with cached evaluations.
- `cnn_training.py`: lightweight CNN, class-balanced source sampling, source-only Z-score standardization, neighborhood extraction, binary cross-entropy training, validation-loss-based epoch selection, and final source-only refitting. Functions are extracted from the Phase8A implementation; `select_and_fit` is a convenience wrapper added for this release.
- `gee_preprocessing.js`: core Sentinel-2 preprocessing functions extracted from Phase7A (SCL mask, reflectance scaling, median composite, spectral indices and B2 valid-observation counts).
- `requirements.txt`: Python dependencies, without claims about exact original package versions.

## Method

1. Hold out one outer target window. Reserve the last remaining source window for internal validation.
2. Evaluate seven seasonal combinations using a 9 × 9 patch.
3. Select a season by source-validation F1, with AP as tie-breaker.
4. Evaluate patch sizes 1, 3, 5, and 9 with the selected season, using the same ranking.
5. Refit the chosen configuration using all source windows and the selected number of epochs.

The code preserves the original evaluation order, including candidates used by single-factor controls. There is no outer-target evaluation in this public excerpt.

## Input contract

The CNN functions expect pre-aligned window dictionaries with:
- X: N × 39 finite feature values, ordered consistently across windows; feature names are prefixed with Spring_, Summer_ or Autumn_ (13 per season).
- y: binary reference labels, 0 or 1.
- r, c: zero-based row and column coordinates on the original 1001 × 1001 raster grid.
- names: list of feature names.

The original workflow uses 2,000 samples per class and source window, 30,000 natural-prevalence internal validation samples (or all available if fewer), training batch size 192, Adam (learning rate 0.001, weight decay 0.0001), dropout 0.2, up to 28 selection epochs, and patience 5. The internal validation checkpoint is selected by validation loss, and configuration ranking uses F1 then AP at that checkpoint.

## Data and limitations

Sentinel-2 source: Google Earth Engine collection [COPERNICUS/S2_SR_HARMONIZED](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED). The original experiment uses 2024 spring (April 1–May 31), summer (June 1–August 31) and autumn (September 15–October 31) imagery; the GEE code uses exclusive end dates.

Historical reference labels: [2020 saline–alkali land distribution dataset for western Jilin, 10 m](https://www.geodata.cn/data/datadetails.html?dataguid=245771423838895&docId=3411), National Earth System Science Data Center. Obtain the dataset through its provider and comply with its access and use conditions. Historical labels are not contemporaneous 2024 ground truth.

This release does not contain reference rasters, imagery, window files, complete data preparation and alignment code, whole-window mapping, other model baselines, trained weights, experiment outputs or scripts for reproducing reported tables and figures. It cannot reproduce the paper's reported numerical results on its own.

## Citation

Cite the archived release DOI when it has been issued. No DOI is assigned in this local draft.
