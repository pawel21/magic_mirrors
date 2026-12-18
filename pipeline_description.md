# MAGIC-II mirror anomaly detection pipeline

## Purpose

The pipeline flags individual MAGIC-II mirror facets that look abnormal on routine webcam frames,
without any labelled defects. It learns how each of the 249 mirrors normally looks from a set of
normal frames (train), then scores every mirror on new frames (test) and lists the mirrors whose
deviation exceeds a calibrated threshold.

The method is unsupervised: "normal" is defined by the train frames, so anything that changes a
mirror's appearance relative to its own history under similar sunlight is a candidate anomaly.
Typical targets are defocused or misaligned facets, missing facets, and facets reflecting something
different from before.

## Input data

The input is a stream of 830 × 480 px webcam frames of the MAGIC-II reflector in its parking
position, taken every 10 minutes. The UTC timestamp is read from the file name (`YYYYMMDD_HHMM`),
and the Sun's altitude and azimuth are computed from it for the site (28.76° N, 17.89° W).

| Set   | Dates (2024) | Frames | Role |
|-------|--------------|-------:|------|
| train | 9–30 April   | 1062   | defines normal appearance; also used to calibrate the threshold |
| test  | 1–10 May     | 477    | frames searched for anomalies |

All test dates must come after the last train date, so that no test frame can ever be used as a
reference.

## Pipeline steps

The script `scripts/08_train_test.py` runs five steps in sequence; all thresholds live in one YAML
file (`config_train_test.yaml`). Library code is in `src/magic_mirrors/`.

1. **Frame quality control** (`qc.py`). Every train and test frame is checked using image regions
   outside the reflector, so a faulty mirror can never cause its own frame to be discarded. A frame
   is rejected if any check fails:
    - Sun altitude below 15° (night, dawn, dusk);
    - frozen frame (identical to the previous one);
    - blur: variance of the Laplacian on the ridge and domes below 40;
    - haze: median dark channel on the hillside above 110;
    - camera shift: phase correlation against a reference frame on static background, more than 1.5 px;
    - mirror grid not where the geometric model expects it (black-hat contrast of the gaps between
      facets below 2).

    Each kept frame is also classed as clear or cloudy from the share of whitish sky pixels
    (blue/red ratio below 1.3); cloudy means more than 2%.

2. **Per-mirror features** (`geometry.py`, `features.py`). A pinhole-camera model of the dish
   (17 × 17 grid without corners, paraboloid with f = 17 m, 7 fitted parameters) gives a polygon
   for each of the 249 facets. Inside each polygon, shrunk by 15% to avoid the gaps, six features
   are computed:
    - median brightness;
    - coefficient of variation (std / mean);
    - normalised interquartile range;
    - standard deviation of the Laplacian (sharpness);
    - Canny edge density, with thresholds relative to the facet's own gradients;
    - median blue/red ratio (sky reflection vs. ground or structure).

    Pixels outside the facet never enter the statistics; before neighbourhood operators the
    background is filled with the nearest facet pixel. The fraction of saturated pixels (≥ 250) is
    also stored, but only as a veto, not as a feature.

3. **Baseline from train frames only** (`baseline.py`). For each frame the pipeline selects
   reference frames that are all from train, at least 1 day and at most 45 days older, taken with
   the Sun within 6° of its current position, and with the same sky class. A frame with fewer than
   10 references is not scored. Features are then normalised twice:
    - within the frame: robust z-score (median and MAD) across mirrors of the same zone (reflecting
      sky vs. ground), which removes the common change in illumination;
    - over time: the mirror's median z-score in the references is subtracted and the result is
      divided by its robust scatter, floored at the median scatter of all mirrors so that a mirror
      with an accidentally tiny scatter does not explode.

    The result is a residual per mirror and feature: how many "normal deviations" the mirror is
    away from its own usual behaviour under the same light.

4. **Score and threshold** (`scoring.py`). The default score of a mirror is its largest absolute
   residual over the six features, which keeps an anomaly visible in only one feature.
   Alternatives are a single feature (`cov`), the mean (`manhattan`) and a Mahalanobis distance
   with Ledoit–Wolf covariance. Scores are divided by each mirror's median score on the
   calibration frames. The valid train frames are split in time: the older 70% (518 frames) are
   the fit set, the newest 30% (222 frames) the calibration set (`split.cal_fraction`). The
   threshold is the 99.8th percentile of calibration scores, i.e. a normal mirror exceeds it in
   about 0.2% of cases (7.86 for the default score).

5. **Detection on test frames.** A mirror is reported as above threshold when its score exceeds
   the threshold and less than 5% of its pixels are saturated; saturated mirrors (sun glints) are
   listed separately because their score is unreliable. An alarm is raised when a mirror is above
   threshold in at least 2 of 3 consecutive frames; the window restarts after a gap of more than
   40 minutes between frames, for example overnight.

## Outputs

The main result is `anomalie_test.csv`, one row per test file listing the mirrors above threshold
and the alarms. All files are written to the output directory given with `--out`.

| File | Content |
|------|---------|
| `anomalie_test.csv` | per test file: number of references, mirror indices above threshold with their scores, alarms, saturated mirrors above threshold, and the reason if the frame was skipped |
| `scores_test.parquet` | every test frame × mirror: score, threshold, above-threshold flag, alarm flag, saturated fraction |
| `config_used.yaml` | copy of the configuration used for the run |
| `qc.sqlite` | quality-control measures and rejection reason for every frame |
| `X.npz` | per-mirror features of all accepted frames; lets later runs skip steps 1–2 |

Mirror indices run from 0 to 248, row by row from the top-left corner of the dish.

## Interactive viewer

A Streamlit app (`app/app.py`) overlays the CSV results on the frames so each detection can be
checked by eye. It takes a frame directory and a results CSV (uploaded or given as a path) and
draws the facet outlines on the image:

- red: alarm;
- orange: above threshold, no alarm;
- grey: above threshold but saturated (unreliable).

Frames can be filtered to those with any mirror above threshold, those with an alarm, skipped
frames, or frames involving one chosen mirror. The view can be cropped to the dish, and mirror
numbers can be shown for marked mirrors, for all mirrors, or hidden. A side panel lists the
flagged mirrors sorted by score.

## Results: April → May 2024

Of 477 test frames, 327 were scored and 101 contain at least one alarm (default `max` score,
threshold 7.86). These results are not yet checked against labels.

| Stage | Train | Test |
|-------|------:|-----:|
| frames | 1062 | 477 |
| passed quality control | 976 | 472 |
| enough references (scored) | 740 | 327 |
| at least one mirror above threshold | – | 118 |
| at least one alarm | – | 101 |

The 145 test frames that passed quality control but were not scored are all cloudy: train has too
few cloudy frames taken with the Sun in a similar position. Before saturated mirrors were
excluded, 63% of all above-threshold cases were sun-glint mirrors, which is why the saturation
veto is applied.

The mirrors with the most alarms are 119 (32 frames), 135 (29), 47 and 179 (26 each), 121 and 190
(25 each), 101 (24) and 209 (23). Repeated alarms on the same facet across days are the strongest
candidates for visual inspection.

## Limitations and next steps

The main open point is validation: precision and recall are unknown until alarms are compared with
labelled frames (`scripts/06_evaluate.py`).

- **Cloudy frames are mostly unscored.** Relaxing `same_sky_class` or lowering `min_refs` would
  score them at the cost of a looser baseline and more false alarms; a longer train period is the
  cleaner fix.
- **Expected false-alarm rate.** At the 99.8th percentile about 0.2% of mirror-frame pairs exceed
  the threshold by chance, roughly 0.5 mirrors per frame; the 2-of-3 persistence rule removes most
  of these.
- **Geometry is tied to the camera setup.** The 7 projection parameters were fitted to frames from
  1–2 April 2024; if the camera moves, they must be refitted.
- **Quality-control thresholds are starting values** taken from 6 frames, not calibrated.
- **Sun glints hide mirrors.** A mirror is not assessed while more than 5% of its pixels are
  saturated.

## How to run

Run from the `magic_mirrors` directory in the `cv` conda environment. A full run on the data above
takes about 2 minutes, almost all of it feature extraction.

```bash
python scripts/08_train_test.py \
    --train <train frames dir> \
    --test  <test frames dir> \
    --out   <output dir> \
    [--config config_train_test.yaml] [--variant max] [--skip-extract]

streamlit run app/app.py
```

`--skip-extract` reuses `qc.sqlite` and `X.npz` from the output directory, so changes to the
baseline, split or scoring settings rerun in seconds. `--variant` is one of `max`, `cov`,
`manhattan`, `mahalanobis`.
