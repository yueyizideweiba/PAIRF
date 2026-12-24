# Manuscript results and reproducibility

Run these from the repository root with Python 3.10 or later.

```bash
python pairf/publication/results.py
python pairf/publication/verify.py
```

The manuscript compares the two ranking rules on 96 starts per group. The A-group PAIRF row comes from the author-supplied aggregate in `pairf_A.csv`. That row has no matching set of replacement per-episode logs. The archived A result in `../analysis/isolation.csv` remains unchanged. Group B supports paired comparisons. The three mutually exclusive outcomes are any contact, contact-free progress of at least 45 m, and contact-free progress below 45 m.

## Recompute spatial classification

Install the prediction requirements plus Pillow, scikit-learn and OpenCV. Use the inD 15 and rounD 21 recordings, background images and Lanelet2 maps from LevelX. Place the two dataset directories under `risk_avoidability/highD_inD_exiD_rounD/`. Make the [TUM collision probability implementation](https://github.com/TUM-AVS/Collision-Probability-Estimation/tree/60bc52ad05d77d302f0bf1c57edb45c146ab5d14) available under `pairf/predict/tum/src` or on PYTHONPATH. A C++ compiler is needed for CPU integration.

```bash
cd risk_avoidability
export PYTHONPATH="$PWD:$PWD/..:${PYTHONPATH:-}"
export PAIRF_SPATIAL="$PWD/../pairf/reruns/spatial"
python ../pairf/predict/spatial.py "$PAIRF_SPATIAL"
python ../pairf/publication/verify.py "$PAIRF_SPATIAL"
```

The first entry in each array is the measured origin. The following entries are the valid shifted origins at 0.4 m spacing. The script checks 571 and 177 origins respectively. The spatial comparison uses a fixed threshold of 0.5. The AP evaluation uses the original sample cohorts. The optional renderer reads `gold.png`, `green.png` and `white.png` from PAIRF_CARS and expects SimSun under ~/.fonts.

## Document tools

The publication scripts are meant to be run with the private release's editing assets, including the Markdown manuscripts, the supplement, template, figures and spreadsheet inputs. Those assets and the licensed traffic data are excluded from this checkout. From the editing directory, run `python paper/code/build.py`, `python talk/build.py` and `python workbook.py` in this order. The workbook verifies full tables 6–7, compact table 6 and presentation slides 26–27. Set PAIRF_AUTHOR to populate author metadata.

## Ranking versus a fixed decision threshold

Run `python pairf/publication/thresholds.py path/to/ranking.csv.gz path/to/spatial results.csv` with pandas, NumPy and scikit-learn. Supply the hold-action ranking output and the editing package's spatial directory with 6736.csv and 21269.csv. The columns glr, stable, peak and w denote intensity integration, polygon-overlap peak, sampled peak and cumulative first contact. Each cohort is evaluated separately. The matched budget is the number of false positives at the sampled peak cutoff of 0.5. Both methods use their own empirical cutoffs under that budget, without splitting ties. This is a retrospective diagnostic and does not select a threshold for deployment.
