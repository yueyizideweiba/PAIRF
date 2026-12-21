#!/usr/bin/env bash
# Run from risk_avoidability, with the project's prediction results and licensed data in place.
set -eu
P=revision/paper
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:revision:$P:.. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$P/study" "$P/figures"
python "$P/fetch_external.py" --env
python "$P/recheck.py"
python "$P/readout.py"
python "$P/recompute.py" "$@"
python revision/dense.py --coherent
python "$P/summary.py"
python "$P/quota.py"
python "$P/arc.py"
python "$P/robust.py" "$@"
python "$P/paired_study.py" --prepare --measure
python "$P/accuracy.py"
python "$P/road_study.py"
python "$P/cases.py" extract
python "$P/maps.py"
python "$P/benchmark.py"
python "$P/grid_ablation.py"
python "$P/comparison_stats.py"
python "$P/time_check.py"
python "$P/warning_compare.py"
python "$P/examples.py"
python "$P/audit.py"
python "$P/api_check.py"
python "$P/unseen.py"
python "$P/site_audit.py"
python "$P/external_field.py"
python "$P/drift_sensitivity.py"
python "$P/external_learned.py"
python "$P/forecast_bridge.py"
python "$P/proxy_external.py"
python "$P/validation_stats.py"
python "$P/feedback.py"
python "$P/feedback.py" --continuous
python "$P/paired_control.py"
python "$P/control_report.py"
python "$P/scene_data.py"
python "$P/exposure_study.py"
python "$P/interaction.py" pilot
python "$P/interaction_run.py"
python "$P/interaction_stress.py"
python "$P/interaction_stats.py"
python "$P/interaction_guard.py"
python "$P/interaction_progress.py"
python "$P/interaction_clearance.py"
python "$P/interaction_holdout.py"
python "$P/interaction_margin_stats.py"
python "$P/field_scenes.py"
python "$P/interaction_scenes.py"
python -c 'from method import diagnostic; diagnostic()'
python "$P/illustrations.py"
python "$P/paired_plots.py"
python "$P/validation_scenes.py"
python "$P/build.py"
python "$P/source_review.py"
python "$P/bundle.py"
