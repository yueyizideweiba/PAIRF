set -eu
python tables.py mixed > mixed_stats.log
python overlaps.py
python check.py mixed mixed.csv > mixed_geo.log
