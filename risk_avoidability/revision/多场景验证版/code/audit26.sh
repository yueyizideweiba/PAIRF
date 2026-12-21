#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export V="$(cd ../field20 && pwd)" R="$(cd ../risk_avoidability && pwd)" D="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c freeze26.txt freeze_rep26.txt freeze_side26.txt
sed "s@ /opt/pairf/risk_avoidability/@ $R/@" freeze.txt|sha256sum -c -
python trialcheck25.py
python audit_open25.py
python "$V/rank4.py"
python analysis25.py dev new independent factor turn qtest qrep side
python transition25.py
sha256sum -c expected26.sha256
bash "$V/reproduce21pub.sh"
bash public/reproduce25.sh
bash public_worst_check/reproduce25.sh
(cd carla;python verify25.py;python grid25.py)
python checks25.py
echo 'Offline verification passed.'
