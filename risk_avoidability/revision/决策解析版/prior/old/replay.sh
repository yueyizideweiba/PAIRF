set -eu
export OPENBLAS_NUM_THREADS=1
for tag in aligned forward shield priority;do
 case $tag in
 aligned) args="576 41361999 hold ref drop direct worst tail pair raw";;
 forward) args="1152 19366733 hold ref worst pair drop tail direct diff";;
 shield) args="576 113270011 hold ref worst pair drop tail direct diff";;
 priority) args="576 54265193 hold ref worst pair drop tail direct diff";;
 esac
 PROGRAM=${tag}27.py bash run.sh "$tag" 4 $args
 python stats27.py "$tag" | head -10
 python - "$tag" <<'PY'
import sys,os
import pandas as pd
import pathlib
for p in sorted(pathlib.Path("results").glob(sys.argv[1]+"_*.csv.gz")):
 q=pathlib.Path(os.environ['REFERENCE'])/p
 pd.testing.assert_frame_equal(pd.read_csv(q),pd.read_csv(p),check_exact=True)
print("Exact replay verified",sys.argv[1])
PY
done
