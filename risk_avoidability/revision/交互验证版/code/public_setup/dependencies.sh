#!/usr/bin/env bash
set -e
: "${U:?set scratch directory}"
mkdir -p "$U"; cd "$U"
python -m pip install --target libs --no-deps gym==0.26.2 gym-notices==0.1.0 rich==15.0.0 markdown-it-py==4.4.0 mdurl==0.1.2 torch-geometric==2.6.1 cloudpickle==3.1.3
python -m pip install --target libs --no-deps torch_cluster==1.6.3+pt23cu121 torch_scatter==2.1.2+pt23cu121 -f https://data.pyg.org/whl/torch-2.3.1+cu121.html --only-binary :all:
