: "${U:?set U first}"
mkdir -p "$U"
cd "$U"
set -e
python -m pip install --no-build-isolation --target libs --no-deps --retries 2 -i https://pypi.org/simple gymnasium==1.2.2 gym==0.26.2 gym-notices==0.1.0 torch-geometric==2.6.1 farama-notifications
python -m pip install --target libs --no-deps --no-index torch_cluster==1.6.3+pt23cu121 torch_scatter==2.1.2+pt23cu121 -f https://data.pyg.org/whl/torch-2.3.1+cu121.html --only-binary :all:
