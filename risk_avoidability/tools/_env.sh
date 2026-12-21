# source 这个文件来设定数据路径（数据集在项目内 highD_inD_exiD_rounD/ 下）
# P 由当前脚本位置自动推导，换会话 / 换机器都不用改。
export P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export D=$P/highD_inD_exiD_rounD
export AVF_DATA_HIGHD=$D/highD-dataset/highD-dataset-v1.0/data
export AVF_DATA_IND=$D/inD-dataset/data
export AVF_DATA_ROUND=$D/rounD-dataset/data
export AVF_DATA_EXID=$D/exiD-dataset/data
export TMPDIR=${TMPDIR:-/tmp}
mkdir -p "$TMPDIR"
