set -euo pipefail
cd "$W"/margin
for row in "$@";do
 read -ra req <<< "$row"
 name="${req[0]}"
 bash py -u capture.py --film --port "$PORT" --cases "$W/close.json" --out "$W/closecam/trial" --names "$name" --modes "${req[@]:1}"
 for m in "${req[@]:1}";do
   p="$W/closecam/trial/$name/$m"
   python -c 'import sys,json,os; p=sys.argv[1];assert json.load(open(p+".frames.json"))==list(range(136)) and os.stat(p+".bgra").st_size==136*920*920*4' "$p"
   ffmpeg -v error -threads 1 -filter_threads 1 -f rawvideo -pixel_format bgra -video_size 920x920 -framerate 20 -i "$p.bgra" -c:v libx264 -threads 2 -crf 12 -pix_fmt yuv420p -preset veryfast -y "$p.mp4"
   rm -- "$p.bgra"
 done
done
