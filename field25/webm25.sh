set -eu
cd "$D"
for f in carla/{merge,cross,queue} real/{round,junction,merge,sidepass}; do
  ffmpeg -v error -y -i "$f.mp4" -an -c:v libvpx-vp9 -threads 3 -row-mt 1 -deadline realtime -cpu-used 5 -pix_fmt yuv420p -crf 28 -b:v 0 "$f.webm"
done
