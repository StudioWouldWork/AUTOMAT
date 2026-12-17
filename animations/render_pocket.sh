#!/usr/bin/env bash
# Render "How you learn the funk": the pocket learner, picture and music from
# one simulation. Each part gets its own media dir so the parallel renders do
# not race on manim's text cache. Usage: ./render_pocket.sh [-ql|-qm|-qh]
set -euo pipefail
cd "$(dirname "$0")"
Q="${1:--qh}"
export PYTHONPATH="$(pwd)/../src:$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
PARTS=$(python -c "import pocket_film as p; print(len(p.PARTS))")
seq 0 $((PARTS - 1)) | xargs -P "${JOBS:-4}" -I{} sh -c \
  'manim '"$Q"' --frame_rate 30 --media_dir media/part{} pocket_film.py PocketPart{} > /tmp/manim_pocket_{}.log 2>&1 || { echo "failed: part {}"; exit 1; }'
case "$Q" in -ql) R=480p30 ;; -qm) R=720p30 ;; -qk) R=2160p30 ;; *) R=1080p30 ;; esac
mkdir -p media/pocket
: > media/pocket/video.txt
for i in $(seq 0 $((PARTS - 1))); do
  echo "file '$(pwd)/media/part$i/videos/pocket_film/$R/PocketPart$i.mp4'" >> media/pocket/video.txt
done
python pocket_film.py media/pocket/song.wav
ffmpeg -loglevel error -y -f concat -safe 0 -i media/pocket/video.txt -an -c copy media/pocket/video.mp4
ffmpeg -loglevel error -y -i media/pocket/video.mp4 -i media/pocket/song.wav \
  -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -shortest how_you_learn_the_funk.mp4
echo "wrote $(pwd)/how_you_learn_the_funk.mp4"
