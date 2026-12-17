#!/usr/bin/env bash
# Render every scene and stitch the film. Usage: ./render_all.sh [-ql|-qm|-qh]
set -euo pipefail
cd "$(dirname "$0")"
Q="${1:--qh}"
export PYTHONPATH="$(pwd)/../src:$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
FILM=(laws:Title laws:Ledger laws:DarkRoom laws:KeepOrDrop laws:Flip laws:Runaround laws:Imitation laws:Teacher laws:Workspace laws:TwoEquilibria duplex:Duplex laws:Equilibrium)
EXTRA=(duplex:DuplexStuck)
# 30 fps keeps a full render under ~15 minutes on 4 cores; scenes render in parallel
JOBS="${JOBS:-4}"
printf '%s\n' "${FILM[@]}" "${EXTRA[@]}" |
  xargs -P "$JOBS" -I{} sh -c 's="{}"; manim '"$Q"' --frame_rate 30 "${s%%:*}.py" "${s##*:}" > "/tmp/manim_${s##*:}.log" 2>&1 || { echo "failed: $s"; exit 1; }'
case "$Q" in -ql) R=480p30 ;; -qm) R=720p30 ;; -qk) R=2160p30 ;; *) R=1080p30 ;; esac
: > /tmp/laws_film.txt
for s in "${FILM[@]}"; do
  echo "file '$(pwd)/media/videos/${s%%:*}/$R/${s##*:}.mp4'" >> /tmp/laws_film.txt
done
ffmpeg -loglevel error -y -f concat -safe 0 -i /tmp/laws_film.txt -c copy laws_of_learning.mp4
echo "wrote $(pwd)/laws_of_learning.mp4"
