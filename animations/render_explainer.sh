#!/usr/bin/env bash
# Render the explainer scenes and stitch them. Usage: ./render_explainer.sh [-ql|-qm|-qh]
set -euo pipefail
cd "$(dirname "$0")"
Q="${1:--qh}"
SCENES=(PoolParty SurpriseParty GuestList ShutTheDoor BackToThePool AliveOrDead DeepEnd ImitationGame DemonAtTheDoor Vibes OldFriends OneTree)
# render the first scene alone so the shared text cache is warm before the parallel run
manim "$Q" --frame_rate 30 explainer.py "${SCENES[0]}" > /tmp/manim_${SCENES[0]}.log 2>&1
printf '%s\n' "${SCENES[@]:1}" |
  xargs -P "${JOBS:-4}" -I{} sh -c 'manim '"$Q"' --frame_rate 30 explainer.py {} > /tmp/manim_{}.log 2>&1 || { echo "failed: {}"; exit 1; }'
case "$Q" in -ql) R=480p30 ;; -qm) R=720p30 ;; -qk) R=2160p30 ;; *) R=1080p30 ;; esac
: > /tmp/explainer_film.txt
for s in "${SCENES[@]}"; do
  echo "file '$(pwd)/media/videos/explainer/$R/$s.mp4'" >> /tmp/explainer_film.txt
done
ffmpeg -loglevel error -y -f concat -safe 0 -i /tmp/explainer_film.txt -c copy how_to_stay_at_the_party.mp4
echo "wrote $(pwd)/how_to_stay_at_the_party.mp4"
