#!/usr/bin/env bash
# Render the film as one funk song, with no words on screen, and stitch it with
# one continuous soundtrack. Theorem names go in a subtitle track that is off
# by default. Usage: ./render_song.sh [-ql|-qm|-qh]
set -euo pipefail
cd "$(dirname "$0")"
Q="${1:--qh}"
export PYTHONPATH="$(pwd)/../src:$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export AUTOMAT_SONG=1 AUTOMAT_WORDLESS=1
export AUTOMAT_SONIC_DIR="$(pwd)/media/sonic"
OUT=media/song

# the running order: file:Scene|subtitle (the theorems this part plays)
ORDER=(
  "song:TheOne|Intro: finding the one"
  "laws:Ledger|Verse: uncertainty_ledger, learning_is_fed_by_the_world"
  "song:Chorus|Chorus: fun is the drop in surprise (fun_bounded_by_resolvable_surprise)"
  "laws:DarkRoom|Verse: trajectory_fun_splits, dark_room_pays, fun_bounded_by_regions"
  "laws:KeepOrDrop|Verse: pattern_nucleates_iff, pattern_crystallizes, pattern_dissolves"
  "song:Chorus|Chorus"
  "laws:Flip|Verse: learning_holds_off_flip, stale_basin_triggers_flip"
  "laws:Runaround|Verse: weighted_laws_can_stall"
  "laws:Imitation|Bridge: passing_teaches_the_judge_nothing"
  "laws:Teacher|Bridge: learner_keeps_pace_with_teacher, finite_teacher_finite_learner"
  "laws:Workspace|Verse: broadcasting_never_hurts, taking_the_blocks"
  "song:Chorus|Chorus"
  "laws:TwoEquilibria|Verse: stuck_equilibrium_costs_words_forever, grounded_equilibrium_needs_no_words"
  "duplex:Duplex|Verse: grounded_equilibrium_needs_no_words, in lawlang"
  "laws:Equilibrium|Outro: in_phase_holds_iff, and the one"
)

# render each distinct scene once, in parallel
printf '%s\n' "${ORDER[@]}" | cut -d'|' -f1 | sort -u |
  xargs -P "${JOBS:-4}" -I{} sh -c 's="{}"; manim '"$Q"' --frame_rate 30 "${s%%:*}.py" "${s##*:}" > "/tmp/manim_${s##*:}.log" 2>&1 || { echo "failed: $s"; exit 1; }'
case "$Q" in -ql) R=480p30 ;; -qm) R=720p30 ;; -qk) R=2160p30 ;; *) R=1080p30 ;; esac

mkdir -p "$OUT"
: > "$OUT/video.txt"
: > "$OUT/audio.txt"
: > "$OUT/subs.srt"
t=0
i=1
stamp() { python3 -c "t=$1; h=int(t//3600); m=int(t%3600//60); s=t%60; print(f'{h:02d}:{m:02d}:{s:06.3f}'.replace('.', ','))"; }
for entry in "${ORDER[@]}"; do
  s="${entry%%|*}"
  sub="${entry#*|}"
  f="$(pwd)/media/videos/${s%%:*}/$R/${s##*:}.mp4"
  echo "file '$f'" >> "$OUT/video.txt"
  echo "file '$AUTOMAT_SONIC_DIR/sonic_${s##*:}.wav'" >> "$OUT/audio.txt"
  d="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$AUTOMAT_SONIC_DIR/sonic_${s##*:}.wav")"
  end="$(python3 -c "print($t + $d)")"
  printf '%d\n%s --> %s\n%s\n\n' "$i" "$(stamp "$t")" "$(stamp "$end")" "$sub" >> "$OUT/subs.srt"
  t="$end"
  i=$((i + 1))
done
ffmpeg -loglevel error -y -f concat -safe 0 -i "$OUT/video.txt" -an -c copy "$OUT/video.mp4"
ffmpeg -loglevel error -y -f concat -safe 0 -i "$OUT/audio.txt" -c copy "$OUT/song.wav"
ffmpeg -loglevel error -y -i "$OUT/video.mp4" -i "$OUT/song.wav" -i "$OUT/subs.srt" \
  -map 0:v -map 1:a -map 2:s -c:v copy -c:a aac -b:a 256k -c:s mov_text \
  -metadata:s:s:0 language=eng -disposition:s:0 0 -shortest laws_of_learning_song.mp4
echo "wrote $(pwd)/laws_of_learning_song.mp4 ($(python3 -c "print(round($t, 1))") s)"
