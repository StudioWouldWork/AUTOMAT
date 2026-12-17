"""Turn the downloaded story datasets into what the bench reads. Run once on the GPU box.

    uv run python scripts/prepare_stories.py DATA_DIR

DATA_DIR (outside the repo) must hold:
    nfrd/osf/                  Naturalistic Free Recall, OSF h2pkv (all of it)
    nfrd/code/segmentation/    rep_results.csv, alldata_run2.mat (github phoebsc/
                               Naturalistic-Free-Recall-Dataset, copied from Zenodo 5071942)
    narratives/stimuli/pieman_audio.wav   OpenNeuro ds002345 stimuli
    michelmann2021/            optional: alldata_run1.mat from Zenodo 5071942, anywhere below

and gets:
    derived/stories.jsonl            the five sessions in the common format (pieman on the
                                     Narratives clock, the NFRD stories on theirs)
    derived/human/pieman.run2.json   share of annotators per second, consensus boundaries
    derived/human/pieman.run1.json   the same for run 1, when the Zenodo data is there
    derived/recalls.jsonl            one participant's recall of one story per line
"""

import json
import subprocess
import sys
from pathlib import Path

import scipy.io as sio
import soundfile as sf

from automat.data import write_sessions
from automat.data.stories import (
    NFRD_STORIES,
    agreement_curve,
    consensus_boundaries,
    read_michelmann_words,
    read_recalls,
    read_textgrid_words,
    story_session,
)

data = Path(sys.argv[1]).expanduser().resolve()
osf = data / "nfrd" / "osf"
stim = osf / "experiment_materials" / "stimuli"
seg = data / "nfrd" / "code" / "segmentation"
out = data / "derived"
(out / "human").mkdir(parents=True, exist_ok=True)

sessions = []
pieman_wav = data / "narratives" / "stimuli" / "pieman_audio.wav"
pieman_words = read_michelmann_words(seg / "rep_results.csv")
sessions.append(
    story_session(
        "pieman",
        (stim / "pieman_transcript.txt").read_text(encoding="utf-8"),
        pieman_words,
        media=str(pieman_wav),
        duration=sf.info(str(pieman_wav)).duration,
    )
)
for story in NFRD_STORIES[1:]:
    mp3 = stim / "audio" / f"{story}_audio.mp3"
    wav = out / "audio" / f"{story}.wav"
    if not wav.exists():
        wav.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(mp3), "-ac", "1", "-ar", "16000", str(wav)],
            check=True,
        )
    sessions.append(
        story_session(
            story,
            (stim / f"{story}_transcript.txt").read_text(encoding="utf-8"),
            read_textgrid_words(stim / f"{story}_aligned.TextGrid"),
            media=str(wav),
            duration=sf.info(str(wav)).duration,
        )
    )
write_sessions(sessions, out / "stories.jsonl")
print(out / "stories.jsonl", [(s.id, len(s.lines)) for s in sessions])

speech = (pieman_words[0].t_start, pieman_words[-1].t_end)
runs = {"run2": seg / "alldata_run2.mat"}
run1 = next(data.glob("michelmann2021/**/alldata_run1.mat"), None)
if run1 is not None:
    runs["run1"] = run1
for run, path in runs.items():
    presses = sio.loadmat(str(path))[f"alldata_{run}"]
    ref = {
        "clip": "pieman",
        "source": f"Michelmann et al. 2021, {run}, {presses.shape[0]} annotators",
        "start": speech[0],
        "end": speech[1],
        "agreement": agreement_curve(presses).round(5).tolist(),
        "boundaries": consensus_boundaries(presses).round(3).tolist(),
    }
    dest = out / "human" / f"pieman.{run}.json"
    dest.write_text(json.dumps(ref), encoding="utf-8")
    print(dest, len(ref["boundaries"]), "boundaries")

with (out / "recalls.jsonl").open("w", encoding="utf-8") as f:
    n = 0
    for story in NFRD_STORIES:
        for participant, text in read_recalls(osf / "data" / "recall_transcripts", story).items():
            f.write(json.dumps({"story": story, "participant": participant, "text": text}) + "\n")
            n += 1
print(out / "recalls.jsonl", n, "recalls")
