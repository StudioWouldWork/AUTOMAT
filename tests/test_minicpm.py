"""The model-free parts of MiniCPM-o's audio mode: duplex units and the speak measure."""

import math

from automat.surprise.minicpm import MiniCPMo, duplex_units, speak_bits


def test_units_follow_the_duplex_clock():
    sr = 16_000
    units = duplex_units(3 * sr, sr)
    assert units == [(0, 16_560), (16_560, 32_560)]  # 1.035 s, then 1 s; 0.965 s left over
    assert duplex_units(16_559, sr) == []  # shorter than the first unit


def test_units_tile_without_gaps():
    units = duplex_units(16_000 * 60)
    for (_, end), (start, _) in zip(units, units[1:], strict=False):
        assert end == start
    assert all(b - a == 16_000 for a, b in units[1:])


def test_speak_bits():
    assert speak_bits(0.5, 0.5) == 0.0
    assert speak_bits(0.8, 0.2) == 2.0
    assert speak_bits(0.0, 1.0) < -90  # finite, very negative
    assert math.isfinite(speak_bits(0.0, 0.0))


def test_audio_mode_names_and_modality():
    m = MiniCPMo(mode="audio")
    assert m.name == "minicpm-o-audio-kl-int8"
    assert m.modality == "audio"
    assert MiniCPMo(mode="text", quantize="none").name == "minicpm-o-text"
    assert MiniCPMo(mode="text").modality == "text"
    assert MiniCPMo(mode="audio", measure="speak", quantize="4bit").name == (
        "minicpm-o-audio-speak-nf4"
    )
    assert MiniCPMo(mode="audio", measure="speak", repeat=2).name == (
        "minicpm-o-audio-speak-listen2-int8"
    )


def test_video_and_omni_mode_names_and_modality():
    assert MiniCPMo(mode="video", measure="speak").name == "minicpm-o-video-speak-int8"
    assert MiniCPMo(mode="video").modality == "video"
    assert MiniCPMo(mode="omni").name == "minicpm-o-omni-kl-int8"
    assert MiniCPMo(mode="omni").modality == "omni"
