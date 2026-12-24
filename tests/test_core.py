import time

import mido
import numpy as np
import pytest

from midiplayer.engine import Project, Settings, human_strength
from midiplayer.features import PEDAL_FRACTIONS
from midiplayer.humanize import HumanizeSettings, humanize
from midiplayer.keymap import Key, best_transpose, build_keymap
from midiplayer.midi_io import Note, load_midi, merge_notes, save_midi
from midiplayer.pedal import _release_in_silence, decode, generate
from midiplayer.player import Player, RobloxOutput
from midiplayer.scheduler import MIN_GAP, MIN_HOLD, build_events, clean_pedal
from tests.make_demo import demo_notes


@pytest.fixture
def demo(tmp_path):
    path = tmp_path / "demo.mid"
    save_midi(str(path), demo_notes(), [])
    return str(path)


# ---------- 키 배열 ----------
def test_keymap_61():
    m = build_keymap(61)
    assert sorted(m) == list(range(36, 97))
    assert m[36] == Key("1") and m[37] == Key("1", "shift")
    assert m[60] == Key("t") and m[61] == Key("t", "shift")
    assert m[96] == Key("m")


def test_keymap_88_is_unique():
    m = build_keymap(88)
    assert sorted(m) == list(range(21, 109))
    assert len(set(m.values())) == 88
    assert m[21] == Key("1", "ctrl") and m[108] == Key("j", "ctrl")


def test_best_transpose_only_moves_when_needed():
    assert best_transpose([60, 64, 67], 61) == 0
    assert best_transpose([28, 31, 35, 40], 61) == 12


# ---------- MIDI ----------
def test_tempo_change_and_unclosed_note(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=480)
    a, b = mido.MidiTrack(), mido.MidiTrack()
    mid.tracks += [a, b]
    a.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    a.append(mido.MetaMessage("set_tempo", tempo=1_000_000, time=480))
    b.append(mido.Message("note_on", note=60, velocity=90, time=480))
    b.append(mido.Message("note_off", note=60, time=480))
    b.append(mido.Message("note_on", note=62, velocity=90, time=0))
    b.append(mido.MetaMessage("end_of_track", time=480))
    path = str(tmp_path / "t.mid")
    mid.save(path)
    song = load_midi(path)
    assert [t for n in song.notes for t in (n.start, n.end)] == pytest.approx([0.5, 1.5, 1.5, 2.5])


def test_bad_file(tmp_path):
    path = tmp_path / "bad.mid"
    path.write_bytes(b"not a midi")
    with pytest.raises(ValueError):
        load_midi(str(path))


def test_drums_are_skipped_by_default(tmp_path):
    mid = mido.MidiFile()
    for channel, note in ((0, 60), (9, 36)):
        t = mido.MidiTrack()
        mid.tracks.append(t)
        t.append(mido.Message("note_on", channel=channel, note=note, velocity=80))
        t.append(mido.Message("note_off", channel=channel, note=note, time=480))
    path = str(tmp_path / "d.mid")
    mid.save(path)
    song = load_midi(path)
    assert [n.pitch for n in merge_notes(song)] == [60]


def test_save_roundtrip(tmp_path):
    path = str(tmp_path / "r.mid")
    save_midi(path, [Note(0.5, 1.0, 60, 77)], [(0.5, True), (0.9, False)])
    song = load_midi(path)
    assert song.notes[0].start == pytest.approx(0.5, abs=2e-3)
    assert song.notes[0].velocity == 77
    assert [d for _, d in song.pedal] == [True, False]


# ---------- 키 입력 순서 ----------
def physical(events):
    """물리 키마다 (누른 시각, 뗀 시각)을 재구성합니다."""
    down, spans = {}, []
    for e in events:
        for k in e.keys:
            if e.kind == "press":
                assert k.char not in down, "떼지 않은 키를 다시 눌렀습니다"
                down[k.char] = e.time
            elif e.kind == "release":
                spans.append((k.char, down.pop(k.char), e.time))
    assert not down
    return spans


def test_every_press_is_visible_to_the_game():
    rng = np.random.default_rng(0)
    start = np.sort(rng.uniform(0, 20, 600))
    notes = [Note(s, s + d, int(p)) for s, d, p in
             zip(start, rng.uniform(0.001, 1, 600), rng.integers(30, 100, 600))]
    events, _ = build_events(notes, [])
    last = {}
    for char, a, b in sorted(physical(events), key=lambda s: s[1]):
        assert b - a >= MIN_HOLD - 1e-9
        if char in last:
            assert a - last[char] >= MIN_GAP - 1e-9
        last[char] = b


def test_white_and_black_on_same_key_both_play():
    events, dropped = build_events([Note(0, 1, 60), Note(0, 1, 61)], [])
    assert dropped == 0
    assert [e.pitches for e in events if e.kind == "press"] == [(60,), (61,)]


def test_chord_shares_one_shift():
    events, _ = build_events([Note(0, 1, p) for p in (60, 64, 66, 68)], [])
    assert [e.pitches for e in events if e.kind == "press"] == [(60, 64), (66, 68)]


def test_clean_pedal_alternates():
    out = clean_pedal([(0, True), (1, True), (1.0, False), (1.01, True), (2, False), (2.5, False)])
    assert [d for _, d in out] == [True, False, True, False]
    assert out[2][0] - out[1][0] >= 0.045 - 1e-9


# ---------- 모델 ----------
def test_humanize_is_reproducible_and_keeps_notes():
    notes = demo_notes()
    a, _ = humanize(notes, HumanizeSettings(seed=3))
    b, _ = humanize(notes, HumanizeSettings(seed=3))
    c, _ = humanize(notes, HumanizeSettings(seed=4))
    assert a == b and a != c
    assert sorted(n.pitch for n in a) == sorted(n.pitch for n in notes)
    assert all(n.end > n.start >= 0 for n in a)
    length = max(n.end for n in notes)
    assert max(n.end for n in a) == pytest.approx(length, rel=0.05)


def test_humanize_zero_is_identity():
    notes = sorted(demo_notes(), key=lambda n: (n.start, n.pitch))
    out, remap = humanize(notes, HumanizeSettings(amount=0))
    assert out == notes and remap(3.3) == 3.3


def test_pedal_alternates_and_ends_up():
    events = generate(demo_notes())
    assert len(events) >= 10
    assert [d for _, d in events] == [i % 2 == 0 for i in range(len(events))]


def test_pedal_change_is_inserted():
    k = len(PEDAL_FRACTIONS)
    prob = np.full((3, k + 1), 0.9)
    prob[:, -1] = [0.0, 0.9, 0.0]
    events = decode(prob, np.array([0.0, 1.0, 2.0]), np.ones(3))
    assert [d for _, d in events] == [True, False, True]
    assert 1.0 <= events[1][0] < 1.3


def test_pedal_lifts_in_long_silence():
    events = _release_in_silence([(0.0, True)], np.array([0.0, 10.0]), np.array([1.0, 11.0]))
    assert events == [(0.0, True), (1.4, False), (10.0, True), (11.4, False)]


def test_strength_detects_human_performance():
    assert human_strength(1.0) == 1.0
    assert human_strength(0.2) == pytest.approx(0.2)


# ---------- 전체 과정 ----------
@pytest.mark.parametrize("keys", [61, 88])
@pytest.mark.parametrize("mode", ["auto", "ai", "midi", "off"])
def test_render(demo, keys, mode):
    perf = Project(demo).render(Settings(keys=keys, pedal_mode=mode))
    assert perf.pedal_source == {"auto": "ai"}.get(mode, mode)
    assert bool(perf.pedal) == (mode in ("auto", "ai"))
    assert [e.time for e in perf.events] == sorted(e.time for e in perf.events)
    physical(perf.events)


def test_original_pedal_is_kept(tmp_path):
    path = str(tmp_path / "p.mid")
    pedal = [(t + o, d) for t in range(10) for o, d in ((0.1, True), (0.9, False))]
    save_midi(path, demo_notes(), pedal)
    perf = Project(path).render(Settings())
    assert perf.pedal_source == "midi" and len(perf.pedal) == 20


def test_sparse_pedal_falls_back_to_ai(tmp_path):
    path = str(tmp_path / "p.mid")
    save_midi(path, [Note(i, i + 1, 60) for i in range(200)],
              [(t + o, d) for t in range(5) for o, d in ((0.1, True), (0.9, False))])
    assert Project(path).render(Settings()).pedal_source == "ai"


# ---------- 연주 ----------
class Recorder:
    def __init__(self):
        self.log, self.down = [], set()

    def __call__(self, actions):
        for key, down in actions:
            self.log.append((time.perf_counter(), key, down))
            (self.down.add if down else self.down.discard)(key)


def run_player(perf, output, during=lambda p: None):
    states = []
    player = Player(lambda s, d="": states.append((s, d)))
    player.play(perf, output)
    during(player)
    limit = time.time() + 10
    while player.running and time.time() < limit:
        time.sleep(0.01)
    assert not player.running
    return states


def short_perf(tmp_path):
    path = str(tmp_path / "s.mid")
    save_midi(path, [Note(i * 0.1, i * 0.1 + 0.08, 60 + i) for i in range(12)], [])
    return Project(path).render(Settings(humanize=0, pedal_mode="ai"))


def test_player_timing_and_release(tmp_path):
    perf, rec = short_perf(tmp_path), Recorder()
    states = run_player(perf, RobloxOutput(rec))
    assert states[-1] == ("stopped", "") and not rec.down
    pressed = [t for t, k, d in rec.log if d and k not in ("shift", "space")]
    wanted = [e.time for e in perf.events if e.kind == "press"]
    error = np.diff(pressed) - np.diff(wanted)
    assert len(pressed) == 12 and np.abs(error).max() < 0.02


def test_player_waits_for_focus_and_releases_keys(tmp_path):
    rec, focus = Recorder(), [True]

    def during(player):
        time.sleep(0.35)
        focus[0] = False
        time.sleep(0.15)
        assert not rec.down
        count = len(rec.log)
        time.sleep(0.3)
        assert len(rec.log) == count
        focus[0] = True
    states = run_player(short_perf(tmp_path), RobloxOutput(rec, lambda: focus[0]), during)
    assert "waiting" in [s for s, _ in states]
    assert len({k for _, k, d in rec.log if d and k not in ("shift", "space")}) == 7


def test_player_reports_errors(tmp_path):
    def broken(actions):
        if actions:
            raise OSError("차단됨")
    states = run_player(short_perf(tmp_path), RobloxOutput(broken))
    assert states[-1] == ("error", "차단됨")
