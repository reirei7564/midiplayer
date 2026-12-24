"""MIDI 파일 읽기/쓰기. 모든 시각은 초 단위입니다."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field

import mido


@dataclass
class Note:
    start: float
    end: float
    pitch: int
    velocity: int = 80
    track: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Track:
    index: int
    name: str
    program: int
    is_drum: bool
    count: int


@dataclass
class Song:
    notes: list[Note]
    tracks: list[Track]
    pedal: list[tuple[float, bool]] = field(default_factory=list)
    bpm: float = 120.0
    # 음 시작점이 박자 격자에 얼마나 정확히 놓여 있는지 (1.0 = 완전히 기계적)
    grid_ratio: float = 1.0

    @property
    def duration(self) -> float:
        return max((n.end for n in self.notes), default=0.0)


class TempoMap:
    def __init__(self, changes: list[tuple[int, int]], ticks_per_beat: int):
        self.tpb = ticks_per_beat
        self.ticks, self.times, self.tempi = [0], [0.0], [500_000]
        for tick, tempo in sorted(changes, key=lambda c: c[0]):
            now = self.seconds(tick)
            if tick == self.ticks[-1]:
                self.tempi[-1] = tempo
            else:
                self.ticks.append(tick)
                self.times.append(now)
                self.tempi.append(tempo)

    def seconds(self, tick: int) -> float:
        i = bisect_right(self.ticks, tick) - 1
        return self.times[i] + (tick - self.ticks[i]) * self.tempi[i] / (1e6 * self.tpb)

    def main_bpm(self, end_tick: int) -> float:
        """가장 오래 유지된 템포."""
        held: dict[int, float] = defaultdict(float)
        for i, tempo in enumerate(self.tempi):
            stop = self.ticks[i + 1] if i + 1 < len(self.ticks) else max(end_tick, self.ticks[i])
            held[tempo] += (stop - self.ticks[i]) * tempo
        tempo = max(held, key=held.get)
        return 60e6 / tempo if tempo else 120.0


def _grid_ratio(ticks: list[int], tpb: int) -> float:
    """8분의 1박(32분음표) 또는 12분의 1박(셋잇단) 격자에 놓인 음의 비율."""
    if not ticks:
        return 1.0
    tol = max(1.0, tpb * 0.006)
    hits = 0
    for t in ticks:
        if any(abs(t / g - round(t / g)) * g <= tol for g in (tpb / 8, tpb / 12)):
            hits += 1
    return hits / len(ticks)


def load_midi(path: str) -> Song:
    try:
        midi = mido.MidiFile(path, clip=True)
    except Exception as exc:  # mido는 손상된 파일에서 여러 종류의 예외를 냅니다
        raise ValueError(f"MIDI 파일을 읽을 수 없습니다: {exc}") from exc

    tpb = midi.ticks_per_beat
    if tpb <= 0 or tpb >= 0x8000:
        raise ValueError("SMPTE 시간 형식의 MIDI는 지원하지 않습니다.")

    changes, absolute = [], []
    for track in midi.tracks:
        tick, events = 0, []
        for msg in track:
            tick += msg.time
            events.append((tick, msg))
            if msg.type == "set_tempo":
                changes.append((tick, msg.tempo))
        absolute.append(events)
    tempo = TempoMap(changes, tpb)

    notes: list[Note] = []
    tracks: list[Track] = []
    onset_ticks: list[int] = []
    pedal_raw: list[tuple[int, int, int]] = []
    for index, events in enumerate(absolute):
        name, programs, channels = f"트랙 {index + 1}", [], set()
        open_notes: dict[tuple[int, int], deque] = defaultdict(deque)
        found: list[tuple[int, int, int, int]] = []
        last_tick = events[-1][0] if events else 0
        for tick, msg in events:
            if msg.type == "track_name" and msg.name.strip("\x00 "):
                name = _fix_text(msg.name.strip("\x00 "))
            elif msg.type == "program_change":
                programs.append(msg.program)
            elif msg.type == "control_change" and msg.control == 64:
                pedal_raw.append((tick, msg.channel, msg.value))
            elif msg.type == "note_on" and msg.velocity > 0:
                open_notes[msg.channel, msg.note].append((tick, msg.velocity))
                channels.add(msg.channel)
            elif msg.type in ("note_off", "note_on"):
                queue = open_notes[msg.channel, msg.note]
                if queue:
                    start, velocity = queue.popleft()
                    if tick > start:
                        found.append((start, tick, msg.note, velocity))
        for (_, pitch), queue in open_notes.items():  # 끝나지 않은 음은 트랙 끝에서 닫습니다
            for start, velocity in queue:
                if last_tick > start:
                    found.append((start, last_tick, pitch, velocity))
        if not found:
            continue
        drum = channels == {9}
        tracks.append(Track(index, name, programs[0] if programs else 0, drum, len(found)))
        for start, end, pitch, velocity in found:
            notes.append(Note(tempo.seconds(start), tempo.seconds(end), pitch, velocity, index))
            if not drum:
                onset_ticks.append(start)

    if not notes:
        raise ValueError("이 MIDI 파일에는 음표가 없습니다.")

    notes.sort(key=lambda n: (n.start, n.pitch))
    pedal, down, state = [], {}, False
    for tick, channel, value in sorted(pedal_raw, key=lambda p: p[0]):
        down[channel] = value >= 64
        now = any(down.values())
        if now != state:
            pedal.append((tempo.seconds(tick), now))
            state = now
    end_tick = max((ev[-1][0] for ev in absolute if ev), default=0)
    return Song(notes, tracks, pedal, tempo.main_bpm(end_tick), _grid_ratio(onset_ticks, tpb))


def _fix_text(text: str) -> str:
    """mido는 latin-1로 읽으므로 한글 트랙 이름을 복원합니다."""
    raw = text.encode("latin-1", "ignore")
    for encoding in ("utf-8", "cp949"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return text


def merge_notes(song: Song, enabled: set[int] | None = None) -> list[Note]:
    """선택한 트랙을 합치고 동시에 겹친 같은 음을 하나로 만듭니다."""
    if enabled is None:
        enabled = {t.index for t in song.tracks if not t.is_drum}
    out: list[Note] = []
    last: dict[int, Note] = {}
    for n in song.notes:
        if n.track not in enabled:
            continue
        prev = last.get(n.pitch)
        if prev and n.start - prev.start < 0.02:
            prev.end = max(prev.end, n.end)
            prev.velocity = max(prev.velocity, n.velocity)
            continue
        if prev and prev.end > n.start:
            prev.end = n.start
        copy = Note(n.start, n.end, n.pitch, n.velocity, n.track)
        out.append(copy)
        last[n.pitch] = copy
    return out


def save_midi(path: str, notes: list[Note], pedal: list[tuple[float, bool]]) -> None:
    tpb, tempo = 480, 500_000
    events = []
    for n in notes:
        events.append((n.start, 2, mido.Message("note_on", note=n.pitch, velocity=n.velocity)))
        events.append((n.end, 0, mido.Message("note_off", note=n.pitch, velocity=0)))
    for t, down in pedal:
        events.append((t, 1, mido.Message("control_change", control=64, value=127 if down else 0)))
    events.sort(key=lambda e: (e[0], e[1]))
    midi = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo))
    last = 0
    for t, _, msg in events:
        tick = max(last, round(t * tpb * 1e6 / tempo))
        track.append(msg.copy(time=tick - last))
        last = tick
    midi.save(path)
