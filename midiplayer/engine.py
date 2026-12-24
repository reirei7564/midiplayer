"""파일 하나를 연주 가능한 이벤트로 만드는 전체 과정."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import humanize as hz
from . import pedal as pd
from .keymap import best_transpose
from .midi_io import Note, Song, load_midi, merge_notes
from .scheduler import Event, build_events, clean_pedal

PEDAL_MODES = ("auto", "ai", "midi", "off")


@dataclass
class Settings:
    keys: int = 61
    speed: float = 1.0
    transpose: int = 0
    auto_octave: bool = True
    fold_octaves: bool = True
    humanize: float = 1.0
    tempo: float = 1.0
    timing: float = 1.0
    articulation: float = 1.0
    auto_strength: bool = True      # 이미 사람이 연주한 MIDI면 약하게
    pedal_mode: str = "auto"
    pedal_density: float = 0.0
    seed: int = 1


@dataclass
class Performance:
    notes: list[Note]
    pedal: list[tuple[float, bool]]
    events: list[Event]
    dropped: int
    transpose: int
    pedal_source: str
    strength: float
    duration: float = field(init=False)

    def __post_init__(self):
        self.duration = max([e.time for e in self.events], default=0.0)


def human_strength(grid_ratio: float) -> float:
    """격자에서 이미 벗어나 있는 연주일수록 0.2까지 약하게."""
    return 0.2 + 0.8 * min(1.0, max(0.0, (grid_ratio - 0.5) / 0.35))


class Project:
    """불러온 MIDI 하나. 설정이 바뀌어도 느린 모델 계산은 다시 쓰도록 보관합니다."""

    def __init__(self, path: str):
        self.path = path
        self.song: Song = load_midi(path)
        self.enabled = {t.index for t in self.song.tracks if not t.is_drum}
        self._cache: dict = {}

    def render(self, s: Settings) -> Performance:
        enabled = frozenset(self.enabled)
        source = merge_notes(self.song, set(enabled))
        if not source:
            raise ValueError("연주할 트랙을 하나 이상 선택해 주세요.")
        lead = min(n.start for n in source)          # 앞부분의 긴 무음 제거
        for n in source:
            n.start = (n.start - lead) / s.speed
            n.end = (n.end - lead) / s.speed
        original = [((t - lead) / s.speed, d) for t, d in self.song.pedal]

        strength = s.humanize
        if s.auto_strength:
            strength *= human_strength(self.song.grid_ratio)
        source.sort(key=lambda n: (n.start, n.pitch))
        key = (enabled, s.speed)
        if strength > 0 and key not in self._cache:
            self._cache = {key: hz.predict(source)}
        notes, remap = hz.humanize(source, hz.HumanizeSettings(
            strength, s.tempo, s.timing, s.articulation, s.seed), self._cache.get(key))

        mode = s.pedal_mode
        if mode == "auto":
            # 군데군데만 적힌 페달은 연주용으로 부족하므로 평균 15초에 한 번은 있어야 씁니다
            needed = max(4, max(n.end for n in source) / 15)
            mode = "midi" if sum(d for _, d in original) >= needed else "ai"
        if mode == "midi":
            pedal = [(remap(t), d) for t, d in original if t >= 0 or d]
        elif mode == "ai":
            pedal = pd.generate(notes, s.pedal_density)
        else:
            pedal = []
        pedal = clean_pedal([(max(0.0, t), d) for t, d in pedal])

        shift = s.transpose
        if s.auto_octave:
            shift += best_transpose([n.pitch + s.transpose for n in notes], s.keys)
        for n in notes:
            n.pitch += shift
        events, dropped = build_events(notes, pedal, s.keys, s.fold_octaves)
        return Performance(notes, pedal, events, dropped, shift, mode, strength)
