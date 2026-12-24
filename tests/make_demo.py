"""examples/demo.mid 생성: 직접 만든 짧은 곡(저작권 문제 없음). 박자가 완전히 기계적입니다."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from midiplayer.midi_io import Note, save_midi  # noqa: E402

CHORDS = [(48, 55, 60, 64), (43, 55, 59, 62), (45, 52, 57, 60), (40, 52, 55, 59),
          (41, 53, 57, 60), (48, 52, 55, 60), (41, 50, 53, 57), (43, 50, 55, 59)]
MELODY = [[76, 74, 72, 79], [74, 71, 74, 79], [72, 76, 81, 79], [71, 67, 71, 74],
          [69, 72, 77, 76], [72, 67, 72, 76], [74, 77, 81, 84], [83, 79, 74, 71]]


def demo_notes(rounds=3, beat=0.625):
    notes, t = [], 0.0
    for r in range(rounds):
        for chord, tune in zip(CHORDS, MELODY):
            for i, k in enumerate((0, 1, 2, 3, 2, 1, 2, 3)):
                notes.append(Note(t + i * beat / 2, t + (i + 1) * beat / 2, chord[k], 80))
            for i, pitch in enumerate(tune):
                notes.append(Note(t + i * beat, t + (i + 1) * beat, pitch, 80))
                if r == 1 and i % 2 == 0:
                    notes.append(Note(t + i * beat, t + (i + 2) * beat, pitch - 12 + 0, 80))
            t += 4 * beat
    for pitch in (36, 48, 55, 64, 72):
        notes.append(Note(t, t + 4 * beat, pitch, 80))
    return notes


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "examples" / "demo.mid"
    save_midi(str(out), demo_notes(), [])
    print(out)
