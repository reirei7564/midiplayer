"""정밀한 타이밍으로 이벤트를 내보내는 연주 스레드."""
from __future__ import annotations

import threading
import time
from bisect import bisect_left

from .engine import Performance


class RobloxOutput:
    """로블록스에 키보드 입력을 보냅니다."""

    def __init__(self, sender, focused=None, pedal_key="space", pedal_toggle=False):
        self.send, self.focused = sender, focused
        self.pedal_key, self.toggle = pedal_key, pedal_toggle
        self.held: set[str] = set()
        self.pedal_down = False

    def ready(self) -> bool:
        return self.focused is None or self.focused()

    def release(self, event):
        actions = [(k.char, False) for k in event.keys if k.char in self.held]
        self.held -= {k.char for k in event.keys}
        self.send(actions)

    def press(self, event, velocities):
        modifier = event.keys[0].modifier
        actions = [(modifier, True)] if modifier else []
        for k in event.keys:
            if k.char in self.held:
                actions.append((k.char, False))
            actions.append((k.char, True))
            self.held.add(k.char)
        if modifier:
            actions.append((modifier, False))
        self.send(actions)

    def pedal(self, down):
        if down == self.pedal_down:
            return
        self.pedal_down = down
        if self.toggle:
            self.send([(self.pedal_key, True), (self.pedal_key, False)])
        else:
            self.send([(self.pedal_key, down)])

    def silence(self):
        actions = [(c, False) for c in sorted(self.held)]
        self.held.clear()
        self.send(actions)
        self.pedal(False)

    def close(self):
        self.silence()


class SynthOutput:
    """컴퓨터 스피커로 미리 듣기."""

    def __init__(self, synth):
        self.synth = synth

    def ready(self):
        return True

    def release(self, event):
        for p in event.pitches:
            self.synth.note(p, 0)

    def press(self, event, velocities):
        for p in event.pitches:
            self.synth.note(p, velocities.get(p, 75))

    def pedal(self, down):
        self.synth.pedal(down)

    def silence(self):
        self.synth.silence()

    def close(self):
        self.synth.close()


class Player:
    """on_state(state, detail): 'countdown' | 'playing' | 'waiting' | 'paused' | 'stopped' | 'error'"""

    def __init__(self, on_state=lambda state, detail="": None):
        self.on_state = on_state
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._paused = self._running = False
        self._seek: float | None = None
        self.position = 0.0
        self.active: frozenset[int] = frozenset()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def paused(self) -> bool:
        return self._paused

    def play(self, performance: Performance, output, start: float = 0.0, countdown: float = 0.0):
        self.stop()
        self._stop.clear()
        self._paused, self._seek = False, None
        self.position = start
        self._thread = threading.Thread(target=self._guard, daemon=True,
                                        args=(performance, output, start, countdown))
        self._running = True
        self._thread.start()

    def toggle_pause(self):
        self._paused = not self._paused

    def seek(self, position: float):
        with self._lock:
            self._seek = max(0.0, position)
        self.position = max(0.0, position)

    def stop(self):
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(2.0)
        self._thread = None

    def _guard(self, perf, output, start, countdown):
        state, detail = "stopped", ""
        try:
            self._run(perf, output, start, countdown)
        except Exception as exc:
            state, detail = "error", str(exc)
        finally:
            try:
                output.close()
            except Exception as exc:
                state, detail = "error", str(exc)
            self.active = frozenset()
            self._running = False          # 알림보다 먼저 바꿔야 화면이 옳은 상태를 봅니다
            self.on_state(state, detail)

    def _run(self, perf, output, position, countdown):
        events = perf.events
        times = [e.time for e in events]
        pedal_events = [e for e in events if e.kind == "pedal"]
        pedal_times = [e.time for e in pedal_events]
        loudness: dict[int, list] = {}
        for n in perf.notes:
            loudness.setdefault(n.pitch, []).append((n.start, n.velocity))

        until = time.perf_counter() + countdown
        shown = None
        while (left := until - time.perf_counter()) > 0:
            if self._stop.is_set():
                return
            if (tick := int(left) + 1) != shown:
                shown = tick
                self.on_state("countdown", str(tick))
            time.sleep(0.02)

        i = bisect_left(times, position)
        origin = time.perf_counter() - position
        active: set[int] = set()
        mode = None
        while not self._stop.is_set():
            with self._lock:
                target, self._seek = self._seek, None
            if target is not None:
                output.silence()
                active.clear()
                position, i = target, bisect_left(times, target)
                origin = time.perf_counter() - position
                if mode == "playing":
                    mode = None

            wanted = "paused" if self._paused else "playing" if output.ready() else "waiting"
            if wanted != mode:
                if wanted == "playing":
                    origin = time.perf_counter() - position
                    k = bisect_left(pedal_times, position) - 1
                    if k >= 0 and pedal_events[k].down:
                        output.pedal(True)         # 멈췄던 곳의 페달 상태 복원
                elif mode == "playing":
                    output.silence()
                    active.clear()
                    self.active = frozenset()
                mode = wanted
                self.on_state(mode, "")
            if mode != "playing":
                time.sleep(0.03)
                continue

            position = time.perf_counter() - origin
            self.position = position
            if i >= len(events):
                return
            wait = events[i].time - position
            if wait > 0.002:
                time.sleep(min(wait - 0.0015, 0.015))
                continue
            while time.perf_counter() - origin < events[i].time:
                pass
            event = events[i]
            i += 1
            if event.kind == "press":
                velocities = {p: _nearest(loudness.get(p), event.time) for p in event.pitches}
                output.press(event, velocities)
                active.update(event.pitches)
            elif event.kind == "release":
                output.release(event)
                active.difference_update(event.pitches)
            else:
                output.pedal(event.down)
            self.active = frozenset(active)


def _nearest(items, t):
    if not items:
        return 75
    k = bisect_left(items, (t, 0))
    return min(items[max(0, k - 1): k + 2], key=lambda it: abs(it[0] - t))[1]
