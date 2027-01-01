"""Tests for the background loops. Run from the repository's root:

    python3 -m unittest packs.test_ambience

They need numpy and ffmpeg. Each loop is measured as a player gets it, after
the MP3 file is turned into samples again.
"""

import tempfile
import unittest
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from packs import build, make_ambience

RATE = 22050
FRAMES = 64 * RATE


def render(name: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as scratch:
        wav = Path(scratch) / "loop.wav"
        build.to_wav(make_ambience.write(name, Path(scratch)), wav)
        with wave.open(str(wav)) as sound:
            data = sound.readframes(sound.getnframes())
    return np.frombuffer(data, "<i2") / 32768


def level(samples: np.ndarray) -> np.ndarray:
    """Decibels under full scale, for each row."""
    return 20 * np.log10(np.sqrt(np.mean(samples ** 2, axis=-1)) + 1e-9)


def slides(loop: np.ndarray) -> list[str]:
    """Each time the loudest pitch above 240 Hz holds for half a second and
    moves by more than a semitone."""
    size, step = 2048, RATE // 40
    starts = np.arange(0, FRAMES - size, step)
    spectra = np.abs(np.fft.rfft(
        loop[starts[:, None] + np.arange(size)] * np.hanning(size)))
    hertz = np.fft.rfftfreq(size, 1 / RATE)
    spectra[:, (hertz < 240) | (hertz > 5000)] = 0
    pitch, loud = hertz[spectra.argmax(1)], spectra.max(1)
    heard = loud > 0.06 * np.percentile(loud, 99)
    found, first = [], 0
    for at in range(1, len(starts) + 1):
        if (at < len(starts) and heard[at] and heard[at - 1] and
                abs(pitch[at] - pitch[at - 1]) <=
                max(25, 0.05 * pitch[at - 1])):
            continue
        held = pitch[first:at]
        if (at - first) * step >= RATE / 2 and held.max() > 1.06 * held.min():
            found.append(f"{first * step / RATE:.1f} s: "
                         f"{held.min():.0f}-{held.max():.0f} Hz")
        first = at
    return found


class Loops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = list(make_ambience.LOOPS)
        with ProcessPoolExecutor() as pool:
            cls.loops = dict(zip(names, pool.map(render, names)))

    def each(self):
        for name, loop in self.loops.items():
            with self.subTest(name):
                yield loop

    def test_every_place_has_its_loop(self):
        places = {"castle", "cave", "city", "crypt", "desert", "dock",
                  "dwarven", "fire", "forest", "frost", "garden", "hearth",
                  "mine", "mountain", "plains", "ruins", "sewer", "shore",
                  "stream", "swamp", "trail", "village", "water"}
        places |= {f"{name}-night" for name in (
            "city", "desert", "forest", "mountain", "plains", "ruins",
            "swamp", "trail", "village")}
        self.assertEqual(set(make_ambience.LOOPS), places)
        self.assertEqual({file.name for file in make_ambience.OUT.iterdir()},
                         {f"{name}.mp3" for name in places})

    def test_length(self):
        # A frame more or less would be a gap at the join.
        for loop in self.each():
            self.assertEqual(len(loop), FRAMES)

    def test_the_join(self):
        for loop in self.each():
            steps = np.abs(np.diff(loop))
            self.assertLessEqual(abs(loop[0] - loop[-1]),
                                 np.percentile(steps, 99.9))

    def test_the_level_holds_over_the_join(self):
        for loop in self.each():
            around = np.concatenate([loop[-RATE // 10:], loop[:RATE // 10]])
            windows = level(loop.reshape(-1, RATE // 5))
            self.assertGreaterEqual(level(around), windows.min() - 1)
            self.assertLessEqual(level(around), windows.max() + 1)

    def test_loudness(self):
        # The loud parts are what a player sets the volume by. The quiet
        # between them doesn't count.
        for loop in self.each():
            loud = np.percentile(level(loop.reshape(-1, RATE // 10)), 95)
            self.assertTrue(-27 <= loud <= -23, loud)
            self.assertLess(20 * np.log10(np.abs(loop).max()), -6)

    def test_nothing_sudden(self):
        for loop in self.each():
            windows = level(loop.reshape(-1, RATE // 10))
            self.assertLessEqual(windows.max() - np.percentile(windows, 95), 7)

    def test_no_hiss(self):
        # Wind, air and a crowd made from noise sound like static. Above the
        # hum of a cave, a loop is all but silent between its sounds.
        for loop in self.each():
            spectrum = np.fft.rfft(loop)
            spectrum[np.fft.rfftfreq(FRAMES, 1 / RATE) < 300] = 0
            windows = level(np.fft.irfft(spectrum, FRAMES)
                            .reshape(-1, RATE // 10))
            floor = np.percentile(windows, 10)
            self.assertLess(floor, np.percentile(windows, 95) - 30)

    def test_nothing_wails(self):
        # A tone that is held and slides, such as a creaking beam, wails when
        # it comes back every few seconds. In these loops it's a bird, a frog,
        # an owl, a drop or a howl, which the owner heard and approved.
        approved = {"cave", "city", "desert", "fire", "forest", "plains",
                    "swamp", "trail", "village", "desert-night",
                    "forest-night", "plains-night", "swamp-night",
                    "trail-night", "village-night"}
        for name in set(self.loops) - approved:
            with self.subTest(name):
                self.assertEqual(slides(self.loops[name]), [])

    def test_no_long_silence(self):
        # A long gap sounds as if the loop had stopped.
        for loop in self.each():
            heard = level(loop.reshape(-1, RATE)) > -50
            gap = longest = 0
            for second in np.tile(heard, 2):
                gap = 0 if second else gap + 1
                longest = max(longest, gap)
            self.assertLessEqual(longest, 4)

    def test_same_every_time(self):
        for name in make_ambience.LOOPS:
            with self.subTest(name):
                np.testing.assert_array_equal(make_ambience.make(name),
                                              make_ambience.make(name))
