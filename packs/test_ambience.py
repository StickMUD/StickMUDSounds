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
        places = {"cave", "city", "crypt", "desert", "fire", "forest",
                  "frost", "hearth", "plains", "swamp", "trail", "village",
                  "water"}
        places |= {f"{name}-night" for name in (
            "city", "desert", "forest", "plains", "swamp", "trail",
            "village")}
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
