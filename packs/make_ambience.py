#!/usr/bin/env python3
"""
Makes the background loops for places, in sounds/ambience/.

    python3 packs/make_ambience.py [name ...]

Everything is synthesized here with numpy, so the loops are free to use and
share. Each loop is built on a circle of 64 seconds: a sound that runs past
the end goes on at the start, so the end joins the start with no cross-fade.

  * Nearly all of it is pitched: sines that glide, beat and die away. Noise,
    however it is shaped, sounds like static when it never stops, so there is
    no bed of it. Between the sounds there is quiet.
  * Slow changes are sines with a whole number of cycles in the loop.
  * Single sounds, such as a drip, wrap around the end.
  * Echo is a circular convolution.

Nothing may come back in the same shape again and again, such as a pigeon's
three notes or a hammer's even blows: that is what a listener tires of first.
Nothing may be sudden either, or sound like speech, a tune or one of the game's
effects: players listen to a screen reader over these for hours.

Output: mono, 22,050 Hz, 64 kbit/s MP3, with their loud parts all at the same
level.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Callable

import numpy as np

RATE = 22050
SECONDS = 64
FRAMES = SECONDS * RATE
LEVEL = -25.0  # the loud parts of every loop, RMS in dBFS
PEAK = 0.42    # the most a sample may reach, -7.5 dBFS
OUT = Path(__file__).resolve().parent.parent / "sounds" / "ambience"
HERTZ = np.fft.rfftfreq(FRAMES, 1 / RATE)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def db(decibels: float) -> float:
    return 10 ** (decibels / 20)


def unit(x: np.ndarray) -> np.ndarray:
    """The same sound with an RMS of 1."""
    return x / np.sqrt(np.mean(x ** 2))


def band(low: float, high: float, slope: float = 2.0) -> np.ndarray:
    """A curve over HERTZ that passes low to high, with soft edges."""
    hertz = np.maximum(HERTZ, 1e-3)
    return 1 / np.sqrt((1 + (low / hertz) ** (2 * slope)) *
                       (1 + (hertz / high) ** (2 * slope)))


def shaped(rng: np.random.Generator, curve: np.ndarray) -> np.ndarray:
    """Noise with this spectrum, which repeats without a join."""
    return unit(np.fft.irfft(np.fft.rfft(rng.standard_normal(FRAMES)) * curve,
                             FRAMES))


def filtered(x: np.ndarray, curve: np.ndarray) -> np.ndarray:
    return np.fft.irfft(np.fft.rfft(x) * curve, FRAMES)


def add(loop: np.ndarray, sound: np.ndarray, at: float, gain: float = 1.0
        ) -> None:
    """Add a single sound at a time in seconds. Its tail wraps around."""
    start = int(at * RATE)
    loop[np.arange(start, start + len(sound)) % FRAMES] += gain * sound


def clock(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * RATE)) / RATE


def bump(length: int, edge: float = 0.5) -> np.ndarray:
    """A rise and a fall; edge is the part of the length each takes."""
    ramp = max(2, int(length * edge))
    shape = np.ones(length)
    rise = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    shape[:ramp] *= rise
    shape[-ramp:] *= rise[::-1]
    return shape


def tone(hertz: np.ndarray) -> np.ndarray:
    """A sine whose pitch follows a curve, a value for each sample."""
    return np.sin(2 * np.pi * np.cumsum(hertz) / RATE)


def echo(x: np.ndarray, rng: np.random.Generator, *, decay: float,
         high: float, wet: float) -> np.ndarray:
    """The sound in a space whose echo dies away by 60 dB in decay seconds,
    losing what is above high."""
    t = clock(decay)
    tail = np.zeros(FRAMES)
    tail[:len(t)] = rng.standard_normal(len(t)) * 10 ** (-3 * t / decay)
    tail[:int(0.012 * RATE)] = 0
    tail = filtered(tail, band(80, high, 1.0))
    tail /= np.sqrt(np.sum(tail ** 2))
    return x + wet * np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(tail), FRAMES)


def spread(rng: np.random.Generator, count: int, jitter: float = 0.6
           ) -> np.ndarray:
    """Times for count sounds around the loop, uneven but never bunched."""
    gap = SECONDS / count
    return (np.arange(count) + rng.uniform(0, jitter, count)) * gap


# ---------------------------------------------------------------------------
# The loops
# ---------------------------------------------------------------------------

def bell_stroke(rng: np.random.Generator, hertz: float) -> np.ndarray:
    """A church bell: the partials of a cast bell, the high ones soonest
    gone."""
    t = clock(7)
    sound = np.zeros(len(t))
    for ratio, gain, last in ((0.5, 0.5, 6.0), (1.0, 0.9, 4.5),
                              (1.19, 0.6, 3.5), (1.5, 0.35, 2.5),
                              (2.0, 0.6, 2.2), (2.52, 0.2, 1.3),
                              (3.0, 0.15, 1.0)):
        sound += (gain * np.exp(-3.5 * t / last) *
                  np.sin(2 * np.pi * hertz * ratio * t +
                         rng.uniform(0, 2 * np.pi)))
    sound[:int(0.03 * RATE)] *= np.linspace(0, 1, int(0.03 * RATE))
    return sound * np.minimum(1, (t[-1] - t) / 0.5)


def cart(rng: np.random.Generator, seconds: float) -> np.ndarray:
    """A horse and cart that comes down the next street and goes."""
    t = clock(seconds)
    both = np.zeros(FRAMES)
    at = 0.0
    while at < seconds - 0.3:  # wheels over the stones
        x = clock(0.12)
        add(both, bump(len(x), 0.08) * np.exp(-x / 0.03) * np.sin(
            2 * np.pi * rng.uniform(110, 260) * x), at, rng.uniform(0.1, 0.5))
        at += rng.uniform(0.14, 0.34)
    at, beat = 0.2, 0
    while at < seconds - 0.3:  # hooves
        x = clock(0.12)
        add(both, bump(len(x), 0.03) * np.exp(-x / 0.02) * (
            np.sin(2 * np.pi * rng.uniform(560, 700) * x) +
            0.4 * np.sin(2 * np.pi * rng.uniform(1050, 1200) * x)), at,
            rng.uniform(0.6, 1))
        at += (0.27, 0.35)[beat % 2] * rng.uniform(0.95, 1.05)
        beat += 1
    return both[:len(t)] * np.sin(np.pi * t / seconds) ** 2


def chirp(rng: np.random.Generator) -> np.ndarray:
    """A sparrow on a roof: one to three short chirps, no two the same."""
    notes = []
    for _ in range(rng.integers(1, 4)):
        t = clock(rng.uniform(0.05, 0.11))
        x = t / t[-1]
        top = rng.uniform(2300, 3400)
        hertz = top * (1 - rng.uniform(0.1, 0.35) * (2 * x - 0.8) ** 2)
        notes += [tone(hertz) * bump(len(t)) * rng.uniform(0.5, 1),
                  np.zeros(int(rng.uniform(0.08, 0.35) * RATE))]
    return np.concatenate(notes)


def city() -> np.ndarray:
    """A city from a side street: sparrows on the roofs, two far bells that
    strike once each, and a horse and cart that passes in the next street."""
    rng = np.random.default_rng(56)
    bells = np.zeros(FRAMES)
    add(bells, bell_stroke(rng, 311), 9)
    add(bells, bell_stroke(rng, 262), 47, 0.7)
    loop = 0.11 * echo(bells, rng, decay=1.8, high=1200, wet=0.4)

    carts = np.zeros(FRAMES)
    add(carts, cart(rng, 17), 22)
    loop += 0.3 * echo(carts, rng, decay=0.5, high=1400, wet=0.25)

    roofs = np.zeros(FRAMES)
    for at in spread(rng, 30, 0.95):
        add(roofs, chirp(rng), at, rng.uniform(0.15, 1.0) ** 1.5)
    return loop + 0.28 * echo(roofs, rng, decay=0.7, high=3200, wet=0.35)


def warble(rng: np.random.Generator, base: float) -> np.ndarray:
    """A songbird's phrase: short whistles that glide up or down."""
    notes = []
    for _ in range(rng.integers(3, 7)):
        t = clock(rng.uniform(0.07, 0.17))
        x = t / t[-1]
        start, end = base * rng.uniform(0.85, 1.25, 2)
        hertz = start + (end - start) * x + 0.05 * base * np.sin(
            2 * np.pi * rng.uniform(0.5, 2) * x)
        notes += [tone(hertz) * bump(len(t)) * rng.uniform(0.5, 1),
                  np.zeros(int(rng.uniform(0.03, 0.1) * RATE))]
    return np.concatenate(notes)


def call(rng: np.random.Generator) -> np.ndarray:
    """One or two long, soft whistles, at a pitch of their own each time."""
    notes = []
    for _ in range(rng.integers(1, 3)):
        t = clock(rng.uniform(0.25, 0.5))
        start = rng.uniform(1900, 3000)
        hertz = start * (1 + rng.uniform(-0.15, 0.12) * t / t[-1])
        notes += [tone(hertz) * bump(len(t)),
                  np.zeros(int(rng.uniform(0.1, 0.3) * RATE))]
    return np.concatenate(notes)


def trill(rng: np.random.Generator, base: float) -> np.ndarray:
    """One note said quickly, rising and dying away."""
    t = clock(rng.uniform(0.8, 1.4))
    hertz = base * (1 + 0.06 * np.sin(2 * np.pi * 13 * t))
    beats = 0.5 - 0.5 * np.cos(2 * np.pi * 13 * t)
    return tone(hertz) * beats * bump(len(t), 0.4)


def trail() -> np.ndarray:
    """A road through open country on a still day: three kinds of songbird,
    most of them some way off."""
    rng = np.random.default_rng(199)
    birds = np.zeros(FRAMES)
    for at in spread(rng, 19, 0.9):
        add(birds, warble(rng, rng.uniform(2100, 3300)), at,
            rng.uniform(0.15, 0.9))
    for at in spread(rng, 9, 0.9) + 2:
        add(birds, call(rng), at, rng.uniform(0.15, 0.45))
    for at in spread(rng, 3, 0.9) + 9:
        add(birds, trill(rng, rng.uniform(3000, 3700)), at,
            rng.uniform(0.12, 0.25))
    return echo(birds, rng, decay=0.8, high=3500, wet=0.35)


def drip(rng: np.random.Generator) -> np.ndarray:
    """A drop into a pool: a tick, then a bubble whose pitch rises."""
    t = clock(0.22)
    hertz = rng.uniform(480, 1250) * (1 + rng.uniform(1.0, 2.2) * t)
    sound = tone(hertz) * np.exp(-t / rng.uniform(0.022, 0.05))
    sound[:int(0.004 * RATE)] *= np.linspace(0, 1, int(0.004 * RATE))
    return sound


def cave() -> np.ndarray:
    """A cave: water dripping into pools near and far, each drop with a long
    echo, over a hum too low to hide anything."""
    rng = np.random.default_rng(13)
    turn = 2 * np.pi * np.arange(FRAMES) / FRAMES
    hum = np.zeros(FRAMES)
    for hertz, gain in ((82, 1.0), (123, 0.5), (185, 0.2)):
        for beside in (0, 7, 11):  # cycles in the loop: a slow beat
            hum += gain * np.sin((hertz * SECONDS + beside) * turn +
                                 rng.uniform(0, 2 * np.pi))

    drips = np.zeros(FRAMES)
    for at in spread(rng, 26, 0.9):
        add(drips, drip(rng), at, rng.uniform(0.2, 1.0) ** 1.5)
    for at in spread(rng, 5):  # a run of drops into the nearest pool
        for late in np.cumsum(rng.uniform(0.25, 0.7, 3)):
            add(drips, drip(rng), at + late, rng.uniform(0.2, 0.5))
    return 0.012 * hum + echo(drips, rng, decay=2.0, high=1800, wet=0.6)


LOOPS: dict[str, Callable[[], np.ndarray]] = {
    "cave": cave, "city": city, "trail": trail}


def make(name: str) -> np.ndarray:
    """A loop's samples, leveled."""
    loop = LOOPS[name]()
    tenths = np.sqrt(np.mean(loop.reshape(-1, RATE // 10) ** 2, axis=1))
    loop *= db(LEVEL) / np.percentile(tenths, 95)
    loud = np.abs(loop) > PEAK / 2  # round off a rare peak, and no more
    loop[loud] = np.sign(loop[loud]) * PEAK / 2 * (
        1 + np.tanh(2 * np.abs(loop[loud]) / PEAK - 1))
    return loop


def write(name: str, out: Path) -> Path:
    """Write a loop as an MP3 file in the folder out."""
    out.mkdir(parents=True, exist_ok=True)
    mp3 = out / f"{name}.mp3"
    with tempfile.TemporaryDirectory() as scratch:
        wav = Path(scratch) / "loop.wav"
        with wave.open(str(wav), "wb") as sound:
            sound.setparams((1, 2, RATE, 0, "NONE", ""))
            sound.writeframes(
                np.round(make(name) * 32767).astype("<i2").tobytes())
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", wav,
             "-map_metadata", "-1", "-c:a", "libmp3lame", "-b:a", "64k", mp3],
            check=True)
    return mp3


if __name__ == "__main__":
    for loop_name in sys.argv[1:] or LOOPS:
        print(write(loop_name, OUT))
