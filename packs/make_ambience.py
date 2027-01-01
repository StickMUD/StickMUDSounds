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
A held tone that slides, such as a creaking beam, wails when it comes every few
seconds. Nothing may be sudden either, or sound like speech, a tune or one of
the game's effects: players listen to a screen reader over these for hours.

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


def hum(rng: np.random.Generator, notes: tuple[tuple[int, float], ...]
        ) -> np.ndarray:
    """A low, steady sound that swells and fades slowly: for each pitch and
    gain, three sines a little apart."""
    turn = 2 * np.pi * np.arange(FRAMES) / FRAMES
    return sum(gain * np.sin((hertz * SECONDS + beside) * turn +
                             rng.uniform(0, 2 * np.pi))
               for hertz, gain in notes for beside in (0, 7, 11))


def cave() -> np.ndarray:
    """A cave: water dripping into pools near and far, each drop with a long
    echo, over a hum too low to hide anything."""
    rng = np.random.default_rng(13)
    low = hum(rng, ((82, 1.0), (123, 0.5), (185, 0.2)))

    drips = np.zeros(FRAMES)
    for at in spread(rng, 26, 0.9):
        add(drips, drip(rng), at, rng.uniform(0.2, 1.0) ** 1.5)
    for at in spread(rng, 5):  # a run of drops into the nearest pool
        for late in np.cumsum(rng.uniform(0.25, 0.7, 3)):
            add(drips, drip(rng), at + late, rng.uniform(0.2, 0.5))
    return 0.012 * low + echo(drips, rng, decay=2.0, high=1800, wet=0.6)


def thrush(rng: np.random.Generator) -> np.ndarray:
    """A few slow, flute-like notes, each at a pitch of its own."""
    notes = []
    for _ in range(rng.integers(2, 5)):
        t = clock(rng.uniform(0.14, 0.42))
        x = t / t[-1]
        start, end = rng.uniform(1300, 2400) * np.array(
            [1, rng.uniform(0.8, 1.2)])
        hertz = start + (end - start) * x ** 2
        notes += [(tone(hertz) + 0.12 * tone(2 * hertz)) *
                  bump(len(t), 0.35) * rng.uniform(0.5, 1),
                  np.zeros(int(rng.uniform(0.06, 0.3) * RATE))]
    return np.concatenate(notes)


def forest() -> np.ndarray:
    """Under trees: a thrush and smaller, higher birds, near and far, with
    the echo of a wood."""
    rng = np.random.default_rng(169)
    birds = np.zeros(FRAMES)
    for at in spread(rng, 15, 0.9):
        add(birds, thrush(rng), at, rng.uniform(0.2, 0.52))
    for at in spread(rng, 11, 0.9) + 1:
        add(birds, warble(rng, rng.uniform(3300, 4300)), at,
            rng.uniform(0.08, 0.3))
    return echo(birds, rng, decay=1.7, high=3000, wet=0.6)


def lark(rng: np.random.Generator) -> np.ndarray:
    """A lark high over a field: a long run of quick notes, no two alike."""
    notes = []
    for _ in range(rng.integers(18, 42)):
        t = clock(rng.uniform(0.04, 0.12))
        start, end = rng.uniform(2300, 4100) * np.array(
            [1, rng.uniform(0.75, 1.3)])
        notes += [tone(np.linspace(start, end, len(t))) * bump(len(t)) *
                  rng.uniform(0.3, 1),
                  np.zeros(int(rng.uniform(0.01, 0.07) * RATE))]
    run = np.concatenate(notes)
    return run * bump(len(run), 0.4)


def cricket(rng: np.random.Generator) -> np.ndarray:
    """One chirrup of a cricket: a few pulses of one high note."""
    pitch = rng.uniform(3500, 4300)
    notes = []
    for _ in range(rng.integers(2, 7)):
        t = clock(rng.uniform(0.018, 0.03))
        notes += [tone(np.full(len(t), pitch)) * bump(len(t)),
                  np.zeros(int(rng.uniform(0.015, 0.035) * RATE))]
    chirrup = np.concatenate(notes)
    return chirrup * bump(len(chirrup), 0.3)


def hawk(rng: np.random.Generator) -> np.ndarray:
    """A hawk a long way up: one thin cry that falls."""
    t = clock(rng.uniform(0.9, 1.4))
    x = t / t[-1]
    hertz = rng.uniform(2300, 2800) * (1 + 0.1 * np.sin(np.pi * x) -
                                       0.3 * x ** 1.5)
    return (tone(hertz) + 0.2 * tone(2 * hertz)) * bump(len(t), 0.35)


def plains() -> np.ndarray:
    """Open grassland: a lark far overhead, crickets in the grass, and a hawk
    twice."""
    rng = np.random.default_rng(84)
    sky = np.zeros(FRAMES)
    for at in spread(rng, 8, 0.8):
        add(sky, lark(rng), at, rng.uniform(0.15, 0.55))
    add(sky, hawk(rng), 20, 0.24)
    add(sky, hawk(rng), 49, 0.15)
    loop = echo(sky, rng, decay=0.9, high=3200, wet=0.35)
    for at in spread(rng, 26, 0.95):
        add(loop, cricket(rng), at, rng.uniform(0.06, 0.3))
    return loop


def pod(rng: np.random.Generator) -> np.ndarray:
    """Dry seeds that shift in a pod: a scatter of tiny wooden ticks."""
    sound = np.zeros(int(1.6 * RATE))
    for at in np.sort(rng.beta(2, 3, rng.integers(6, 15))) * 1.4:
        t = clock(0.05)
        tick = bump(len(t), 0.03) * np.exp(-t / 0.007) * np.sin(
            2 * np.pi * rng.uniform(1300, 2600) * t)
        start = int(at * RATE)
        sound[start:start + len(t)] += tick * rng.uniform(0.3, 1)
    return sound


def gecko(rng: np.random.Generator) -> np.ndarray:
    """A small lizard: a few dry little barks that fall in pitch."""
    notes = []
    for _ in range(rng.integers(1, 5)):
        t = clock(rng.uniform(0.05, 0.1))
        hertz = rng.uniform(1100, 1700) * (1 - 0.3 * t / t[-1])
        notes += [(tone(hertz) + 0.4 * tone(2 * hertz)) * bump(len(t), 0.3),
                  np.zeros(int(rng.uniform(0.09, 0.4) * RATE))]
    return np.concatenate(notes)


def desert() -> np.ndarray:
    """Hot, empty land: dunes that hum far off, dry seeds that tick in a pod,
    a small lizard, and one bird a long way away."""
    rng = np.random.default_rng(77)
    turn = 2 * np.pi * np.arange(FRAMES) / FRAMES
    loop = 0.022 * hum(rng, ((98, 1.0), (147, 0.5), (201, 0.3))) * (
        0.55 - 0.45 * np.cos(3 * turn))
    life = np.zeros(FRAMES)
    for at in spread(rng, 15, 0.9):
        add(life, pod(rng), at, rng.uniform(0.3, 1.0))
    for at in spread(rng, 9, 0.9) + 3:
        add(life, gecko(rng), at, rng.uniform(0.08, 0.3))
    for at in (13, 41, 57):
        add(life, hawk(rng)[::-1], at, rng.uniform(0.05, 0.13))
    return loop + echo(life, rng, decay=0.6, high=2600, wet=0.2)


def link(rng: np.random.Generator) -> np.ndarray:
    """A chain that shifts by itself, far off: a few soft clinks."""
    sound = np.zeros(int(2.2 * RATE))
    for at in np.sort(rng.uniform(0, 1.2, rng.integers(2, 6))):
        t = clock(0.8)
        base = rng.uniform(1150, 1900)
        clink = sum(gain * np.exp(-t / last) * np.sin(
            2 * np.pi * base * ratio * t)
            for ratio, gain, last in ((1, 1, 0.12), (1.47, 0.6, 0.08),
                                      (2.09, 0.3, 0.05)))
        start = int(at * RATE)
        sound[start:start + len(t)] += (clink * bump(len(t), 0.01) *
                                        rng.uniform(0.3, 1))
    return sound


def crypt() -> np.ndarray:
    """A burial vault: a very low hum, grit that falls from old stone, a rare
    drop of water and a chain, all with a long echo."""
    rng = np.random.default_rng(1666)
    low = hum(rng, ((73, 1.0), (104, 0.6), (155, 0.25)))
    vault = np.zeros(FRAMES)
    for at in spread(rng, 10, 0.9):
        add(vault, pebbles(rng, rng.integers(2, 8), 500, 1300), at,
            rng.uniform(0.1, 0.2))
    for at in spread(rng, 13, 0.95) + 2:
        add(vault, drip(rng), at, rng.uniform(0.05, 0.1))
    for at in (8, 29, 50):
        add(vault, link(rng), at, rng.uniform(0.035, 0.07))
    return 0.004 * low + echo(vault, rng, decay=1.6, high=1500, wet=0.5)


def hens(rng: np.random.Generator) -> np.ndarray:
    """A hen that talks to itself: one to five soft clucks, uneven in time
    and pitch, and now and then a longer one."""
    notes = []
    for _ in range(rng.integers(1, 6)):
        long = rng.uniform() < 0.25
        t = clock(rng.uniform(0.22, 0.4) if long else rng.uniform(0.05, 0.1))
        x = t / t[-1]
        hertz = rng.uniform(620, 980) * (
            1 + (0.35 * x if long else -0.25 * x))
        notes += [(tone(hertz) + 0.5 * tone(2 * hertz) +
                   0.25 * tone(3 * hertz)) * bump(len(t), 0.3) *
                  rng.uniform(0.4, 1),
                  np.zeros(int(rng.uniform(0.1, 0.6) * RATE))]
    return np.concatenate(notes)


def cow(rng: np.random.Generator) -> np.ndarray:
    """A cow, some fields away."""
    t = clock(rng.uniform(1.5, 2.1))
    x = t / t[-1]
    pitch = rng.uniform(125, 160)
    hertz = pitch * (0.9 + 0.25 * np.sin(np.pi * x ** 0.7))
    sound = np.zeros(len(t))
    for part in range(1, 7):
        sound += tone(part * hertz) * (
            0.1 + 1 / (1 + ((part * pitch - 400) / 160) ** 2))
    return sound * bump(len(t), 0.3)


def village() -> np.ndarray:
    """A village lane: hens in a yard, sparrows, a songbird, and a cow some
    fields away, twice."""
    rng = np.random.default_rng(1420)
    yard = np.zeros(FRAMES)
    for at in spread(rng, 13, 0.95):
        add(yard, hens(rng), at, rng.uniform(0.12, 0.4))
    for at in spread(rng, 15, 0.95) + 1:
        add(yard, chirp(rng), at, rng.uniform(0.15, 0.7))
    for at in spread(rng, 7, 0.9) + 4:
        add(yard, warble(rng, rng.uniform(2200, 3200)), at,
            rng.uniform(0.1, 0.4))
    add(yard, cow(rng), 17, 0.08)
    add(yard, cow(rng), 46, 0.05)
    return echo(yard, rng, decay=0.6, high=3000, wet=0.25)


def lap(rng: np.random.Generator) -> np.ndarray:
    """Water that laps at a bank: a loose handful of soft bubbles."""
    sound = np.zeros(int(2.4 * RATE))
    for at in np.sort(rng.beta(2, 2.5, rng.integers(7, 20))) * 1.9:
        t = clock(rng.uniform(0.08, 0.2))
        hertz = rng.uniform(260, 900) * (1 + rng.uniform(0.1, 0.9) *
                                         t / t[-1])
        start = int(at * RATE)
        sound[start:start + len(t)] += (
            tone(hertz) * bump(len(t), 0.12) *
            np.exp(-t / rng.uniform(0.03, 0.07)) * rng.uniform(0.2, 1))
    return sound


def water() -> np.ndarray:
    """A quiet shore: small waves that lap at the bank, no two alike, and
    single drops between them."""
    rng = np.random.default_rng(112)
    shore = np.zeros(FRAMES)
    for at in spread(rng, 21, 0.8):
        add(shore, lap(rng), at, rng.uniform(0.3, 1.0))
    for at in spread(rng, 14, 0.95):
        add(shore, drip(rng), at, rng.uniform(0.1, 0.35))
    return echo(shore, rng, decay=0.5, high=1800, wet=0.2)


def glass(rng: np.random.Generator) -> np.ndarray:
    """Ice that rings: a soft, glassy note that swells and dies away."""
    t = clock(rng.uniform(2.0, 3.8))
    base = rng.uniform(900, 2100)
    sound = sum(gain * np.exp(-t / last) * np.sin(
        2 * np.pi * base * ratio * t + rng.uniform(0, 2 * np.pi))
        for ratio, gain, last in ((1, 1, 1.1), (1.003, 0.6, 1.1),
                                  (2.32, 0.25, 0.5)))
    return sound * np.minimum(1, t / 0.12) * np.minimum(1, (t[-1] - t) / 0.4)


def icicles(rng: np.random.Generator) -> np.ndarray:
    """A few splinters of ice that fall: tiny, high, uneven."""
    sound = np.zeros(int(1.8 * RATE))
    for at in np.sort(rng.uniform(0, 1.2, rng.integers(2, 7))):
        t = clock(0.4)
        start = int(at * RATE)
        sound[start:start + len(t)] += (
            bump(len(t), 0.02) * np.exp(-t / rng.uniform(0.04, 0.09)) *
            np.sin(2 * np.pi * rng.uniform(2200, 4200) * t) *
            rng.uniform(0.2, 1))
    return sound


def frost() -> np.ndarray:
    """A frozen waste: ice that rings softly, and splinters that fall."""
    rng = np.random.default_rng(32)
    waste = np.zeros(FRAMES)
    for at in spread(rng, 14, 0.9):
        add(waste, glass(rng), at, rng.uniform(0.1, 0.4))
    for at in spread(rng, 13, 0.95) + 2:
        add(waste, icicles(rng), at, rng.uniform(0.15, 0.6))
    return echo(waste, rng, decay=1.6, high=3600, wet=0.45)


def gloop(rng: np.random.Generator) -> np.ndarray:
    """A thick bubble that swells and bursts: its pitch climbs."""
    t = clock(rng.uniform(0.16, 0.5))
    x = t / t[-1]
    hertz = rng.uniform(110, 300) * (1 + rng.uniform(0.3, 1.6) * x ** 2)
    return ((tone(hertz) + 0.35 * tone(2 * hertz)) * bump(len(t), 0.25) *
            np.exp(-1.5 * x))


def snap(rng: np.random.Generator, low: float, high: float) -> np.ndarray:
    """One small crack of wood or stone in the heat."""
    t = clock(0.07)
    hertz = rng.uniform(low, high)
    return (bump(len(t), 0.02) * np.exp(-t / rng.uniform(0.004, 0.014)) *
            (np.sin(2 * np.pi * hertz * t) +
             0.5 * np.sin(2 * np.pi * hertz * rng.uniform(1.4, 1.9) * t)))


def crackle(rng: np.random.Generator, count: int, low: float, high: float
            ) -> np.ndarray:
    """A fire's cracks, in loose bunches with quiet between them."""
    loop = np.zeros(FRAMES)
    for middle in spread(rng, count, 0.95):
        for late in rng.exponential(0.35, rng.integers(1, 9)):
            add(loop, snap(rng, low, high), middle + late,
                rng.uniform(0.1, 1.0) ** 1.8)
    return loop


def fire() -> np.ndarray:
    """The edge of a volcano: a deep, slow rumble, thick bubbles in the lava,
    no two the same size, and rock that ticks as it cools."""
    rng = np.random.default_rng(451)
    low = hum(rng, ((47, 1.0), (71, 0.8), (109, 0.4), (163, 0.15)))
    lava = np.zeros(FRAMES)
    for middle in spread(rng, 17, 0.95):
        for late in rng.uniform(0, 1.6, rng.integers(1, 4)):
            add(lava, gloop(rng), middle + late, rng.uniform(0.1, 0.5))
    lava += 0.5 * crackle(rng, 20, 700, 1700)
    return 0.022 * low + echo(lava, rng, decay=1.0, high=1400, wet=0.3)


def frog(rng: np.random.Generator) -> np.ndarray:
    """One croak. Every one has its own pitch, length and roughness."""
    t = clock(rng.uniform(0.18, 0.8))
    x = t / t[-1]
    hertz = rng.uniform(420, 1100) * (1 + rng.uniform(-0.12, 0.25) * x)
    rough = (0.5 - 0.5 * np.cos(2 * np.pi * rng.uniform(17, 38) * t)) ** 1.5
    return ((tone(hertz) + 0.4 * tone(2 * hertz)) * rough *
            bump(len(t), 0.3))


def swamp() -> np.ndarray:
    """Still, warm water: frogs of many sizes, near and far, crickets, and
    gas that bubbles up."""
    rng = np.random.default_rng(90)
    bog = np.zeros(FRAMES)
    for at in spread(rng, 21, 0.95):
        add(bog, frog(rng), at, rng.uniform(0.12, 0.6))
    for at in spread(rng, 24, 0.95):
        add(bog, cricket(rng), at, rng.uniform(0.04, 0.2))
    for middle in spread(rng, 9, 0.95) + 2:
        for late in rng.uniform(0, 1.3, rng.integers(2, 6)):
            add(bog, drip(rng), middle + late,
                rng.uniform(0.1, 0.45))
    return echo(bog, rng, decay=0.9, high=2600, wet=0.35)


def spark(rng: np.random.Generator) -> np.ndarray:
    """One crack of burning wood. It is over in a few thousandths of a
    second, and so has no pitch: with one it sounds like a wood block."""
    t = clock(0.03)
    last = rng.uniform(0.0015, 0.005)
    sound = rng.standard_normal(len(t)) * np.exp(-t / last)
    return sound / np.sqrt(np.sum(sound ** 2))


def settle(rng: np.random.Generator) -> np.ndarray:
    """A log that shifts in the fire: a soft, low bump."""
    t = clock(0.35)
    hertz = rng.uniform(75, 115) * (1 - 0.35 * t / t[-1])
    return tone(hertz) * bump(len(t), 0.1) * np.exp(-t / 0.08)


def hearth() -> np.ndarray:
    """A wood fire in a warm room, and nothing else: sparks that come in
    loose bunches, a few louder than the rest, and a log that settles."""
    rng = np.random.default_rng(212)
    sparks = np.zeros(FRAMES)
    for middle in spread(rng, 30, 0.95):
        for late in rng.exponential(0.45, rng.integers(2, 14)):
            add(sparks, spark(rng), middle + late,
                rng.uniform(0.25, 0.8))
    for at in (13, 38, 55):
        add(sparks, settle(rng), at, rng.uniform(0.012, 0.018))
        for late in rng.uniform(0.05, 1.1, 12):
            add(sparks, spark(rng), at + late, rng.uniform(0.1, 0.6))
    sparks = filtered(sparks, band(60, 1900, 1.0))
    low = hum(rng, ((88, 1.0), (131, 0.4)))
    return 0.0006 * low + echo(sparks, rng, decay=0.2, high=2500, wet=0.1)


# ---------------------------------------------------------------------------
# The same places at night
# ---------------------------------------------------------------------------

def night_insect(rng: np.random.Generator) -> np.ndarray:
    """A tree cricket: one soft, steady trill that swells and dies away."""
    t = clock(rng.uniform(1.2, 3.2))
    beats = 0.6 - 0.4 * np.cos(2 * np.pi * rng.uniform(28, 42) * t)
    return (tone(np.full(len(t), rng.uniform(2300, 3000))) * beats *
            bump(len(t), 0.45))


def owl(rng: np.random.Generator) -> np.ndarray:
    """An owl: one long, wavering note, never a row of short ones."""
    t = clock(rng.uniform(0.9, 1.6))
    x = t / t[-1]
    hertz = rng.uniform(620, 820) * (
        1 + rng.uniform(0.04, 0.1) * np.sin(np.pi * x) +
        0.012 * np.sin(2 * np.pi * rng.uniform(6, 9) * t) * x)
    return (tone(hertz) + 0.08 * tone(2 * hertz)) * bump(len(t), 0.4)


def howl(rng: np.random.Generator) -> np.ndarray:
    """A howl from very far off: it climbs, holds and sinks."""
    t = clock(rng.uniform(2.4, 3.8))
    x = t / t[-1]
    top = rng.uniform(520, 700)
    climb = np.minimum(1, x / rng.uniform(0.15, 0.3))
    sink = np.maximum(0, (x - 0.7) / 0.3)
    hertz = top * (0.68 + 0.32 * np.sin(np.pi / 2 * climb) -
                   0.22 * sink ** 2 + 0.008 * np.sin(2 * np.pi * 5 * t))
    return (tone(hertz) + 0.25 * tone(2 * hertz)) * bump(len(t), 0.35)


def dog(rng: np.random.Generator) -> np.ndarray:
    """A dog, a few farms away: one or two barks."""
    notes = []
    for _ in range(rng.integers(1, 3)):
        t = clock(rng.uniform(0.11, 0.17))
        x = t / t[-1]
        hertz = rng.uniform(330, 430) * (1 + 0.5 * np.sin(np.pi * x ** 0.6))
        notes += [sum(tone(part * hertz) / part for part in range(1, 5)) *
                  bump(len(t), 0.3) * rng.uniform(0.6, 1),
                  np.zeros(int(rng.uniform(0.3, 0.9) * RATE))]
    return np.concatenate(notes)


def steps(rng: np.random.Generator) -> np.ndarray:
    """Someone who walks home through the next street, slowly and not in
    time."""
    sound = np.zeros(int(9 * RATE))
    at = 0.3
    while at < 8:
        t = clock(0.09)
        step = bump(len(t), 0.06) * np.exp(-t / 0.014) * (
            np.sin(2 * np.pi * rng.uniform(170, 260) * t) +
            0.5 * np.sin(2 * np.pi * rng.uniform(900, 1500) * t))
        start = int(at * RATE)
        sound[start:start + len(t)] += (step * rng.uniform(0.4, 1) *
                                        np.sin(np.pi * at / 8.6))
        at += rng.uniform(0.6, 1.15)
    return sound


def insects(rng: np.random.Generator, crickets: int, trills: int
            ) -> np.ndarray:
    """The insects of a night: crickets, and longer, lower trills."""
    loop = np.zeros(FRAMES)
    for at in spread(rng, crickets, 0.95):
        add(loop, cricket(rng), at, rng.uniform(0.1, 0.45))
    for at in spread(rng, trills, 0.9) + 1:
        add(loop, night_insect(rng), at, rng.uniform(0.06, 0.22))
    return loop


def forest_night() -> np.ndarray:
    """Under trees at night: an owl, three times and never the same, and a few
    insects."""
    rng = np.random.default_rng(1169)
    wood = 0.5 * insects(rng, 15, 8)
    for at, gain in ((6, 0.09), (29, 0.06), (48, 0.062)):
        add(wood, owl(rng), at, gain)
    return echo(wood, rng, decay=1.7, high=3000, wet=0.55)


def trail_night() -> np.ndarray:
    """A road at night: crickets on both sides, and an owl far away, once."""
    rng = np.random.default_rng(1199)
    road = insects(rng, 34, 7)
    add(road, owl(rng), 37, 0.11)
    return echo(road, rng, decay=0.7, high=3600, wet=0.25)


def plains_night() -> np.ndarray:
    """Grassland at night: long, low insect trills that answer each other,
    and one bird that whistles in the dark."""
    rng = np.random.default_rng(1084)
    land = insects(rng, 12, 19)
    for at in spread(rng, 7, 0.9) + 2:
        add(land, call(rng), at, rng.uniform(0.06, 0.2))
    return echo(land, rng, decay=0.9, high=3200, wet=0.3)


def desert_night() -> np.ndarray:
    """The desert after dark: a howl from very far off, twice, a small
    lizard, a few insects, and the dunes, quieter than by day."""
    rng = np.random.default_rng(1077)
    low = hum(rng, ((98, 1.0), (147, 0.5), (201, 0.3)))
    land = 0.5 * insects(rng, 11, 7)
    add(land, howl(rng), 15, 0.16)
    add(land, howl(rng), 45, 0.1)
    for at in spread(rng, 9, 0.9) + 2:
        add(land, gecko(rng), at, rng.uniform(0.06, 0.2))
    return 0.006 * low + echo(land, rng, decay=1.8, high=2600, wet=0.5)


def village_night() -> np.ndarray:
    """A village asleep: crickets in the gardens, a dog a few farms away, a
    shutter that knocks, and an owl, once."""
    rng = np.random.default_rng(2420)
    lane = 0.6 * insects(rng, 21, 5)
    for at, gain in ((11, 0.07), (35, 0.04), (54, 0.06)):
        add(lane, dog(rng), at, gain)
    for at in (5, 24, 42):
        add(lane, tap(rng), at, rng.uniform(0.05, 0.1))
    add(lane, owl(rng), 47, 0.06)
    return echo(lane, rng, decay=0.9, high=2800, wet=0.35)


def city_night() -> np.ndarray:
    """A city late at night: one far bell, someone who walks home, a
    shutter that knocks, and a cricket in a wall."""
    rng = np.random.default_rng(1056)
    bells = np.zeros(FRAMES)
    add(bells, bell_stroke(rng, 233), 8)
    street = 0.35 * insects(rng, 22, 3)
    add(street, steps(rng), 25, 0.35)
    for at in (3, 19, 41, 57):
        add(street, tap(rng), at, rng.uniform(0.05, 0.1))
    return (0.028 * echo(bells, rng, decay=2.0, high=1100, wet=0.5) +
            echo(street, rng, decay=1.1, high=2400, wet=0.4))


def swamp_night() -> np.ndarray:
    """A swamp at night: many more frogs than by day, near and far, a few
    insects, and gas that bubbles up."""
    rng = np.random.default_rng(1090)
    bog = 0.35 * insects(rng, 9, 9)
    for at in spread(rng, 40, 0.95):
        add(bog, frog(rng), at, rng.uniform(0.08, 0.5))
    for middle in spread(rng, 7, 0.95) + 2:
        for late in rng.uniform(0, 1.3, rng.integers(2, 6)):
            add(bog, drip(rng), middle + late, rng.uniform(0.08, 0.3))
    return echo(bog, rng, decay=1.1, high=2600, wet=0.4)


# ---------------------------------------------------------------------------
# Stone, water and work
# ---------------------------------------------------------------------------

def door(rng: np.random.Generator) -> np.ndarray:
    """A heavy door that closes, rooms away: a soft boom, then its latch."""
    t = clock(1.1)
    sound = np.zeros(len(t))
    for hertz, gain, last in ((rng.uniform(68, 84), 1.0, 0.2),
                              (rng.uniform(120, 160), 0.6, 0.13),
                              (rng.uniform(230, 300), 0.25, 0.07)):
        sound += gain * np.exp(-t / last) * np.sin(2 * np.pi * hertz * t)
    sound *= np.minimum(1, t / 0.03)
    start = int(rng.uniform(0.3, 0.5) * RATE)
    latch = snap(rng, 600, 900)
    sound[start:start + len(latch)] += 0.25 * latch
    return sound * np.minimum(1, (t[-1] - t) / 0.2)


def tap(rng: np.random.Generator) -> np.ndarray:
    """A rope that swings against a pole: one to four dull taps, each at a
    time of its own, with no pitch for an echo to draw out."""
    sound = np.zeros(int(4.5 * RATE))
    dull = np.exp(-np.linspace(0, 5, 45))
    at = 0.0
    for _ in range(rng.integers(1, 5)):
        t = clock(0.08)
        hit = np.convolve(rng.standard_normal(len(t)) * np.exp(
            -t / rng.uniform(0.004, 0.009)), dull / dull.sum(), "same")
        start = int(at * RATE)
        sound[start:start + len(t)] += (hit / np.abs(hit).max() *
                                        rng.uniform(0.3, 1))
        at += rng.uniform(0.35, 1.3)
    return sound


def torch(rng: np.random.Generator, count: int) -> np.ndarray:
    """Torches on a wall: a few sparks at a time, with quiet between."""
    loop = np.zeros(FRAMES)
    for middle in spread(rng, count, 0.95):
        for late in rng.exponential(0.4, rng.integers(1, 8)):
            add(loop, spark(rng), middle + late, rng.uniform(0.2, 0.8))
    return filtered(loop, band(60, 1900, 1.0))


def castle() -> np.ndarray:
    """A great stone building: torches, a door that closes rooms away, a rope
    that taps a pole, and someone who walks a far passage."""
    rng = np.random.default_rng(8886)
    low = hum(rng, ((65, 1.0), (98, 0.5)))
    torches = 0.5 * torch(rng, 20)
    hall = np.zeros(FRAMES)
    for at in spread(rng, 10, 0.95) + 2:
        add(hall, tap(rng), at, rng.uniform(0.1, 0.4))
    for at, gain in ((11, 0.045), (33, 0.03), (54, 0.04)):
        add(hall, door(rng), at, gain)
    add(hall, steps(rng), 38, 0.2)
    return 0.0012 * low + torches + echo(hall, rng, decay=1.6, high=1300,
                                         wet=0.45)


def stone(rng: np.random.Generator, low: float, high: float) -> np.ndarray:
    """One small stone that hits another: a dry knock, mostly without a
    pitch, since a pitched one sounds like a wood block."""
    t = clock(0.05)
    dull = np.exp(-np.linspace(0, 5, 15))
    knock = np.convolve(rng.standard_normal(len(t)) * np.exp(
        -t / rng.uniform(0.002, 0.006)), dull / dull.sum(), "same")
    body = np.exp(-t / 0.006) * np.sin(2 * np.pi * rng.uniform(low, high) * t)
    return knock / np.abs(knock).max() + 0.35 * body


def pebbles(rng: np.random.Generator, count: int, low: float, high: float
            ) -> np.ndarray:
    """Small stones that slip and roll: a loose scatter that thins out."""
    sound = np.zeros(int(3.2 * RATE))
    for at in np.sort(rng.beta(1.3, 3, count)) * 2.8:
        hit = stone(rng, low, high)
        start = int(at * RATE)
        sound[start:start + len(hit)] += (
            hit * rng.uniform(0.15, 1) * (1 - at / 3.2))
    return sound


def crow(rng: np.random.Generator) -> np.ndarray:
    """A crow some way off: one or two rough caws, never alike."""
    notes = []
    for _ in range(rng.integers(1, 3)):
        t = clock(rng.uniform(0.25, 0.5))
        x = t / t[-1]
        pitch = rng.uniform(430, 560)
        hertz = pitch * (0.9 + 0.2 * np.sin(np.pi * x ** 0.6))
        caw = sum(tone(part * hertz) * np.exp(-((part * pitch - 1300) /
                                                900) ** 2)
                  for part in range(1, 7))
        rough = 0.65 + 0.35 * np.sin(2 * np.pi * rng.uniform(55, 80) * t)
        notes += [caw * rough * bump(len(t), 0.25) * rng.uniform(0.6, 1),
                  np.zeros(int(rng.uniform(0.25, 0.9) * RATE))]
    return np.concatenate(notes)


def rubble(rng: np.random.Generator) -> np.ndarray:
    """Ruined walls: pebbles that fall, and a loose board that knocks."""
    loop = np.zeros(FRAMES)
    for at in spread(rng, 19, 0.95):
        add(loop, pebbles(rng, rng.integers(3, 12), 800, 2100), at,
            rng.uniform(0.12, 0.5))
    for at in spread(rng, 9, 0.95) + 2:
        add(loop, tap(rng), at, rng.uniform(0.08, 0.25))
    return loop


def ruins() -> np.ndarray:
    """Ruins by day: falling pebbles, a loose board, and a crow or two."""
    rng = np.random.default_rng(771)
    walls = rubble(rng)
    for at, gain in ((8, 0.05), (26, 0.025), (43, 0.04), (57, 0.02)):
        add(walls, crow(rng), at, gain)
    return echo(walls, rng, decay=1.3, high=2600, wet=0.45)


def ruins_night() -> np.ndarray:
    """Ruins at night: falling pebbles, a loose board, and insects."""
    rng = np.random.default_rng(1771)
    walls = 0.6 * rubble(rng) + 0.4 * insects(rng, 15, 6)
    return echo(walls, rng, decay=1.4, high=2600, wet=0.45)


def trickle(rng: np.random.Generator, seconds: float, rate: float,
            low: float, high: float) -> np.ndarray:
    """Running water, heard as its bubbles: rate of them each second. It
    swells and fades, and the bubbles never join into a hiss."""
    sound = np.zeros(int((seconds + 0.3) * RATE))
    for at in np.sort(rng.beta(1.6, 1.6, int(seconds * rate))) * seconds:
        t = clock(rng.uniform(0.04, 0.13))
        hertz = low * (high / low) ** rng.uniform() * (
            1 + rng.uniform(0.1, 0.8) * t / t[-1])
        start = int(at * RATE)
        sound[start:start + len(t)] += (
            tone(hertz) * bump(len(t), 0.1) *
            np.exp(-t / rng.uniform(0.015, 0.045)) *
            rng.uniform(0.15, 1) ** 1.5)
    return sound


def garden() -> np.ndarray:
    """A walled garden: songbirds close by, sparrows on the wall, and a small
    fountain that runs and rests."""
    rng = np.random.default_rng(460)
    beds = np.zeros(FRAMES)
    for at in spread(rng, 12, 0.95):
        add(beds, warble(rng, rng.uniform(2000, 2900)), at,
            rng.uniform(0.12, 0.38))
    for at in spread(rng, 17, 0.95) + 2:
        add(beds, chirp(rng), at, rng.uniform(0.1, 0.35))
    for at in spread(rng, 12, 0.8) + 3:
        add(beds, trickle(rng, rng.uniform(2.5, 4.5), 12, 500, 1600), at,
            rng.uniform(0.15, 0.32))
    return echo(beds, rng, decay=0.5, high=3200, wet=0.25)


def goat_bell(rng: np.random.Generator, hertz: float) -> np.ndarray:
    """A goat that grazes: its small iron bell, now and then, as it moves."""
    sound = np.zeros(int(5 * RATE))
    at = 0.0
    for _ in range(rng.integers(1, 5)):
        t = clock(0.5)
        struck = hertz * rng.uniform(0.97, 1.03)
        clank = sum(gain * rng.uniform(0.5, 1) * np.exp(-t / last) * np.sin(
            2 * np.pi * struck * ratio * t)
            for ratio, gain, last in ((1, 1, 0.1), (1.52, 0.6, 0.07),
                                      (2.26, 0.35, 0.04)))
        start = int(at * RATE)
        sound[start:start + len(t)] += (clank * bump(len(t), 0.012) *
                                        rng.uniform(0.25, 1))
        at += rng.uniform(0.15, 1.3)
    return sound


def scree(rng: np.random.Generator, count: int) -> np.ndarray:
    """A mountainside: loose stones that slide, some of them large."""
    loop = np.zeros(FRAMES)
    for at in spread(rng, count, 0.95):
        add(loop, pebbles(rng, rng.integers(5, 22), 450, 1500), at,
            rng.uniform(0.15, 0.36))
    return loop


def mountain() -> np.ndarray:
    """High rock: stones that slide, goats with bells far below, and a small
    bird among the stones, with the echo of a valley."""
    rng = np.random.default_rng(293)
    slope = scree(rng, 17)
    for at, goat in zip(spread(rng, 9, 0.95) + 2,
                        (760, 930, 760, 760, 930, 760, 930, 930, 760)):
        add(slope, goat_bell(rng, goat), at, rng.uniform(0.05, 0.16))
    for at in spread(rng, 6, 0.95) + 4:
        add(slope, chirp(rng), at, rng.uniform(0.04, 0.09))
    return echo(slope, rng, decay=1.4, high=2600, wet=0.35)


def mountain_night() -> np.ndarray:
    """High rock at night: stones that slide, a few insects in the grass, and
    a goat's bell when it turns over in its sleep."""
    rng = np.random.default_rng(1293)
    slope = 0.6 * scree(rng, 17) + 0.25 * insects(rng, 13, 4)
    for at in (9, 26, 41, 58):
        add(slope, goat_bell(rng, 760), at, rng.uniform(0.03, 0.07))
    return echo(slope, rng, decay=2.4, high=2300, wet=0.5)


def wave_in(rng: np.random.Generator) -> np.ndarray:
    """A wave that comes up a beach and drains away: low, heavy bubbles that
    gather, then small ones that thin out."""
    seconds = rng.uniform(3.6, 5.5)
    sound = np.zeros(int((seconds + 0.5) * RATE))
    for at in np.sort(rng.beta(2, 2.8, rng.integers(70, 120))):
        t = clock(rng.uniform(0.08, 0.24))
        hertz = rng.uniform(140, 420) * (1 + 1.6 * at) * (
            1 + rng.uniform(0.1, 0.6) * t / t[-1])
        start = int(at * seconds * RATE)
        sound[start:start + len(t)] += (
            tone(hertz) * bump(len(t), 0.18) *
            np.exp(-t / rng.uniform(0.04, 0.09)) * rng.uniform(0.2, 1))
    return sound


def shore() -> np.ndarray:
    """The edge of the sea: slow waves, no two alike, small laps behind them,
    and pebbles that the water rolls."""
    rng = np.random.default_rng(577)
    sea = np.zeros(FRAMES)
    for at in spread(rng, 12, 0.55):
        add(sea, wave_in(rng), at, rng.uniform(0.45, 1.0))
    for at in spread(rng, 12, 0.95) + 3:
        add(sea, lap(rng), at, rng.uniform(0.1, 0.35))
    for at in spread(rng, 9, 0.95) + 4:
        add(sea, pebbles(rng, rng.integers(3, 9), 700, 1500), at,
            rng.uniform(0.05, 0.16))
    return echo(sea, rng, decay=0.6, high=2200, wet=0.25)


def stream() -> np.ndarray:
    """A brook between stones: water that runs, gurgles and falls quiet
    again, never in a steady rush."""
    rng = np.random.default_rng(165)
    bed = np.zeros(FRAMES)
    for at in spread(rng, 13, 0.7):
        add(bed, trickle(rng, rng.uniform(2.5, 5.0), rng.uniform(12, 22),
                         330, 1300), at, rng.uniform(0.35, 1.0))
    for at in spread(rng, 10, 0.95):  # deeper, where it drops into a pool
        add(bed, trickle(rng, rng.uniform(0.8, 1.8), 9, 170, 420), at,
            rng.uniform(0.3, 0.8))
    return echo(bed, rng, decay=0.4, high=2200, wet=0.2)


def knock(rng: np.random.Generator) -> np.ndarray:
    """A hull that nudges a pile: one dull, soft bump."""
    t = clock(0.4)
    hertz = rng.uniform(95, 150)
    return (np.sin(2 * np.pi * hertz * t) +
            0.4 * np.sin(2 * np.pi * hertz * 2.3 * t)) * (
        np.exp(-t / 0.07) * np.minimum(1, t / 0.015) *
        np.minimum(1, (t[-1] - t) / 0.05))


def dock() -> np.ndarray:
    """A harbor: water against the piles, a hull that nudges them, and a rope
    that taps a mast."""
    rng = np.random.default_rng(35)
    pier = np.zeros(FRAMES)
    for at in spread(rng, 23, 0.9):
        add(pier, lap(rng), at, rng.uniform(0.25, 0.8))
    for at in spread(rng, 9, 0.95) + 3:
        add(pier, tap(rng), at, rng.uniform(0.08, 0.28))
    for at in spread(rng, 7, 0.95) + 5:
        add(pier, knock(rng), at, rng.uniform(0.15, 0.4))
    return echo(pier, rng, decay=0.6, high=1900, wet=0.25)


def hammer(rng: np.random.Generator) -> np.ndarray:
    """A smith far below: one to three strokes, at no steady pace, each
    ringing at a pitch of its own."""
    sound = np.zeros(int(6 * RATE))
    at = 0.0
    for _ in range(rng.integers(1, 4)):
        t = clock(1.4)
        base = rng.uniform(520, 840)
        ring = sum(gain * np.exp(-t / last) * np.sin(
            2 * np.pi * base * ratio * t + rng.uniform(0, 2 * np.pi))
            for ratio, gain, last in ((1, 1, 0.3), (1.71, 0.5, 0.2),
                                      (2.43, 0.25, 0.1)))
        start = int(at * RATE)
        sound[start:start + len(t)] += (ring * bump(len(t), 0.015) *
                                        rng.uniform(0.3, 1))
        at += rng.uniform(0.7, 2.2)
    return sound


def dwarven() -> np.ndarray:
    """Halls under a mountain: a deep hum, a hammer far down with long
    rests, chains, and the sparks of a forge."""
    rng = np.random.default_rng(160)
    low = hum(rng, ((55, 1.0), (82, 0.7), (110, 0.35)))
    forge = 0.45 * torch(rng, 18)
    halls = np.zeros(FRAMES)
    for at in (4, 17, 27, 43, 54):
        add(halls, hammer(rng), at, rng.uniform(0.045, 0.07))
    for at in spread(rng, 9, 0.95) + 1:
        add(halls, link(rng), at, rng.uniform(0.05, 0.1))
    return 0.003 * low + forge + echo(halls, rng, decay=2.0, high=1500,
                                      wet=0.6)


def pick(rng: np.random.Generator) -> np.ndarray:
    """A miner some tunnels away: one to three blows with rests of any
    length, and the chips that fall after them."""
    sound = np.zeros(int(8 * RATE))
    at = 0.0
    for _ in range(rng.integers(1, 4)):
        t = clock(0.3)
        hertz = rng.uniform(650, 1150)
        blow = bump(len(t), 0.02) * np.exp(-t / rng.uniform(0.03, 0.06)) * (
            np.sin(2 * np.pi * hertz * t) +
            0.5 * np.sin(2 * np.pi * hertz * rng.uniform(1.4, 1.8) * t))
        start = int(at * RATE)
        sound[start:start + len(t)] += blow * rng.uniform(0.4, 1)
        chips = pebbles(rng, rng.integers(1, 6), 900, 1900)
        start += int(0.15 * RATE)
        sound[start:start + len(chips)] += 0.3 * chips
        at += rng.uniform(0.9, 2.3)
    return sound


def mine() -> np.ndarray:
    """A mine: single drops of water, stones that come loose, and a few blows
    of a pick, tunnels away."""
    rng = np.random.default_rng(343)
    low = hum(rng, ((78, 1.0), (117, 0.5)))
    shaft = np.zeros(FRAMES)
    for at in spread(rng, 17, 0.95):
        add(shaft, drip(rng), at, rng.uniform(0.05, 0.09))
    for at in spread(rng, 15, 0.95) + 2:
        add(shaft, pebbles(rng, rng.integers(3, 8), 500, 1300), at,
            rng.uniform(0.15, 0.4))
    for at in (6, 21, 31, 49):
        add(shaft, pick(rng), at, rng.uniform(0.035, 0.07))
    return 0.0025 * low + echo(shaft, rng, decay=0.9, high=1600, wet=0.35)


def gurgle(rng: np.random.Generator) -> np.ndarray:
    """A pipe that empties: hollow bubbles that come faster, then stop."""
    seconds = rng.uniform(1.2, 2.8)
    sound = np.zeros(int((seconds + 0.6) * RATE))
    for at in np.sort(rng.beta(2.5, 1.6, rng.integers(7, 18))) * seconds:
        bubble = gloop(rng)
        start = int(at * RATE)
        sound[start:start + len(bubble)] += bubble * rng.uniform(0.2, 1)
    return sound


def sewer() -> np.ndarray:
    """A sewer: drops that run along a pipe and fall, and a hollow gurgle
    now and then."""
    rng = np.random.default_rng(57)
    pipe = np.zeros(FRAMES)
    for at in spread(rng, 13, 0.9):
        gain = rng.uniform(0.25, 0.9)
        for late in np.cumsum(rng.uniform(0.09, 0.5, rng.integers(2, 9))):
            add(pipe, drip(rng), at + late, gain * rng.uniform(0.2, 1))
    for at in spread(rng, 8, 0.95) + 2:
        add(pipe, gurgle(rng), at, rng.uniform(0.12, 0.35))
    # A pipe rings at a few low notes of its own.
    hollow = pipe + 1.2 * sum(filtered(pipe, band(hertz * 0.94, hertz * 1.06))
                              for hertz in (310, 620, 940))
    return echo(hollow, rng, decay=0.9, high=1400, wet=0.35)


LOOPS: dict[str, Callable[[], np.ndarray]] = {
    "castle": castle, "cave": cave, "city": city, "crypt": crypt,
    "desert": desert, "dock": dock, "dwarven": dwarven, "fire": fire,
    "forest": forest, "frost": frost, "garden": garden, "hearth": hearth,
    "mine": mine, "mountain": mountain, "plains": plains, "ruins": ruins,
    "sewer": sewer, "shore": shore, "stream": stream, "swamp": swamp,
    "trail": trail, "village": village, "water": water,
    "city-night": city_night, "desert-night": desert_night,
    "forest-night": forest_night, "mountain-night": mountain_night,
    "plains-night": plains_night, "ruins-night": ruins_night,
    "swamp-night": swamp_night, "trail-night": trail_night,
    "village-night": village_night}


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
