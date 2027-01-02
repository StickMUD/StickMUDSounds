#!/usr/bin/env python3
"""Build the VIPMud and MUSHclient soundpacks from sounds/.

    python3 packs/build.py <pack number> [--out dist]

Needs ffmpeg. The packs hold StickMUD's own effects and background loops. The
tracks at the top of sounds/ are by Tabletop Audio, for use from this site
only.
"""

import argparse
import subprocess
import tempfile
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ("combat", "comm", "event", "fishing", "status", "ui", "world")
# A fixed date, so that building a pack twice gives the same file.
DATE = (2027, 1, 1, 0, 0, 0)


def effects(root: Path) -> list[str]:
    """Every effect under root, such as comm/tell.mp3."""
    return sorted(path.relative_to(root).as_posix() for folder in FOLDERS
                  for path in (root / folder).glob("*.mp3"))


def loops(root: Path) -> list[str]:
    """Every background loop under root, such as ambience/forest.mp3."""
    return sorted(path.relative_to(root).as_posix()
                  for path in (root / "ambience").glob("*.mp3"))


def wav_blocks(path: Path) -> list[bytes]:
    """The names of the blocks in a WAV file, in order."""
    data, names, at = path.read_bytes(), [], 12
    while at + 8 <= len(data):
        names.append(data[at:at + 4])
        size = int.from_bytes(data[at + 4:at + 8], "little")
        at += 8 + size + size % 2
    return names


def convert(source: Path, out: Path, *options: str) -> None:
    """Convert to 22,050 Hz, mono, the same bytes each time."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", source,
         "-map_metadata", "-1", "-fflags", "+bitexact",
         "-flags:a", "+bitexact", "-ac", "1", "-ar", "22050",
         *options, out], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"ffmpeg can't convert {source}:\n{done.stderr}")


def to_wav(mp3: Path, wav: Path) -> None:
    """Convert to 16-bit. Left alone, ffmpeg adds a LIST block, and VIPMud
    then plays silence."""
    convert(mp3, wav, "-c:a", "pcm_s16le")
    if wav_blocks(wav) != [b"fmt ", b"data"]:
        raise SystemExit(f"{wav} has blocks {wav_blocks(wav)}, "
                         "and VIPMud plays only fmt and data")


def long_mp3(wav: Path, mp3: Path) -> None:
    """A loop three times in a row, with its ends faded. VIPMud is silent for
    up to a second each time a file starts over. This makes that a short lull
    about every three minutes."""
    with wave.open(str(wav)) as sound:
        frames = sound.getnframes()
    convert(wav, mp3, "-af",
            f"aloop=loop=2:size={frames},afade=t=in:d=1.5,"
            f"afade=t=out:st={3 * frames / 22050 - 1.5}:d=1.5",
            "-c:a", "libmp3lame", "-b:a", "64k")


def text(path: Path, number: int) -> bytes:
    """A pack's text file, with its number filled in and Windows line ends."""
    lines = path.read_text("ascii").replace("@PACK@", str(number))
    return lines.replace("\n", "\r\n").encode("ascii")


def write_zip(path: Path, files: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(files):
            entry = zipfile.ZipInfo(name, DATE)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, files[name])
    return path


def build(number: int, out: Path) -> tuple[Path, Path]:
    """Write both packs into out. Returns their paths, VIPMud's first."""
    sounds = ROOT / "sounds"
    vipmud, mushclient = {}, {}

    with tempfile.TemporaryDirectory() as scratch:
        def wav_of(name: str) -> bytes:
            wav = (Path(scratch) / name).with_suffix(".wav")
            to_wav(sounds / name, wav)
            return wav.read_bytes()

        def both_of(name: str) -> tuple[bytes, bytes]:
            data, mp3 = wav_of(name), Path(scratch) / name
            long_mp3(mp3.with_suffix(".wav"), mp3)
            return data, mp3.read_bytes()

        # ffmpeg does the work, so a few at once take a part of the time
        with ThreadPoolExecutor(4) as pool:
            found = effects(sounds)
            for name, data in zip(found, pool.map(wav_of, found)):
                # VIPMud's own MSP looks for both names and plays the WAV.
                # The script, for a VIPMud without MSP, plays the MP3.
                vipmud[f"sounds/{name}"] = (sounds / name).read_bytes()
                vipmud[f"sounds/{name}.wav"] = data
                mushclient[f"StickMUD/sounds/{name[:-4]}.wav"] = data
            found = loops(sounds)
            for name, (data, mp3) in zip(found, pool.map(both_of, found)):
                # Only the script plays these, so VIPMud needs no WAV
                vipmud[f"sounds/{name}"] = mp3
                mushclient[f"StickMUD/sounds/{name[:-4]}.wav"] = data

    for name, entry in (("StickMUD.set", "StickMUD/StickMUD.set"),
                        ("sounds.set", "StickMUD/sounds.set"),
                        ("readme.txt", "StickMUD soundpack readme.txt")):
        vipmud[entry] = text(ROOT / "packs/vipmud" / name, number)
    for name in ("StickMUD.mcl", "StickMUD_Sounds.xml", "readme.txt"):
        mushclient[f"StickMUD/{name}"] = text(
            ROOT / "packs/mushclient" / name, number)

    with ThreadPoolExecutor(2) as pool:
        return tuple(pool.map(
            write_zip, (out / f"StickMUD-VIPMud-{number}.zip",
                        out / f"StickMUD-MUSHclient-{number}.zip"),
            (vipmud, mushclient)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("number", type=int, help="the pack number, from 1")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    options = parser.parse_args()
    if not 1 <= options.number <= 999:
        parser.error("the pack number is from 1 to 999")
    for path in build(options.number, options.out):
        print(path)


if __name__ == "__main__":
    main()
