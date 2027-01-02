#!/usr/bin/env python3
"""Adds a video to videos.json, or puts a new cut in the place of an old one.

  python3 videos/add.py --id the-way-home --series new-players \\
      --title "The Way Home" --summary "Take the gateway back." \\
      --video home.mp4 --captions home.srt --poster home.png

The captions become the transcript. A new cut gets a new file name, because
browsers and GitHub keep the old one. The old file stays: remove it once no
reader's copy of the list names it. This needs ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import check

TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+) -->")


def transcript(captions: str) -> list[dict]:
    lines = []
    for block in re.split(r"\n\s*\n", captions.strip()):
        rows = block.splitlines()
        for number, row in enumerate(rows):
            time = TIME.match(row.strip())
            if time:
                hours, minutes, seconds, part = time.groups()
                at = (int(hours) * 3600 + int(minutes) * 60 +
                      float(f"{seconds}.{part}"))
                words = " ".join(" ".join(rows[number + 1:]).split())
                if words:
                    lines.append({"at": round(at, 1), "text": words})
                break
    return lines


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in "id", "series", "title", "summary":
        parser.add_argument(f"--{name}", required=True)
    for name in "video", "captions", "poster":
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS,
                        default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    try:
        data = check.read(args.folder)
    except ValueError as error:
        sys.exit(str(error))
    if not check.ID.fullmatch(args.id):
        sys.exit(f"{args.id} is not an id: use lower-case letters and hyphens")
    if args.series not in {series["id"] for series in data["series"]}:
        sys.exit(f"videos.json has no series {args.series}")
    seconds = round(check.seconds_of(args.video))
    if not seconds:
        sys.exit(f"{args.video} is not a video that ffprobe can read")
    captions = args.captions.read_text(encoding="utf-8")
    lines = transcript(captions)
    if not lines or len(lines) != captions.count("-->"):
        sys.exit(f"{args.captions} has captions this can't read: each needs a "
                 "time such as 00:01:02,500, its words below it, and an empty "
                 "line after it")

    # A deleted cut's name may still be in someone's cache.
    names = [path.name for path in args.folder.iterdir()] + \
        [old["file"] for old in data["videos"]]
    cut = 1 + max((int(found[1]) for name in names if (
        found := re.fullmatch(rf"{args.id}-(\d+)\.mp4", name))), default=0)
    video, poster = f"{args.id}-{cut}.mp4", f"{args.id}-{cut}.jpg"
    shutil.copyfile(args.video, args.folder / video)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(args.poster), "-vf",
         "scale=1280:720", "-q:v", "3", str(args.folder / poster)], check=True)

    entry = {
        "id": args.id, "series": args.series, "title": args.title,
        "summary": args.summary,
        "seconds": seconds,
        "file": video, "poster": poster,
        "transcript": lines,
    }
    for place, old in enumerate(data["videos"]):
        if old["id"] == args.id:
            data["videos"][place] = entry
            break
    else:
        data["videos"].append(entry)

    # Another video's problem is no reason to refuse this one.
    found = [problem for problem in check.problems(args.folder, data)
             if problem.startswith(args.id + " ")]
    if found:
        (args.folder / video).unlink()
        (args.folder / poster).unlink()
        sys.exit("\n".join(found))
    (args.folder / "videos.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
