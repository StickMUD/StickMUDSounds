#!/usr/bin/env python3
"""Checks videos.json, which the web client, the website and the game read.

  python3 videos/check.py

It prints each problem, and exits 1 if there are any. It needs ffprobe.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ID = re.compile(r"[a-z]+(-[a-z]+)*")
FILE = re.compile(r"[A-Za-z0-9-][A-Za-z0-9.-]*")


def seconds_of(path: Path) -> float:
    """How long a video is. 0 when it can't be read, or is sound alone."""
    found = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_type:format=duration", "-of", "default=nw=1:nk=1",
         str(path)], capture_output=True, text=True).stdout.split()
    try:
        return float(found[1]) if found[:1] == ["video"] else 0
    except (IndexError, ValueError):
        return 0


def is_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def transcript_problem(lines) -> str | None:
    if not isinstance(lines, list) or not lines:
        return "has no transcript"
    last = 0
    for line in lines:
        if not isinstance(line, dict) or not is_text(line.get("text")) or \
                type(line.get("at")) not in (int, float):
            return "has a transcript line without a time or words"
        if line["at"] < last:
            return f"goes back in time at {line['at']} in its transcript"
        last = line["at"]
    return None


def no_number(name: str):
    # Python reads NaN and Infinity. A browser refuses the whole file.
    raise ValueError(f"videos.json holds {name}, which is not JSON")


def video_problems(folder: Path, video: dict, series: set) -> list[str]:
    found = []
    for field in "title", "summary":
        if not is_text(video.get(field)):
            found.append(f"has no {field}")
    if not ID.fullmatch(str(video.get("id"))):
        found.append("has an id with more than lower-case letters and hyphens")
    if video.get("series") not in series:
        found.append(f"is in an unknown series, {video.get('series')}")
    # A Mac finds a file whose name has other capitals. GitHub doesn't.
    files = {path.name for path in folder.iterdir()}
    for field in "file", "poster":
        name = str(video.get(field))
        if not FILE.fullmatch(name):
            found.append(f"has a {field} name that no reader takes: {name}")
        elif name not in files:
            found.append(f"has no {field} here: {name}")
        elif field == "file":
            length, listed = seconds_of(folder / name), video.get("seconds")
            if not length:
                found.append(f"has a file that ffprobe can't read: {name}")
            elif type(listed) is not int or listed < 1 or \
                    abs(length - listed) > 1:
                found.append(f"lasts {length:.1f} seconds, not {listed}")
    lines = video.get("transcript")
    problem = transcript_problem(lines)
    if problem:
        found.append(problem)
    elif type(video.get("seconds")) is int and \
            lines[-1]["at"] > video["seconds"] + 1:
        found.append("has a transcript longer than the video")
    return found


def read(folder: Path) -> dict:
    return json.loads((folder / "videos.json").read_text(encoding="utf-8"),
                      parse_constant=no_number)


def problems(folder: Path, data: dict | None = None) -> list[str]:
    """What is wrong with a list, or with the one in the folder."""
    if data is None:
        try:
            data = read(folder)
        except ValueError as error:
            return [str(error)]
    series = {entry["id"] for entry in data["series"]}
    found, seen = [], set()
    for entry in data["series"]:
        if not ID.fullmatch(entry["id"]) or not is_text(entry.get("title")):
            found.append(f"The series {entry['id']} needs a title, and an id "
                         "of lower-case letters and hyphens")
    for video in data["videos"]:
        name = video.get("id")
        if name in seen:
            found.append(f"{name} is in the list twice")
        seen.add(name)
        found += [f"{name} {problem}"
                  for problem in video_problems(folder, video, series)]
    return found


def main():
    found = problems(Path(__file__).resolve().parent)
    for problem in found:
        print(problem)
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
