"""The list of videos, the check that holds it, and the script that adds to it."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import check

HERE = Path(__file__).resolve().parent
SRT = ("1\n00:00:00,100 --> 00:00:00,400\nHello,\nI'm here.\n\n"
       "2\n00:00:00,500 --> 00:00:00,900\nGoodbye.\n")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *map(str, args)],
                   check=True)


@pytest.fixture(scope="session")
def sources(tmp_path_factory):
    """A one-second video, its captions and a picture, as someone would
    hand them to add.py."""
    folder = tmp_path_factory.mktemp("sources")
    ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x180:rate=10",
           "-t", "1", "-pix_fmt", "yuv420p", folder / "clip.mp4")
    ffmpeg("-f", "lavfi", "-i", "color=red:size=640x360", "-frames:v", "1",
           folder / "picture.png")
    (folder / "clip.srt").write_text(SRT)
    return folder


def entry(**changes):
    return {"id": "a-clip", "series": "new-players", "title": "A Clip",
            "summary": "It shows a clip.", "seconds": 1,
            "file": "a-clip-1.mp4", "poster": "a-clip-1.jpg",
            "transcript": [{"at": 0.1, "text": "Hello."},
                           {"at": 0.5, "text": "Goodbye."}], **changes}


@pytest.fixture
def folder(tmp_path, sources):
    (tmp_path / "a-clip-1.mp4").write_bytes(
        (sources / "clip.mp4").read_bytes())
    ffmpeg("-i", sources / "picture.png", tmp_path / "a-clip-1.jpg")
    return tmp_path


def write(folder, *videos):
    (folder / "videos.json").write_text(json.dumps({
        "version": 1,
        "series": [{"id": "new-players", "title": "New players"}],
        "videos": list(videos)}))


def listed(folder):
    return json.loads((folder / "videos.json").read_text())["videos"]


def add(folder, sources, **changes):
    values = {"id": "a-clip", "series": "new-players", "title": "A Clip",
              "summary": "It shows a clip.", "video": sources / "clip.mp4",
              "captions": sources / "clip.srt",
              "poster": sources / "picture.png", "folder": folder, **changes}
    return subprocess.run(
        [sys.executable, HERE / "add.py",
         *(str(part) for name, value in values.items()
           for part in (f"--{name}", value))],
        capture_output=True, text=True)


def test_a_good_list_has_no_problems(folder):
    write(folder, entry())
    assert check.problems(folder) == []


@pytest.mark.parametrize("changes", [
    {"file": "gone-1.mp4"},
    {"poster": "gone-1.jpg"},
    {"id": "Bad_Id"},
    {"series": "trailers"},
    {"seconds": 3},
    {"seconds": "1"},
    {"title": ""},
    {"summary": None},
    {"file": "a clip.mp4"},
    {"file": "../a-clip-1.mp4"},
    {"transcript": [{"at": 0.5, "text": "b"}, {"at": 0.1, "text": "a"}]},
    {"transcript": [{"at": 0.5, "text": ""}]},
], ids=str)
def test_problems_are_named(folder, changes):
    video = entry(**changes)
    write(folder, video)
    found = check.problems(folder)
    assert len(found) == 1, found
    assert video["id"] in found[0]


def test_a_repeated_id_is_a_problem(folder):
    write(folder, entry(), entry())
    assert [problem for problem in check.problems(folder)
            if "a-clip" in problem and "twice" in problem]


def test_add_writes_an_entry(folder, sources):
    write(folder)
    result = add(folder, sources, id="new-clip")
    assert result.returncode == 0, result.stderr
    assert listed(folder) == [entry(
        id="new-clip", file="new-clip-1.mp4", poster="new-clip-1.jpg",
        transcript=[{"at": 0.1, "text": "Hello, I'm here."},
                    {"at": 0.5, "text": "Goodbye."}])]
    assert check.problems(folder) == []


def test_add_again_takes_the_next_file_name(folder, sources):
    write(folder, entry(), entry(id="other"))
    result = add(folder, sources, title="A Better Clip")
    assert result.returncode == 0, result.stderr
    assert [video["id"] for video in listed(folder)] == ["a-clip", "other"]
    first = listed(folder)[0]
    assert (first["title"], first["file"]) == ("A Better Clip", "a-clip-2.mp4")
    assert (folder / "a-clip-1.mp4").exists()


def test_add_never_takes_the_name_of_a_deleted_cut(folder, sources):
    (folder / "a-clip-1.mp4").rename(folder / "a-clip-2.mp4")
    write(folder, entry(file="a-clip-2.mp4"))
    result = add(folder, sources)
    assert result.returncode == 0, result.stderr
    assert listed(folder)[0]["file"] == "a-clip-3.mp4"


def test_add_refuses_an_unknown_series(folder, sources):
    write(folder, entry())
    result = add(folder, sources, id="new-clip", series="trailers")
    assert result.returncode != 0 and "trailers" in result.stderr
    assert listed(folder) == [entry()]
    assert not list(folder.glob("new-clip*"))


def test_the_real_list():
    assert check.problems(HERE) == []
