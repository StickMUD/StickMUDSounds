"""The list of videos, the check that holds it, and the script that adds to it."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import add as adder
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


def write(folder, *videos, **series):
    (folder / "videos.json").write_text(json.dumps({
        "version": 1,
        "series": [{"id": "new-players", "title": "New players", **series}],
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
    {"transcript": []},
    {"transcript": [{"at": True, "text": "a"}]},
    {"transcript": [{"at": 50.5, "text": "From another video."}]},
], ids=str)
def test_problems_are_named(folder, changes):
    video = entry(**changes)
    write(folder, video)
    found = check.problems(folder)
    assert len(found) == 1, found
    assert video["id"] in found[0]


@pytest.mark.parametrize("changes", [
    {"seconds": 0},
    {"file": "A-Clip-1.mp4"},
    {"transcript": [{"at": float("nan"), "text": "a"}]},
], ids=str)
def test_what_a_reader_refuses_is_a_problem(folder, changes):
    write(folder, entry(**changes))
    assert check.problems(folder)


def test_a_file_that_is_no_video_is_a_problem(folder):
    (folder / "a-clip-1.mp4").write_bytes(b"no video")
    write(folder, entry(seconds=0))
    assert check.problems(folder)


@pytest.mark.parametrize("changes", [{"id": "season-2"}, {"title": ""}],
                         ids=str)
def test_a_series_that_a_reader_drops_is_a_problem(folder, changes):
    write(folder, entry(series=changes.get("id", "new-players")), **changes)
    found = check.problems(folder)
    assert len(found) == 1 and "series" in found[0], found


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


def test_add_refuses_sound_alone(folder, sources):
    write(folder, entry())
    ffmpeg("-f", "lavfi", "-i", "sine", "-t", "1", sources / "sound.mp4")
    result = add(folder, sources, video=sources / "sound.mp4")
    assert result.returncode != 0 and "sound.mp4" in result.stderr
    assert listed(folder) == [entry()]


def test_a_refused_entry_leaves_all_as_it_was(folder, sources):
    write(folder, entry())
    late = sources / "late.srt"
    late.write_text("1\n00:00:10,000 --> 00:00:11,000\nToo late.\n")
    result = add(folder, sources, captions=late)
    assert result.returncode != 0 and "longer than the video" in result.stderr
    assert listed(folder) == [entry()]
    assert sorted(path.name for path in folder.iterdir()) == [
        "a-clip-1.jpg", "a-clip-1.mp4", "videos.json"]


def test_add_refuses_a_list_that_a_browser_can_not_read(folder, sources):
    write(folder, entry(id="other",
                        transcript=[{"at": float("nan"), "text": "a"}]))
    before = (folder / "videos.json").read_text()
    result = add(folder, sources)
    assert result.returncode != 0 and "NaN" in result.stderr
    assert (folder / "videos.json").read_text() == before


def test_add_refuses_a_file_that_is_no_video(folder, sources):
    write(folder, entry())
    (sources / "broken.mp4").write_bytes(b"no video")
    result = add(folder, sources, video=sources / "broken.mp4")
    assert result.returncode != 0 and "broken.mp4" in result.stderr
    assert listed(folder) == [entry()]
    assert not (folder / "a-clip-2.mp4").exists()


@pytest.mark.parametrize("captions", [
    "1\n00:00:00 --> 00:00:01\nNo milliseconds.\n",
    "1\n00:00:00,100 --> 00:00:00,400\n\nA line too low.\n",
    "1\n00:00:00,100 --> 00:00:00,400\nOne.\n"
    "2\n00:00:00,500 --> 00:00:00,900\nTwo.\n",
    "Words alone.\n",
], ids=["no milliseconds", "a gap", "no gap", "no times"])
def test_add_refuses_captions_it_would_lose(folder, sources, captions):
    write(folder, entry())
    bad = sources / "bad.srt"
    bad.write_text(captions)
    result = add(folder, sources, captions=bad)
    assert result.returncode != 0 and "bad.srt" in result.stderr
    assert listed(folder) == [entry()]
    assert not (folder / "a-clip-2.mp4").exists()


def test_a_caption_can_start_after_an_hour():
    assert adder.transcript(
        "1\n01:01:01,500 --> 01:01:02,000\nLate.\n") == [
            {"at": 3661.5, "text": "Late."}]


def test_the_check_says_whether_it_found_a_problem(folder):
    script = folder / "check.py"
    script.write_text(Path(check.__file__).read_text())
    for video, code in (entry(), 0), (entry(title=""), 1):
        write(folder, video)
        assert subprocess.run([sys.executable, script]).returncode == code


def test_add_refuses_an_unknown_series(folder, sources):
    write(folder, entry())
    result = add(folder, sources, id="new-clip", series="trailers")
    assert result.returncode != 0 and "trailers" in result.stderr
    assert listed(folder) == [entry()]
    assert not list(folder.glob("new-clip*"))


def test_the_real_list():
    assert check.problems(HERE) == []
