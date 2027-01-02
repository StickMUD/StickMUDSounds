# StickMUDSounds

This site hosts the sound files for StickMUD, many of which are 10 minute ambiences that play in the background as players move from area to area within the game.  The 10 minute ambiences are created by "Tabletop Audio" and are intended to be used from this website only for the purpose of supporting game play at the StickMUD text-based adventure game.

The short sound effects in `sounds/combat`, `comm`, `event`, `fishing`, `status`, `ui` and `world` were made for StickMUD. They are free to use and share.

The loops in `sounds/ambience` play in the background of a place, and some places have another one for the night. They were made for StickMUD too, and are free to use and share. A script makes them, with Python 3, numpy and ffmpeg:

```
python3 packs/make_ambience.py
python3 -m unittest packs.test_ambience
```

Name one or more loops, such as `forest`, to make only those. The rules for a new loop are at the top of the script.

## Videos

`videos/` holds the tutorial videos, a picture for each, and `videos.json`, which lists them. The [web client](https://github.com/StickMUD/StickMUDWebClient) reads the list as it is here, so a video shows up there once it is merged. The website and the game carry a copy, and get it with their next release.

To add a video, or a new cut of one, run this with Python 3, ffmpeg and pytest:

```
python3 videos/add.py --id the-way-home --series new-players \
    --title "The Way Home" --summary "Take the gateway back." \
    --video home.mp4 --captions home.srt --poster home.png
python3 -m pytest videos
```

An id never changes once it is merged: links and the game use it. A new cut gets a new file name, and the old file stays until no copy of the list names it.

## Soundpacks

Some clients can't download sounds, so their players install a soundpack: one zip file with every effect, a background loop for each kind of place, and the rules that play them. The packs are on the [releases page](https://github.com/StickMUD/StickMUDSounds/releases/latest).

* **VIPMud**: `StickMUD-VIPMud-<number>.zip`
* **MUSHclient**: `StickMUD-MUSHclient-<number>.zip`

Each has a readme with the steps.

### Building a pack

You need Python 3, ffmpeg and, for the tests, Lua 5.1.

```
python3 -m unittest packs.test_packs
python3 packs/build.py 1
```

The number is the pack's own, one higher for each release. Both zip files go to `dist/`. Attach them to a release tagged `pack-<number>`.

The VIPMud pack holds each background loop three times in a row, because VIPMud is silent for a moment whenever a file starts over.

### Adding a sound effect or a loop

VIPMud shows an error box for a sound file it can't find, so the order matters:

1. Add the MP3 to its folder here, and update the count in `packs/test_packs.py`. Don't add a loop's MP3 by hand: write the loop in `packs/make_ambience.py`, add its name to the list in `packs/test_ambience.py`, and run `python3 packs/make_ambience.py <name>`, which makes the file. Both this and `python3 -m unittest packs.test_ambience` need numpy. When the tests pass, merge it.
2. Build and release the next pack.
3. In StickMUD, add the event and list its file with the new pack's number.

A better recording under the same name needs no new number in the game. Players get it with the next pack.
