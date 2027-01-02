"""Tests for the client soundpacks. Run from the repository's root:

    python3 -m unittest packs.test_packs

They need ffmpeg and lua5.1.
"""

import filecmp
import io
import json
import subprocess
import tempfile
import unittest
import wave
import xml.etree.ElementTree as ElementTree
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from packs import build

ROOT = Path(__file__).resolve().parent.parent
SOUNDS = ROOT / "sounds"


class Scratch(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)


class Effects(unittest.TestCase):
    def test_every_effect_is_found(self):
        names = build.effects(SOUNDS)
        self.assertEqual(len(names), 35)
        self.assertIn("world/door_open.mp3", names)

    def test_no_track_from_the_top_folder(self):
        # The Tabletop Audio tracks there are not ours to hand out.
        self.assertEqual(
            [name for name in build.effects(SOUNDS) if "/" not in name], [])


class Loops(unittest.TestCase):
    def test_every_loop_is_found(self):
        names = build.loops(SOUNDS)
        self.assertEqual(len(names), 32)
        self.assertIn("ambience/forest-night.mp3", names)

    def test_a_loop_is_not_an_effect(self):
        self.assertFalse(set(build.loops(SOUNDS)) & set(build.effects(SOUNDS)))


class Wav(Scratch):
    def test_wav_has_only_the_blocks_vipmud_plays(self):
        wav = self.tmp / "tell.wav"
        build.to_wav(SOUNDS / "comm/tell.mp3", wav)
        self.assertEqual(build.wav_blocks(wav), [b"fmt ", b"data"])
        with wave.open(str(wav)) as sound:
            self.assertEqual(
                (sound.getnchannels(), sound.getsampwidth(),
                 sound.getframerate()), (1, 2, 22050))
            self.assertGreater(sound.getnframes(), 2000)

    def test_a_bad_mp3_stops_the_build(self):
        bad = self.tmp / "bad.mp3"
        bad.write_bytes(b"not sound")
        with self.assertRaisesRegex(SystemExit, "bad.mp3"):
            build.to_wav(bad, self.tmp / "bad.wav")


class Packs(unittest.TestCase):
    """What the two zip files hold, as pack 7. Built twice, to compare."""

    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.out = Path(scratch.name)
        with ThreadPoolExecutor(2) as pool:
            cls.paths, cls.again = pool.map(
                build.build, (7, 7), (cls.out / "one", cls.out / "two"))
        cls.vipmud, cls.mushclient = [
            {entry: archive.read(entry) for entry in archive.namelist()}
            for archive in map(zipfile.ZipFile, cls.paths)]

    def test_the_names_have_the_pack_number(self):
        self.assertEqual([path.name for path in self.paths],
                         ["StickMUD-VIPMud-7.zip", "StickMUD-MUSHclient-7.zip"])

    def test_two_builds_are_the_same(self):
        for one, two in zip(self.paths, self.again, strict=True):
            with self.subTest(one.name):
                self.assertTrue(filecmp.cmp(one, two, shallow=False))

    def test_text_files_suit_windows(self):
        for files in (self.vipmud, self.mushclient):
            for name, data in files.items():
                if name.endswith((".mp3", ".wav")):
                    continue
                with self.subTest(name):
                    data.decode("ascii")
                    self.assertEqual(data.count(b"\n"), data.count(b"\r\n"))
                    self.assertNotIn(b"@PACK@", data)

    def test_mushclient_has_every_sound_as_a_wav(self):
        self.assertEqual(
            sorted(name for name in self.mushclient if "/sounds/" in name),
            sorted(f"StickMUD/sounds/{name[:-4]}.wav" for name in
                   build.effects(SOUNDS) + build.loops(SOUNDS)))

    def test_mushclient_loops_are_as_they_were_made(self):
        # They join their own start, so a fade would be heard as a gap.
        for name in build.loops(SOUNDS):
            data = self.mushclient[f"StickMUD/sounds/{name[:-4]}.wav"]
            with self.subTest(name), wave.open(io.BytesIO(data)) as sound:
                self.assertEqual(
                    (sound.getnchannels(), sound.getframerate(),
                     sound.getnframes()), (1, 22050, 64 * 22050))
        path = self.out / "forest.wav"
        build.to_wav(SOUNDS / "ambience/forest.mp3", path)
        self.assertEqual(
            self.mushclient["StickMUD/sounds/ambience/forest.wav"],
            path.read_bytes())

    def test_vipmud_loops_are_long_and_fade(self):
        # VIPMud is silent for a moment each time a file starts over.
        for name in build.loops(SOUNDS):
            mp3, wav = self.out / "long.mp3", self.out / "long.wav"
            mp3.write_bytes(self.vipmud[f"sounds/{name}"])
            build.to_wav(mp3, wav)
            with self.subTest(name), wave.open(str(wav)) as sound:
                seconds = sound.getnframes() / 22050
                self.assertTrue(191 < seconds < 193, seconds)
                data = memoryview(
                    sound.readframes(sound.getnframes())).cast("h")
                edge = 22050 // 20
                ends = max(map(abs, [*data[:edge], *data[-edge:]]))
                self.assertLess(ends, max(map(abs, data[::7])) / 8)
                # The same 64 seconds three times, apart from the fades
                minute = 64 * 22050
                first = data[2 * 22050:62 * 22050:97]
                for again in (1, 2):
                    other = data[again * minute + 2 * 22050:
                                 again * minute + 62 * 22050:97]
                    apart = sum(abs(a - b) for a, b in zip(first, other))
                    self.assertLess(apart, sum(map(abs, first)) / 4, again)

    def test_the_packs_are_not_too_big(self):
        for path in self.paths:
            self.assertLess(path.stat().st_size, 55_000_000, path.name)

    def test_vipmud_has_every_sound_and_both_files_for_effects(self):
        # VIPMud's own MSP plays tell.mp3.wav for "tell.mp3", and only when
        # tell.mp3 is there too. The script plays tell.mp3.
        names = build.effects(SOUNDS)
        self.assertEqual(
            sorted(name for name in self.vipmud if name.startswith("sounds/")),
            sorted([f"sounds/{name}" for name in names] +
                   [f"sounds/{name}.wav" for name in names] +
                   [f"sounds/{name}" for name in build.loops(SOUNDS)]))
        for name in names:
            self.assertEqual(self.vipmud[f"sounds/{name}"],
                             (SOUNDS / name).read_bytes(), name)

    def test_vipmud_script(self):
        self.assertEqual(self.vipmud["StickMUD/StickMUD.set"].split(b"\r\n")[-2],
                         rb"#load StickMUD\sounds.set")
        rules = [rule for rule in
                 self.vipmud["StickMUD/sounds.set"].decode().splitlines()
                 if rule and not rule.startswith(";")]
        self.assertEqual(rules, [
            "#trigger {!!SOUND(Off*)} {#gagline all;#pc 0 stop}",
            "#trigger {!!SOUND(* V=* L=* U=*)} {#gagline all;#play {%1} %2}",
            "#trigger {!!AMBIENCE(Off)} {#gagline all;#pc %MP3Loop stop}",
            "#trigger {!!AMBIENCE(Volume V=*)} "
            "{#gagline all;#pc %MP3Loop volume %1}",
            "#trigger {!!AMBIENCE(Play * V=*)} "
            "{#gagline all;#pc %MP3Loop stop;#playloop {%1} %2}",
            "#trigger {StickMUD rebooted *} {media pack found 7}",
            "#alias {soundpack} {media pack 7}"])

    def test_vipmud_stops_the_loop_when_the_connection_ends(self):
        # A second OnDisconnect replaces the first. So it is in the file that
        # a player with rules of their own keeps, and not in sounds.set.
        rule = "#alias {OnDisconnect} {#pc %MP3Loop stop}"
        self.assertIn(rule.encode(), self.vipmud["StickMUD/StickMUD.set"])
        self.assertNotIn(b"OnDisconnect", self.vipmud["StickMUD/sounds.set"])
        # They get it where they add the #load line, and at an update.
        readme = self.vipmud["StickMUD soundpack readme.txt"].decode()
        for start, end in (("Before you install", "How to install"),
                           ("When a new pack comes out",
                            "If something is wrong")):
            with self.subTest(start):
                part = readme[readme.index(start):readme.index(end)]
                self.assertIn(f"\n{rule}", part.replace("\r", ""))

    def test_the_readme_files_say_the_steps(self):
        vipmud = self.vipmud["StickMUD soundpack readme.txt"].decode()
        mushclient = self.mushclient["StickMUD/readme.txt"].decode()
        for readme in (vipmud, mushclient):
            for words in ("media on", "media play comm.tell", "media mute",
                          "media mute ambience", "background sound",
                          "media volume", "media off", "free to use and share",
                          "https://github.com/StickMUD/StickMUDSounds/"
                          "releases/latest"):
                self.assertIn(words, readme)
            self.assertNotIn("no music", readme)
            self.assertLessEqual(max(map(len, readme.splitlines())), 78)
        # To remove the pack, they delete each folder of sounds.
        remove = vipmud[vipmud.index("How to remove the pack"):]
        for folder in (*build.FOLDERS, "ambience"):
            self.assertIn(folder, remove)
        # A player's own rules must survive the unzip step.
        self.assertLess(vipmud.index("already have your own rules"),
                        vipmud.index("Unzip"))
        for words in (r"#load StickMUD\sounds.set", "media pack off",
                      "soundpack 7"):
            self.assertIn(words, vipmud)
        # And the update too.
        update = vipmud[vipmud.index("When a new pack comes out"):
                        vipmud.index("If something is wrong")]
        self.assertIn("Keep your own StickMUD.set", " ".join(update.split()))
        # The game keeps the number with the character.
        self.assertIn("once for each character", " ".join(vipmud.split()))
        # The game answers an unknown command with any of many remarks.
        self.assertNotIn('"What?"', vipmud)
        for readme in (vipmud, mushclient):
            self.assertIn("You hear nothing", readme)
        self.assertIn('folder "sounds" must be beside', mushclient)


MUSHCLIENT = ROOT / "packs/mushclient"
# MUSHclient's functions, recording what the plugin asks for.
STUBS = r"""
calls = {}
local function record(name, code)
  return function(...)
    local parts = {name}
    for i = 1, select("#", ...) do
      parts[#parts + 1] = tostring((select(i, ...)))
    end
    calls[#calls + 1] = table.concat(parts, "|")
    return code or 0
  end
end
PlaySound = record("PlaySound", tonumber(arg[1]))
StopSound, Note, ColourTell = record("StopSound"), record("Note"), record("ColourTell")
NoteStyle, SendNoEcho = record("NoteStyle"), record("SendNoEcho")
RGBColourToName = tostring
GetPluginID = function() return "id" end
GetPluginInfo = function(id, what)
  assert(id == "id" and what == 20)
  return "C:\\MUSHclient\\worlds\\StickMUD\\"
end
error_code = {eOK = 0, eCannotPlaySound = 30004, eFileNotFound = 30051}
"""
FOLDER = "C:\\MUSHclient\\worlds\\StickMUD\\sounds\\"


class MushclientPlugin(unittest.TestCase):
    def setUp(self):
        self.plugin = ElementTree.parse(MUSHCLIENT / "StickMUD_Sounds.xml")
        self.script = self.plugin.findtext("script")

    def lua(self, code, result=0) -> list[str]:
        """What code prints after the plugin's script is loaded."""
        done = subprocess.run(
            ["lua5.1", "-", str(result)], text=True, capture_output=True,
            input=f"{STUBS}\n{self.script}\n{code}\n")
        self.assertEqual(done.stderr, "")
        return done.stdout.splitlines()

    def line(self, *lines, result=0) -> list[str]:
        """What the plugin does with lines from the game, each in one color."""
        send = "".join(
            f"on_tag('', {json.dumps(line)}, {{}}, {{{{text={json.dumps(line)}, "
            "textcolour=7, backcolour=0, style=1}})\n" for line in lines)
        return self.lua(send + "print(table.concat(calls, '\\n'))", result)

    def played(self, line) -> list[str]:
        return [call for call in self.line(line) if call]

    def test_it_accepts_msp_and_nothing_else(self):
        self.assertEqual(self.lua(
            'print(OnPluginTelnetRequest(90, "WILL"), '
            'OnPluginTelnetRequest(90, "SENT_DO"), '
            'OnPluginTelnetRequest(91, "WILL"))'), ["true\ttrue\tfalse"])

    def test_it_plays_the_file_a_line_names(self):
        [call] = self.played(
            "!!SOUND(comm/tell_send.mp3 V=50 L=1 U=https://x.example/s/)")
        name, buffer, path, loop, volume, pan = call.split("|")
        self.assertEqual((name, buffer, path, loop, pan),
                         ("PlaySound", "0", FOLDER + r"comm\tell_send.wav",
                          "false", "0"))
        self.assertAlmostEqual(float(volume), -6.02, places=2)

    def test_volume(self):
        for part, volume in ((" V=100", "0"), ("", "0"), (" V=250", "0")):
            with self.subTest(part):
                [call] = self.played(f"!!SOUND(ui/bell.mp3{part})")
                self.assertEqual(call.split("|")[4], volume)
        self.assertEqual(self.played("!!SOUND(ui/bell.mp3 V=0)"), [])

    def test_sound_off_leaves_the_ambience(self):
        # MUSHclient picks buffers 1 to 5 for the effects. The game sends
        # this line at each sign-in, and 0 would stop every buffer.
        for line in ("!!SOUND(Off)", "!!SOUND(Off U=https://x.example/)"):
            self.assertEqual(self.played(line),
                             [f"StopSound|{buffer}" for buffer in range(1, 6)])

    def test_ambience_plays_in_its_own_buffer(self):
        for name in ("forest", "forest-night"):
            # MUSHclient keeps the old sound when it can't open the new file,
            # and the loop of the last place would be wrong here.
            self.assertEqual(
                self.played(f"!!AMBIENCE(Play ambience/{name}.mp3 V=100)"),
                ["StopSound|10",
                 f"PlaySound|10|{FOLDER}ambience\\{name}.wav|true|0|0"])

    def test_ambience_volume(self):
        [call] = self.played("!!AMBIENCE(Volume V=50)")
        name, buffer, path, loop, volume, pan = call.split("|")
        self.assertEqual((name, buffer, path, loop, pan),
                         ("PlaySound", "10", "", "true", "0"))
        self.assertAlmostEqual(float(volume), -6.02, places=2)

    def test_ambience_off(self):
        self.assertEqual(self.played("!!AMBIENCE(Off)"), ["StopSound|10"])

    def test_an_ambience_name_can_not_leave_the_pack(self):
        for name in ("../../x.mp3", r"a\b.mp3", "C:/x.mp3", "/x.mp3", ""):
            with self.subTest(name):
                self.assertEqual(
                    self.played(f"!!AMBIENCE(Play {name} V=50)"), [])

    def test_ambience_it_can_not_read_is_hidden(self):
        for body in ("Fade V=1", "", "Play", "Volume", "Volume V=0",
                     "Play ambience/forest.mp3 V=0"):
            with self.subTest(body):
                self.assertEqual(self.played(f"!!AMBIENCE({body})"), [])

    def test_ambience_that_is_not_playing_is_no_error(self):
        # A new volume for an empty buffer fails, and nothing is wrong.
        calls = self.line("!!AMBIENCE(Volume V=50)", result=30004)
        self.assertEqual(len(calls), 1)

    def test_tags_after_an_ambience_tag_count_too(self):
        self.assertEqual(
            self.played("!!AMBIENCE(Off)!!SOUND(ui/bell.mp3) "
                        "!!AMBIENCE(Play ambience/cave.mp3 V=100)")[:4],
            ["StopSound|10", f"PlaySound|0|{FOLDER}ui\\bell.wav|false|0|0",
             "StopSound|10",
             f"PlaySound|10|{FOLDER}ambience\\cave.wav|true|0|0"])

    # MUSHclient doesn't call a plugin that is turned off, so a lost
    # connection couldn't stop it later.
    def test_it_stops_with_the_connection_and_the_plugin(self):
        for when in ("OnPluginDisconnect", "OnPluginDisable",
                     "OnPluginClose"):
            self.assertEqual(self.lua(
                f"{when}()\nprint(table.concat(calls, '\\n'))"),
                ["StopSound|10"], when)

    def test_a_name_can_not_leave_the_pack(self):
        for name in ("../../x.mp3", r"a\b.mp3", "C:/x.mp3", "/x.mp3",
                     "comm/tell", "comm/../x.mp3", "a.b/x.mp3", ""):
            with self.subTest(name):
                self.assertEqual(self.played(f"!!SOUND({name} V=50)"), [])

    def test_music_is_hidden_and_not_played(self):
        self.assertEqual(self.played("!!MUSIC(comm/tell.mp3 V=50)"), [])

    def test_text_around_a_tag_is_shown_again(self):
        # The game's older sound() writes a tag right after unfinished text.
        self.assertEqual(
            self.played("You wait. !!SOUND(weather/rain.wav V=50 L=1 P=50 "
                        "U=https://x.example/)")[1:],
            ["NoteStyle|1", "ColourTell|7|0|You wait. ", "NoteStyle|0",
             "Note|"])

    def test_only_sound_tags_are_removed(self):
        for line, shown in (
                ("Try !!HELP(topic). !!SOUND(Off)", "Try !!HELP(topic). "),
                ("!!SOUND(Off) !!HELP(topic)", " !!HELP(topic)"),
                ("!!SOUND(Off)!!HELP(a) !!MUSIC(Off)", "!!HELP(a) ")):
            with self.subTest(line):
                calls = self.played(line)
                self.assertEqual(calls[0], "StopSound|1")
                self.assertEqual("".join(
                    call.split("|")[3] for call in calls
                    if call.startswith("ColourTell")), shown)

    def test_each_color_is_kept(self):
        line = "Red blue !!SOUND(Off) end"
        runs = "{text='Red ',textcolour=1,backcolour=0,style=0}," \
               "{text='blue !!SOU',textcolour=2,backcolour=0,style=0}," \
               "{text='ND(Off) end',textcolour=3,backcolour=0,style=0}"
        calls = self.lua(f"on_tag('', '{line}', {{}}, {{{runs}}})\n"
                         "print(table.concat(calls, '\\n'))")
        self.assertEqual([call for call in calls if "ColourTell" in call],
                         ["ColourTell|1|0|Red ", "ColourTell|2|0|blue ",
                          "ColourTell|3|0| end"])

    def test_a_missing_file_says_nothing(self):
        calls = self.line("!!SOUND(comm/nosuch.mp3 V=50)", result=30051)
        self.assertEqual(len(calls), 1)

    def test_another_sound_error_is_told_once(self):
        calls = self.line("!!SOUND(ui/bell.mp3)", "!!SOUND(ui/bell.mp3)",
                          result=30004)
        self.assertEqual(sum(call.startswith("Note|") for call in calls), 1)

    def test_it_tells_the_game_its_number(self):
        # The game prints this line at the end of each sign-in.
        self.assertEqual(self.lua(
            "on_sign_in()\nprint(table.concat(calls, '\\n'))"),
            ["SendNoEcho|media pack found @PACK@"])
        trigger = self.plugin.findall(".//trigger")[1]
        self.assertEqual(trigger.get("script"), "on_sign_in")
        for option in ("enabled", "regexp", "keep_evaluating"):
            self.assertEqual(trigger.get(option), "y", option)
        for option in ("omit_from_output", "omit_from_log"):
            self.assertIsNone(trigger.get(option), option)
        line = "StickMUD rebooted 13m 24s ago. The next scheduled reboot is"
        self.assertRegex(line, trigger.get("match"))
        self.assertRegex("StickMUD rebooted 1s ago.", trigger.get("match"))
        self.assertNotRegex(f"Bob says: {line}", trigger.get("match"))

    def test_the_trigger(self):
        trigger = self.plugin.findall(".//trigger")[0]
        for line in ("!!SOUND(Off)", "You wait. !!SOUND(a.wav V=1)",
                     "!!MUSIC(a.mp3)", "!!AMBIENCE(Off)"):
            self.assertRegex(line, trigger.get("match"))
        self.assertNotRegex("Watch out!! SOUND the horn", trigger.get("match"))
        for option in ("enabled", "regexp", "keep_evaluating",
                       "omit_from_output", "omit_from_log"):
            self.assertEqual(trigger.get(option), "y", option)
        self.assertEqual(trigger.get("script"), "on_tag")


class MushclientWorld(unittest.TestCase):
    def test_the_world_file(self):
        root = ElementTree.parse(MUSHCLIENT / "StickMUD.mcl").getroot()
        world = root.find("world")
        self.assertEqual((world.get("site"), world.get("port")),
                         ("stickmud.com", "7680"))
        for option in ("enable_scripts", "enable_triggers",
                       "play_sounds_in_background"):
            self.assertEqual(world.get(option), "y", option)
        self.assertEqual(world.get("script_language"), "Lua")
        # Without it the client gives the game a blank name.
        self.assertEqual(world.get("terminal_identification"), "mushclient")
        self.assertFalse({"player", "password"} & set(world.keys()))
        self.assertEqual(root.find("include").attrib, {
            "name": r"$WORLDDIR\StickMUD_Sounds.xml", "plugin": "y"})


if __name__ == "__main__":
    unittest.main()
