StickMUD soundpack @PACK@ for MUSHclient

This pack plays StickMUD's sound effects in MUSHclient: tells and channels,
combat, fishing, doors, footsteps and more. Most places also have a quiet
background sound, such as waves at the shore or drops in a cave, and some
sound different at night. The game picks the sound and MUSHclient plays it
from your own computer.

Checked with MUSHclient 5.06.


How to install

1. Unzip the pack. In it is a folder named StickMUD, which holds the file
   StickMUD.mcl.
2. Move that folder into the folder "worlds", where MUSHclient is installed.
   Any other folder works too, as long as the files stay together.
3. In MUSHclient, open the File menu and choose Open World, or press
   Control+O. Open the file StickMUD.mcl in the StickMUD folder. It connects
   to the game.
4. Log in to the game, or make a new character. If the game asks to enable
   sound, choose yes. The game then says that it found soundpack @PACK@. It
   says so once for each character.
5. Type: media on
6. Type: media play comm.tell
   You hear the sound of a tell.


If you already have a world for StickMUD

Keep your world, and add only the plugin:

1. Unzip the pack and move the folder as above.
2. Open your own world. In the File menu, choose Plugins, or press
   Shift+Control+P. Choose Add, and pick StickMUD_Sounds.xml in the StickMUD
   folder.
3. To hear sounds while another window is in front, choose Immediate in the
   Game menu, or press Control+I. Type this and choose Run:
   SetOption("play_sounds_in_background", 1)
   It needs scripting turned on, with Lua as the language. To check, choose
   Configure, then Scripting, in the Game menu, or press Shift+Control+6.
4. Save your world, disconnect and connect again. The game learns that you
   can hear sounds when you connect.


Changing what you hear

Type these in the game:

media off                   turns all sound off
media mute combat           turns off the combat sounds
media unmute combat         turns them on again
media mute ambience         turns off only the background sound
media volume comm.tell 30   makes the sound of a tell quieter
help media                  tells you the rest


The background sound goes on for as long as you stay.


When a new pack comes out

The game tells you when there is a new pack. Get it at:

https://github.com/StickMUD/StickMUDSounds/releases/latest

Close MUSHclient and replace the files with the new ones. If you changed
StickMUD.mcl, keep your copy of that file. A sound your pack doesn't have
yet stays silent.


If something is wrong

You see lines that start with !!SOUND: the plugin isn't loaded, or triggers
are turned off for your world. If you play the same character in another
client, type media pack off there. The plugin tells the game again when you
are back.

You hear nothing: type media in the game. It says whether sound is on, and
that it reaches you over MSP. If it says there is no sound protocol, connect
again with the plugin loaded. If it says all is well, check the files: the
folder "sounds" must be beside StickMUD_Sounds.xml, in the same folder.


How to remove the pack

In the game, type media pack off. Remove the plugin in the File menu, under
Plugins, and delete the StickMUD folder. If your own world file is in that
folder, move it out first.


About the sounds

These sounds were made for StickMUD. They are free to use and share.
