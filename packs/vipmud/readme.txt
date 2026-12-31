StickMUD soundpack @PACK@ for VIPMud

This pack plays StickMUD's sound effects in VIPMud: tells and channels,
combat, fishing, doors, footsteps and more. The game picks the sound and
VIPMud plays it from your own computer. There is no music in the pack.

Checked with VIPMud 2.0.16 in its 30 day trial. The pack should also work in
the free version, but we could not check that yet. Please tell us how it
goes, with the bug command in the game.


Before you install

Do you already have your own rules for StickMUD, in the file StickMUD.set?
Then keep your file. When you unzip the pack and Windows asks to replace
StickMUD.set, say no. Add this line to your file instead:

#load StickMUD\sounds.set


How to install

1. Start VIPMud once, then close it. This makes the folder "VIP Mud" in your
   Documents folder.
2. Unzip everything in this pack into that "VIP Mud" folder. It adds to the
   folders "sounds" and "StickMUD" there.
3. Start VIPMud and add a character. Type the Mud name as StickMUD, with the
   same capital letters. The host name is stickmud.com and the port is 7680.
   If you already have a character, check that its Mud name is StickMUD.
4. Connect and log in to the game.
5. Type: soundpack
   The game answers that soundpack @PACK@ is noted. You do this once.
6. Type: media on
7. Type: media play comm.tell
   You hear the sound of a tell.


Changing what you hear

Type these in the game:

media off                   turns all sound off
media mute combat           turns off the combat sounds
media unmute combat         turns them on again
media volume comm.tell 30   makes the sound of a tell quieter
help media                  tells you the rest


When a new pack comes out

The media command in the game tells you when there is a new pack. Get it at:

https://github.com/StickMUD/StickMUDSounds/releases/latest

Unzip it into the "VIP Mud" folder as before, and let it replace
sounds.set. Then connect and type soundpack again.


If something is wrong

VIPMud says "File not found": the game doesn't know your pack. Type
soundpack. If it still happens, the sounds are in the wrong folder. The file
tell.mp3 belongs in the folder "comm", in the folder "sounds", in the folder
"VIP Mud".

The game answers "What?" to soundpack: VIPMud didn't load the pack. Check
that the Mud name of your character is StickMUD.

VIPMud reads out lines that start with !!SOUND: the same check helps.


How to remove the pack

1. In the game, type: media pack off
2. In the folder "VIP Mud", open "StickMUD". Delete sounds.set, and take the
   #load line out of StickMUD.set.
3. In the folder "sounds", delete the folders combat, comm, event, fishing,
   status, ui and world. If another game's pack uses one of them, delete only
   StickMUD's files.


About the sounds

These sounds were made for StickMUD. They are free to use and share.
