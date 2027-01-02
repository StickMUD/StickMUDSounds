StickMUD soundpack @PACK@ for VIPMud

This pack plays StickMUD's sound effects in VIPMud: tells and channels,
combat, fishing, doors, footsteps and more. Most places also have a quiet
background sound, such as waves at the shore or drops in a cave, and some
sound different at night. The game picks the sound and VIPMud plays it from
your own computer.

Checked with VIPMud 2.0.16 in its 30 day trial. The pack should also work in
the free version, but we could not check that yet. Please tell us how it
goes, with the bug command in the game.


Before you install

Do you already have your own rules for StickMUD, in the file StickMUD.set?
Then keep your file. When you unzip the pack and Windows asks to replace
StickMUD.set, say no. Add these two lines to your file instead:

#load StickMUD\sounds.set
#alias {OnDisconnect} {#pc %MP3Loop stop}

The first line loads the pack. The second stops the background sound when the
connection ends. Without it, the sound plays on until you sign in again or
close VIPMud. If you already have an OnDisconnect alias, don't add the second
line. Put a semicolon and #pc %MP3Loop stop at the end of your alias's
commands.


How to install

1. Start VIPMud once and answer its questions, until you reach the Mud
   Character List. Then close it. This makes the folder "VIP Mud" in your
   Documents folder.
2. Unzip everything in this pack into that "VIP Mud" folder. Windows
   suggests a new folder named after the pack: change it to the "VIP Mud"
   folder. The pack adds to the folders "sounds" and "StickMUD" there.
3. Start VIPMud. In the Mud Character List, press Control+A to add a
   character. Pass over the list called Select Mud. Type StickMUD as the Mud
   Name, with the same capital letters, stickmud.com as the Host Name and
   7680 as the Port Number. If you already have a character, press Control+E
   and check that its Mud Name is StickMUD.
4. Connect, and log in to the game or make a new character. If the game asks
   to enable sound, choose yes. The game then says that it found soundpack
   @PACK@. It says so once for each character.
5. Type: media on
6. Type: media play comm.tell
   You hear the sound of a tell.


Changing what you hear

Type these in the game:

media off                   turns all sound off
media mute combat           turns off the combat sounds
media unmute combat         turns them on again
media mute ambience         turns off only the background sound
media volume comm.tell 30   makes the sound of a tell quieter
help media                  tells you the rest

The background sound goes on for as long as you stay. About every three
minutes it fades out and starts over.


When a new pack comes out

The game tells you when there is a new pack. Get it at:

https://github.com/StickMUD/StickMUDSounds/releases/latest

1. Close VIPMud.
2. Unzip the new pack into a new folder, not into the "VIP Mud" folder.
3. Copy its folder "sounds" into the "VIP Mud" folder, and let it replace
   the files there.
4. Copy only the file sounds.set from its folder "StickMUD" into the folder
   "StickMUD" in "VIP Mud", and let it replace the old one. Keep your own
   StickMUD.set, because your rules may be in it.
5. Look for the word OnDisconnect in your StickMUD.set. Soundpack 1 didn't
   have it. If it isn't there, add this line:

#alias {OnDisconnect} {#pc %MP3Loop stop}

   It stops the background sound when the connection ends. If your own alias
   is there, "Before you install" above says what to add to it.
6. Start VIPMud and connect. The game says that it found the new pack.


If something is wrong

You hear nothing: type media on. Each character needs it once. Then type
media. It says whether sound is on, and that it reaches you over MSP. If it
says that it waits for a soundpack, type soundpack.

VIPMud says "File not found": the game doesn't know your pack. Type
soundpack. If it still happens, the sounds are in the wrong folder. The file
tell.mp3 belongs in the folder "comm", in the folder "sounds", in the folder
"VIP Mud".

You type soundpack, and the game doesn't say that the pack is noted: VIPMud
didn't load the pack. Check that the Mud name of your character is StickMUD.

VIPMud reads out lines that start with !!SOUND: check the Mud name too.

You play the same character in another client and see lines that start with
!!SOUND: type media pack off there. The pack tells the game again when you
are back.


How to remove the pack

1. In the game, type: media pack off
   Then close VIPMud.
2. In the folder "VIP Mud", open "StickMUD". Delete sounds.set, and take the
   #load line out of StickMUD.set.
3. In the folder "sounds", delete the folders ambience, combat, comm, event,
   fishing, status, ui and world. If another game's pack uses one of them,
   delete only StickMUD's files.


About the sounds

These sounds were made for StickMUD. They are free to use and share.
