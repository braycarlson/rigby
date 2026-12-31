# Effects

This page describes the settings in the rigby window. An effect is only displayed if its model is installed. The models are listed in [Setup](setup.md#models).

## Background

The background can be blurred, or replaced with an image or a colour.

| Setting | Description |
|---|---|
| Strength | The amount of blur. |
| Only me | Other people in the picture are hidden. |
| Depth | Objects in front of you, such as a microphone arm, remain visible. Distant objects are blurred more. |

## Face

| Setting | Description |
|---|---|
| Auto frame | The picture is cropped to follow your face. |
| Avatar | An avatar is drawn in your place. |
| Style | Glasses, a hat and the colour of your lips, hair and clothes. |
| Skin smoothing | The amount of smoothing. |
| Reactions | An emoji is drawn when you make a gesture. |

There are three avatars:

| Avatar | Description |
|---|---|
| Character | An animated bear that follows the movement of your face. |
| Image | A PNG image that you choose. |
| Portrait | A photo that is animated with the movement of your face. |

An image avatar can have variants for when you talk or blink. For `fox.png`, add `fox-talking.png`, `fox-blink.png` and `fox-talking-blink.png` to the same directory.

A portrait requires a photo with one face that is clearly visible. The background is part of the photo. For this reason, Auto frame, Style, Skin smoothing and the background settings are hidden while Portrait is selected.

## Looks

A look is a colour filter, such as Warm, Film or Noir. Click one of the samples below the preview to apply it. Letterbox adds a black bar above and below the picture.

The looks that are named after Instagram filters are based on CSSgram (`licenses/cssgram-license.txt`). The sample photo is by Joselodos (`licenses/look-sample-license.txt`).

## Colours

Each colour setting displays your favourite colours and the last colours that you used. Click the plus button to choose another colour. Enable **Favorite** to save the colour. You can save up to six colours for each setting.

## Reactions

Hold a gesture for about half a second to display its emoji. The gestures can be changed in the Adjust dialog:

| Reaction | Default Gesture |
|---|---|
| Thumbs up | A thumb up. |
| Thumbs down | A thumb down. |
| Heart | The sign for *I love you*. |
| Celebrate | The victory sign. |
| Raise hand | An open palm. |
| Wave | An open hand that moves from side to side. |
| Laugh | None. |

A reaction can also be triggered by an expression, such as a smile or a wink.

To add a custom gesture, click **Teach**, form the gesture with your hand and click **Record**. Hold your hand still for two seconds. You can add up to three custom gestures.

You can also click an emoji on the React card to display it. The emoji are from Microsoft's Fluent Emoji (`licenses/fluent-emoji-license.txt`).

## Privacy Shutter

If the privacy shutter of your camera is closed, rigby displays the text *Shutter closed* instead of the picture. If the camera is disconnected, the picture is black.

## Microphone

| Setting | Description |
|---|---|
| Noise removal | Background noise is removed. |
| Echo cancellation | The sound from your speakers is removed. It adds a delay of 35 ms. |
| Voice isolation | The voices of other people are removed. It adds a delay of 55 ms. |
| Monitor | Your microphone is played on your speakers. Echo cancellation is paused. |

Voice isolation uses the first three seconds of speech to recognize your voice. If another person spoke first, restart rigby and speak first.

## Voice

The Effect menu changes your voice, such as Chipmunk, Robot or Cathedral. You can adjust the pitch of each effect.

The Preset menu adjusts the sound of the microphone:

| Preset | Description |
|---|---|
| Natural | Light compression with more warmth and clarity. |
| Podcast | Strong compression with more bass, warmth and presence. |
| Broadcast | The sound of a dynamic microphone at close range, with a low-cut filter and de-essing. |
| Studio | Moderate compression with more presence and treble. |
| Bright | Less bass with more presence and treble. |
| Warm | More bass and warmth with less treble. |
| Vintage | The sound of a ribbon microphone with saturation. |

## Disguise

Disguise converts your voice to the voice in a recording. Click the folder button to add a WAV file. The recording should contain a single speaker for 3 to 20 seconds, with little background noise or music.

The recordings are stored in `~/.local/share/rigby/voices`. You can organize them into folders. To use another directory, change **Clip folder** in Settings.

The dot on the Voice card is green when Disguise is ready, amber while it is loading and red if there is an error. The microphone is silent until Disguise is ready. Disguise adds a delay of about 0.3 seconds and uses about 3 GB of GPU memory.

## Tune

Tune corrects the pitch of your voice while you sing. It adds a delay of about 45 ms.

| Preset | Description |
|---|---|
| Natural | The notes are corrected, and your voice is not changed. |
| Hard tune | The pitch is quantized to the nearest semitone, as in pop and hip-hop. |
| Pop star | Hard tune with a second voice and a voice an octave below. |
| Breathy | A soft voice with added breath. |
| Double | A doubled vocal, like a second recording of your voice. |
| Duet | A second singer, a third above you. |
| Harmony | Two voices, a third above and a fourth below. |
| Chords | Four voices that sing the chord of the key. |
| Choir | A choir of 32 voices. |
| Opera | A wide vibrato on long notes. |
| Deep voice | Your voice an octave lower. |
| Vocoder | A synthesizer that sings your words. |
| Synth chord | A synthesizer that plays a C major chord. |
| Arpeggio | The notes of a C major chord in sequence. |
| Scale run | The notes of the C major scale in sequence. |
| Overdrive | The distortion of a tube amplifier. |
| Alien | A metallic voice. |
| Backwards | Your voice in reverse. |

To correct the pitch without a preset, enable **Correction** and choose a key and a scale. If the key is Auto, rigby detects it after about two seconds of singing. Duet, Harmony and Chords also begin after the key is detected.

If your voice is outside the range that Tune detects, close rigby and change these options in the `[tune]` table of `settings.toml`:

| Option | Description |
|---|---|
| `correction_input` | The range of your voice: `soprano`, `alto_tenor`, `low_male`, `instrument`, `bass_instrument` or `auto`. The default is `alto_tenor`. A lower range has a longer delay. |
| `correction_low_latency` | The delay is reduced, but the formants of your voice are not preserved. The default is `false`. |
| `correction_tracking_percent` | A number from 0 for a breathy voice to 100 for a clear voice. The default is 50. |
