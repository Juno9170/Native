# Demo clips: Mandarin-accent rating

Real recordings of Mandarin-speaking English learners from the **SpeechOcean762
test set**. These speakers were never seen in training. Each clip has an
expert pronunciation score (0–10). The "model" column is what the app's model
gave the same clip offline. The two "noisy" values are the model's scores on
the clip with added noise and mic distortion, which is roughly what playing it
through a speaker into a laptop mic does.

For each clip, type the **exact sentence** into the app, press record, and
play the clip.

| # | File | Type this sentence | Expert | Model | Noisy | Tier |
|---|------|--------------------|-------:|------:|------:|------|
| 1 | `clips/1-strong-expert4.0-096010002.wav` | He put down his stern and looked again. | 4.0 | 3.6 | 3.8 / 3.4 | strong accent |
| 2 | `clips/2-strong-expert5.0-007360006.wav` | He's just being himself and that's all we need | 5.0 | 4.7 | 4.6 / 7.2 | strong accent (unstable when played aloud — see below) |
| 3 | `clips/3-moderate-expert8.0-054280062.wav` | But at present there are things which must be done | 8.0 | 8.4 | 8.4 / 8.4 | moderate |
| 4 | `clips/4-nearnative-expert10.0-014200087.wav` | The defendants also would have to sign the statement | 10.0 | 10.0 | 10.0 / 9.9 | near-native |

Backups, in case one misbehaves live:

| File | Type this sentence | Expert | Model | Noisy |
|------|--------------------|-------:|------:|------:|
| `clips/backup/strong-expert5.0-096400008.wav` | Death should be veiled, the grave should have its reserve. | 5.0 | 4.0 | 4.0 / 4.4 |
| `clips/backup/moderate-expert8.0-024410110.wav` | He would reach back and get a little something extra | 8.0 | 8.0 | 8.0 / 7.9 |
| `clips/backup/nearnative-expert10.0-029170309.wav` | He had never had an attendant for his own person | 10.0 | 10.0 | 10.0 / 10.0 |

## Suggested flow

1. A group member reads one of the sentences live. This is the native baseline
   and should score around 9.5 or higher.
2. Play clips 1 → 3 → 4 and show the expert score next to the app's score.
3. Point out clip 4: the speaker is a Mandarin speaker who still rates
   near-native. The model judges pronunciation, not who is speaking.

## How the clips were picked (be upfront about this)

They were picked, not random. The model is within about 0.6 points of the
expert on the clean clip. Clip 1 stayed in the strong tier across 10 simulated
playback conditions (3.4–4.3). Clip 2 did not (5.5–7.7, often "moderate"), so
prefer clip 1 or the backup strong clip when playing audio aloud. Across
all 2,500 held-out learner sentences, the model's agreement with the experts is
Pearson 0.60 per sentence (about ±1 point on average) and 0.85 for longer
passages. See `IMPLEMENTATION_AND_TRAINING.md`.

## Rehearse first

The model numbers above come from the clip files themselves. Playing a clip
through a speaker into a mic adds room noise and echo. The model was trained
on noisy and laptop-mic versions of every clip, but **run through all four in
the actual room with the actual laptop** before the demo. Keep the speaker
close to the mic at moderate volume.

## Attribution

Audio and expert scores: *speechocean762: An Open-Source Non-native English
Speech Corpus for Pronunciation Assessment* (Zhang et al., Interspeech 2021),
distributed via OpenSLR (SLR101). OpenSLR lists it as CC BY 4.0; check this
before redistributing the clips.
