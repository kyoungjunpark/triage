# LongNat-ext: 45-60 minute continuation add-on to LongNat

Status: separate add-on to LongNat 1.0 (final). It is not part of the main set, and the main set does not depend on it.
Base set: the LongNat manifest with SHA-256 `10f41703b5d179989ed79f4b60fcdd2d0b34843cb463b250b6051e474de30bf6`.

LongNat-ext holds longer versions of 27 LongNat recordings, so that 45-60 minute audio can be
measured. It adds no stories and no questions:

- **Same stories, same questions, same reader.** Each item is a LongNat story whose LibriVox narration goes on
  after the point where the QuALITY article ends. LongNat cuts the audio there; LongNat-ext does not. The audio
  continues with the same reader's narration of the rest of the story, up to the story's end or, for longer
  stories, up to the last sentence boundary before 60:00.
- **The questions cover only the article part.** Every question was written against the QuALITY article, and
  the article ends at `article_end_s`. The rest of the audio (`continuation_s` seconds) is continuation
  narration that no question asks about. A question about "the end of the story" means the end of the article.
- **The first part is the LongNat recording.** The first `main_set_duration_s` seconds are sample-for-sample
  identical to the LongNat audio of the same story, apart from LongNat's 30 ms fade-out at its cut.
- Nothing was time-stretched, and no two stories were joined.

In numbers:

- 27 recordings, 25.6 hours; duration min / median / max =
  45.6 / 59.9 / 60.0 min
- continuation after the article's last word: min / median / max =
  11.9 / 23.8 / 32.1 min
- 482 questions (261 with QuALITY's `difficult` flag), identical to the
  LongNat questions for these stories (same `qid`s)
- 10 recordings end where the story ends; 17 are
  trimmed at the last sentence boundary before 60:00

It is an **evaluation-only** set: no model is trained or tuned on it.

## Files

- `manifest.json`: one record per recording, plus summary statistics and the selection funnel.
- `audio/<story_id>.flac`: 16 kHz, mono, 16-bit FLAC.
- `text/<story_id>.txt`: the QuALITY article text (the same file as in LongNat). It covers only the article
  part of the audio.
- `SHA256SUMS`: checksums of every file above (`sha256sum -c SHA256SUMS`).

The fields are LongNat's, with these changes:

- `article_end_s`: where the article's last word ends. The questions cover the audio up to here.
- `main_set_duration_s`: length of the LongNat recording.
- `continuation_s`: audio after `article_end_s`.
- `narration_end_s`: end of the last narrated word.
- `end_rule`: `story_end` or `sentence_boundary_before_60min` (see step 3 below).
- `sections`: archive.org source files and their start offsets, now including the continuation's files.
- `story_end_s` and `cut_at_article_end` are dropped.
- `verification` adds:
  - `continuation_transcribed_s`: the span that was transcribed.
  - `librivox_lines_in_continuation`: every spoken LibriVox line found in it, with its time and place
    (`section_start`, `section_end`, `chapter_boundary` or `story_end`). The same list records every stretch of
    8 s or more without transcribed words (`gap_at_section_boundary` or `gap_inside_file`), because Whisper often
    leaves the spoken LibriVox disclaimer out of its transcript.
    The 2 stretches inside a file (61097, 62139) were transcribed again on their own; each is the same story's narration, which Whisper had skipped.
  - `end_text_heard` and `removed_after_end_text`: the words heard just before the end, and the words removed
    after it.
  - `end_energy_check`: the loudness check on the cut (`ok` or `moved`).

## How it was built

1. **Candidates.** The LongNat stories cut at the article end (41 of
   90), whose full LibriVox narration runs on after the article.
2. **Same reader.** The continuation uses the same LibriVox recording. A story is skipped if any file needed
   for the continuation is read by someone who does not already read in the LongNat recording.
3. **End.** The whole continuation, from the article's last word to 60:00 (or to the end of the story's last
   file), is transcribed with Whisper (small.en, on CPU), and every spoken LibriVox line in it is located.
   - Lines where one of the story's own section files ends or the next one begins (the closings and headers
     between parts of the same story) stay in the audio, as they do in LongNat's multi-section recordings.
   - A closing line anywhere else, or at the end of the story's last file, is the end of the story. The audio
     ends in the pause after the story's last word, before the closing line (`end_rule: story_end`,
     `epilogue_s` = 0). When the transcript stops before the end of the story's last file, that last stretch is
     transcribed again on its own, and it must open with a closing line (1 recording).
   - If the story goes on past 60:00, the audio ends in the pause after the last sentence that ends before
     60:00: a word ending in ".", "!" or "?" and followed by a word that opens a new sentence
     (`end_rule: sentence_boundary_before_60min`). The cut is never inside spoken LibriVox lines.
   - The loudness check used for LongNat's cuts then confirms that each cut lies in a pause
     (1 cut was moved back into the pause before the next utterance). The audio ends
     0.15-0.80 s after the last word, with a 30 ms fade-out.
4. **Selection.** Recordings shorter than 45 minutes after step 3 are skipped, as are stories whose QuALITY
   article already reaches the story's end (the narration after the article is a different story) and stories
   whose end could not be placed in a clear pause.
5. **Check.** The sections are decoded exactly as for LongNat, and the first part of each recording is
   compared with the LongNat audio sample by sample.

Skipped stories by reason:

| reason | stories |
|---|---|
| the QuALITY article already reaches the story's end | 2 |
| full narration shorter than 45 min | 11 |
| continuation read by another reader | 1 |

## Provenance and licenses

As for LongNat: questions and article texts from QuALITY v1.0.1 (CC BY 4.0; please cite Pang et al., 2022,
NAACL), audio from public-domain LibriVox recordings, downloaded from the Internet Archive items that LibriVox
links to and checked against the archive.org MD5 of each file. The edits made here (resampling, concatenating
sections, cutting) add no restrictions.

## Caveats

- **Everything in the LongNat caveats applies**: read speech, questions written for readers of the text,
  possible text-only answerability, approximate boundaries, skipped front matter.
- **The continuation is story text the questions never saw.** Later events can resolve or change what the
  article leaves open. Gold answers refer to the article; a model that uses the whole recording may prefer an
  answer that fits later events.
- **Not like-for-like with LongNat accuracy.** The same questions sit in longer audio, with more unrelated
  material after the relevant part. Compare with LongNat on the same stories, not across different stories.
- **Selection.** Only stories longer than their QuALITY article qualify, so this is a subset of LongNat, not a
  sample of it.
- **Approximate end.** `narration_end_s` comes from Whisper word timestamps and is accurate to about a second.
  Every cut lies in a pause, checked on the audio's loudness.
