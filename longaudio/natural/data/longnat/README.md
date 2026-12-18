# LongNat: natural long-form narrated audio with human-written multiple-choice questions

Status: Final. The question set is frozen; later changes go in an addendum file.

LongNat pairs **natural, human-narrated long audio** (20.0 to 43.1 minutes per recording) with **human-written
4-option multiple-choice questions**. Each item is a public-domain LibriVox volunteer narration of a Project
Gutenberg short story that appears in QuALITY v1.0.1 (train and dev splits), together with that article's
QuALITY questions.

- 90 recordings, 46.9 hours in total; duration min / median / max =
  20.0 / 31.5 / 43.1 min
- 1590 questions, of which 846 carry QuALITY's `difficult` flag
- 50 distinct readers; 88 of 90 recordings are read by a single person

It is an **evaluation-only** set: no model is trained or tuned on it.

## Files

- `manifest.json`: one record per recording (fields below), plus summary statistics and the coverage funnel.
- `audio/<story_id>.flac`: 16 kHz, mono, 16-bit FLAC.
- `text/<story_id>.txt`: the QuALITY article text the questions were written against (for transcript-only or
  text-only baselines).
- `SHA256SUMS`: checksums of every file above (`sha256sum -c SHA256SUMS`).

Main per-recording fields: `story_id` (= QuALITY `article_id`), `title`, `author`, `split` (QuALITY split),
`librivox_url`, `librivox_project_id`, `archive_org_identifier`, `archive_org_url`, `reader`, `duration_s`,
`word_count` (story words as narrated; `article_word_count` counts the QuALITY text including transcriber's
notes), `audio_path` (relative), `preamble_s`, `epilogue_s`, `story_end_s`, `cut_at_article_end`, `sections`
(archive.org source files and their start offsets in the audio), `verification`, and `questions`: a list of
`{qid, question, options[4], answer_idx (0-3), hard}`.

## Provenance

- **Text and questions.** QuALITY v1.0.1, `htmlstripped` train and dev files from the official repository
  (github.com/nyu-mll/quality). Only articles whose source is Project Gutenberg are used. Articles appear once
  per question writer; they are deduplicated by `article_id` and their questions merged by
  `question_unique_id`. `answer_idx` = `gold_label` - 1; `hard` = `difficult`. The test split has no public
  answers and is not used.
- **Audio.** LibriVox (librivox.org) recordings, downloaded from the Internet Archive items that LibriVox links
  to, and checked against the archive.org MD5 of each file. The manifest records the LibriVox project, the
  archive.org identifier and file names, and the reader(s) for every recording.

## Licenses

- QuALITY questions and article texts: CC BY 4.0 (Pang et al., 2022, "QuALITY: Question Answering with Long
  Input Texts, Yes!", NAACL). Please cite QuALITY when using LongNat.
- LibriVox recordings: public domain (LibriVox releases all its recordings into the public domain).
- Story texts: Project Gutenberg editions of stories whose U.S. copyright was not renewed.
- The edits made here (resampling, concatenating sections, cutting at the article end) add no restrictions.

## How it was built

1. **Matching.** Every QuALITY Gutenberg article was matched by normalized title against the full LibriVox
   catalog, both whole projects and individual sections inside collections (e.g. "Short Science Fiction
   Collection" volumes). A candidate also needs author evidence: LibriVox project author, the author's name in
   the archive.org file name or metadata, or the same Gutenberg ebook id.
2. **Verification** (every check must pass; failures are logged with a reason):
   - *Speech check at the start.* Whisper (small.en, on CPU) transcribes the 60 s after the spoken LibriVox
     preamble; at least 70% of its content words must occur in a window of the article, and that window must lie
     in the first 20% of the article (the narration must not start part-way into the story).
   - *End check.* The article's final 30 content words must be found in order (longest common subsequence of
     at least 15, ending on one of the last three words; words compared with a small tolerance for Whisper's
     spelling of names) in the recording's last 50 s. A match is discarded when the words heard right after
     it go on to speak the article's closing passage, which means it was an earlier occurrence of the same
     words and the real ending is still to come. If the ending is not in the last 50 s, the recording runs
     past the article: many QuALITY articles stop before the story does (the longest article here has about
     6,100 words), so a complete narration continues after the article's last line. In that case the article's
     final sentence is located in the full recording with the same test, and the audio is cut right after it
     (`cut_at_article_end: true`), so the audio covers exactly the text the question writers read. A second
     pass transcribes the 130 s around each cut again and re-places it, taking the earliest of equally good
     matches (the narration after a truncated article can repeat a name from its last line) and carrying the end
     over the article's last words when the reader pauses before them. A check on the audio's loudness then moves
     any cut that falls inside speech back into the pause before it (Whisper can stretch a final word over the
     silence that follows it, which puts the cut at the start of the next utterance).
   - *Speaking rate.* Story words divided by narration time (from the end of the preamble to the story's last
     word) must lie between 120 and 190 words per minute.
   - *Later sections.* For multi-section recordings, the 30 s after each later section's own spoken header
     must reach at least 60% content-word overlap with the article.
3. **Assembly.** Sections are decoded, resampled to 16 kHz mono and concatenated in order. The spoken LibriVox
   preamble is kept; `preamble_s` is where the story itself (title, byline or first line) begins. Closing lines
   ("End of ...", reader credits) are kept when the recording ends with the story; `epilogue_s` is the audio
   after the story's last word. Recordings cut at the article end have `epilogue_s` = 0 and end 0.15-0.8 s after
   the last word, with a 30 ms fade-out.
4. **Selection.** Recordings whose final length is between 20 and 60 minutes are kept. When several
   narrations passed, the first one in this order was used: author evidence, plausible length for the
   article, single reader over group, standalone recording over collection section.

Whisper usually omits the spoken LibriVox disclaimer from its transcript, so `preamble_s` is found by matching
the article's opening words (after any disclaimer words that were transcribed). When a spoken title announcement
is followed by a silence of 5 s or more in the transcript, which is where the untranscribed disclaimer was read,
the story is taken to start after that silence. Treat `preamble_s` as accurate to a few seconds: it may fall
before or after the reader's own reading of the title.

## Coverage

| step | articles |
|---|---|
| QuALITY v1.0.1 train+dev, unique articles | 265 |
| ... of which from Project Gutenberg | 204 |
| ... with at least one LibriVox candidate (title + author) | 112 |
| ... with a candidate that passed verification | 102 |
| ... and 20-60 min long | 90 |

Verified but outside 20-60 min: 12 shorter, 0 longer.

Candidate rejections by reason (one article can have several candidates):

| reason | candidates |
|---|---|
| author mismatch | 14 |
| wpm out of range | 4 |

## Duration bins

| bin | recordings | questions |
|---|---|---|
| 20-30 min | 34 | 604 |
| 30-45 min | 56 | 986 |
| 45-60 min | 0 | 0 |

The longest recording is 43.1 min. The 45-60 min bin is empty: the audio stops where the QuALITY article stops (at most about 6,100 words), and at these readers' speaking rates no article takes that long to read.

## Caveats

- **Read speech.** The audio is literary text read aloud by volunteers, not spontaneous or conversational
  speech. The 2 recordings with more than one reader change reader between sections; none is a dramatic (multi-voice) reading.
- **Questions were written for readers of the text.** QuALITY writers saw the article, not the audio. A few
  questions mention the text's form, and names or spellings can be hard to resolve by ear.
- **Text-only answerability.** QuALITY questions are designed to require understanding of the whole article,
  but some may be answerable from world knowledge or from the options alone; measure a no-audio baseline.
- **Truncated stories.** For recordings with `cut_at_article_end: true` the audio ends where the QuALITY article
  ends, which is often mid-story; `source_recording_duration_s` gives the length of the full narration.
- **Spoken boilerplate.** Recordings keep LibriVox's spoken preamble, section headers inside multi-section
  recordings, and (when not cut) closing credits.
- **Approximate boundaries.** `preamble_s`, `epilogue_s` and `story_end_s` come from Whisper word timestamps and
  are approximate (a few seconds for `preamble_s`, about a second for the others). Every cut lies in a pause,
  checked on the audio's loudness.
- **Front matter.** Some readers skip an article's editorial blurb, illustration credits or introduction.
  `verification.opening_words_not_narrated` estimates how many article words come before the first narrated
  words (0 when the narration starts with the article's first lines).
