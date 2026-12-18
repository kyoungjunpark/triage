# Sample IDs

Keys are the complete-set item keys that every result file uses: `mmsu:<row>`, `dream:<row>`,
`race:<question index>:<audio path>`, MMAU-v05 and MMAR ids, the LibriSpeech utterance id,
`en_us:<row>:<id>:<path>` for FLEURS, and the talk index for TEDLIUM. Paths are relative to this folder.

| Use | File | What it holds |
|---|---|---|
| Prior fit | `../../priors/clips/<model>.json` and `../../priors/clips/prior_fit_ids_asr.json` | the clips each prior was fitted on: MMSU loader positions 0-399, DREAM rows 0-399 and, on RACE, the first 100 questions (benchmark order) from the first 100 articles in sorted order. The two Qwen priors were also fitted on LibriSpeech test-clean rows 0-399 (`prior_fit_ids_asr.json`). No prior saw FLEURS or TEDLIUM. |
| Ablation samples | `grid_ids_mcq.json`, `grid_ids_asr.json` | the fixed samples of the design studies, on which the method was selected |
| Calibration | `calibration_ids.json` | the draws behind every operating point (App. F.1) |
| Evaluation | `eval_ids.json` | every item of each complete test split |
| Independent of every choice | `independent_ids.json`, `indep_counts.json` | the items that no prior fit, calibration run or ablation sample used (App. F.1) |

## Prior fit

The fitter (`cross_type_universal`) pools every `--types` entry into the saved prior. The Qwen priors used race, mmsu,
dream and librispeech (FIT_N 400 = the first 400 rows of test-clean, the complete-set loader positions 0-399), and the
Voxtral and Phi-4 priors race, mmsu and dream. Refits with these clips, compared with the released priors:

| Prior (release sha1) | three types (race, mmsu, dream) | four types (+ librispeech) | Verdict |
|---|---|---|---|
| Qwen 3B (cb521736) | not run | byte-identical | four types |
| Qwen 30B (9585f0e8) | corr .977, max diff .366 | corr .9995, max diff .052 | four types (not byte-identical; platform numerics, unpinned) |
| Voxtral (3d827b3b) | byte-identical | corr .968 | three types |
| Phi-4 (33097da8) | byte-identical | corr .976 | three types |

## Ablation samples

- Multiple choice: the same 400 items per benchmark for all four models (`standard_split`).
- Transcription: 300 clips per benchmark (loader positions: test-clean 82-518, FLEURS 43-356); Qwen 30B uses the
  first 100.
- TEDLIUM: talks 4-10 (60-s windows 60-151) for every model. The complete set has 11 talks (0-10).

## Calibration draws

`calibration_ids.json` holds, for each benchmark, the calibration (`cal`) and held-out (`test`) items:

- `multiple_choice`: 100 + 100 items per benchmark, one draw for all four models.
- `transcription.voxtral_phi4`: the LibriSpeech, FLEURS and TEDLIUM draws of the Voxtral and Phi-4 grids (TEDLIUM
  windows as [talk, window] pairs).
- `transcription.qwen2_5`, `transcription.qwen3`: the LibriSpeech and FLEURS clips of the Qwen transcription grids
  (`../../calibration/grids_qwen_asr/`), matched by reference sentence. On FLEURS several speakers read each
  sentence, so a list also holds every clip that repeats a calibration sentence and is longer than the grid's
  draw (50 + 50 clips, 25 + 25 on Qwen 30B). The Qwen TEDLIUM grids record their draw settings in their own files.

## TEDLIUM test talks (index: speaker id)

0 AimeeMullins, 1 BillGates, 2 DanBarber, 3 DanBarber_2010_S103, 4 DanielKahneman, 5 EricMead_2009P_EricMead,
6 GaryFlake, 7 JamesCameron, 8 JaneMcGonigal, 9 MichaelSpecter, 10 RobertGupta.

## Evaluation (complete sets; identical key sets for every model)

MMSU 5,000, DREAM 1,913, RACE 820, MMAU-v05 1,000, MMAR 1,000 (997 scoreable), test-clean 2,620, test-other 2,939, FLEURS 647, TEDLIUM 11 talks.

## Independent of every choice

- MMAU-v05 and MMAR: no fit, selection or calibration touched them.
- test-other: no prior fit or calibration touched it, but it was among the complete test sets on which both stages
  were chosen for transcription.
- `independent_ids.json`: the complete set minus every prior-fit clip (on test-clean also the Qwen priors' 400 clips,
  for every model), every calibration draw and the ablation samples. Transcription also drops every clip that
  repeats one of their sentences. One item set serves all four models: MMSU 3,967, DREAM 1,041, RACE 40 (too small
  to read on its own), test-clean 2,139 and FLEURS 148. It also leaves out the items of calibration runs that set no
  reported point, so it is slightly smaller than the complement of the lists here.
