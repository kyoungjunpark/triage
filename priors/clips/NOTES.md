# Notes on the fit-clip lists

The four JSON files list the clips each prior was fitted on.

- **Qwen 3B (`qwen2_5_omni_3b.json`) and Qwen 30B (`qwen3_omni_30b.json`).** The fit also used LibriSpeech
  test-clean rows 0-399 (loader order), which these two files omit. Their IDs are in `prior_fit_ids_asr.json`.
- **Voxtral (`voxtral_mini_3b.json`) and Phi-4 (`phi4_multimodal.json`).** The fit used exactly the three types
  listed: MMSU, DREAM and RACE.
- **RACE.** The fit set is the first 100 questions, in benchmark order, whose article is among the first 100
  articles in sorted order; these questions come from 32 articles. The field `race 100 articles` lists those 100 articles.

`../../experiments/sample_ids/README.md` compares refits on these clips with the released priors.
