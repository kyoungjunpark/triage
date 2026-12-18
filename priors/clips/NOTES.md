# Notes on the fit-clip lists

The four JSON files list the clips each prior was fitted on.

- **Qwen 3B (`qwen2_5_omni_3b.json`) and Qwen 30B (`qwen3_omni_30b.json`).** The fit also used LibriSpeech
  test-clean rows 0-399 (loader order), which these two files omit. Their IDs are in `prior_fit_ids_asr.json`.
  A refit on all four types reproduces the 3B prior byte for byte and the 30B prior to correlation .9995.
- **Voxtral (`voxtral_mini_3b.json`) and Phi-4 (`phi4_multimodal.json`).** The fit used exactly the three types
  listed: MMSU, DREAM and RACE. A three-type refit reproduces each prior byte for byte.
- **RACE.** The fit set is the first 100 questions, in benchmark order, whose article is among the first 100
  articles in sorted order; these questions come from 32 articles. The files' "race 100 articles" names those
  100 reserved articles. The ablation samples drew their questions from the other articles, and the
  independent subset leaves out every question on the 100 reserved articles.
