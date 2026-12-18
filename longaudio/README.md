# Long audio (App. C.5 and C.6)

Two studies test Triage on audio longer than the context window holds.

- **Needle in a haystack** (`needle/`, App. C.5). RACE articles are concatenated into 20 to 45 minutes of audio,
  and the question asks about one of them. Qwen2.5-Omni-3B.
- **Natural recordings** (`natural/`, App. C.6). QuALITY stories read by LibriVox volunteers: 90 recordings of 20
  to 43 minutes, and a continuation set of 27 that runs to 45.6 to 60 minutes. Qwen2.5-Omni-3B and
  Qwen3-Omni-30B-A3B.

Each study fixed its protocol before it ran: `needle/PROTOCOL.txt`, and `natural/PREREG.md` with the addenda
behind the printed rows (6, 7 and 10). The scripts import the shared modules from `lib/`, `baselines/` and
`analysis/`, and every function they call there runs the same code as in our runs (for `load_thinker`, its
Qwen branches). Every file here is the version that ran, with host names, user paths, path defaults and a
few operational notes replaced, and two hash pins now name the released files. `HASHES.md` lists every
change and both md5s of each file.

| Result | Code |
|---|---|
| Tabs. C.6 and C.7; App. F's needle calibration | `needle/run.sh` (the scripts are in `needle/code/`) |
| The 80-minute paragraph of App. C.5 | `needle/longaudio_qa.py`, the August harness |
| The recordings | `natural/longnat_build.py`; the manifests that ran are in `natural/data/` |
| Tabs. C.8 and C.9 | `natural/longnat_qa.py --mode acc`, then `longnat_table.py`, `longnat_table_ext.py` and `longnat_pair_ext.py` |
| Tab. C.8b, `fastv` given the part that fits | `natural/fvtrunc_qa.py`, then `fvtrunc_cells.py` and `fvtrunc_compare.py` |
| Tab. C.10 | `natural/longnat_qa.py --mode time`, then `longnat_table.py` |
| Batched serving (App. C.6) | `natural/longnat_throughput.py`, then `longnat_throughput_table.py` |

Run everything from the repository root after `. core/env.sh`, on one A100 80GB.

## Needle in a haystack

The RACE audio is the AudioMarathon-RACE copy of the main data table
(`$AA_DATA_ROOT/audiomarathon/race_audio/`).

```bash
bash longaudio/needle/run.sh check 0      # CPU only: rebuilds every stream and checks it against the printed runs
bash longaudio/needle/run.sh selftest 0   # GPU 0
bash longaudio/needle/run.sh all 0        # calibration, label-free picks, 1,860 long and 500 multi-needle items, agg.txt
```

`run.sh` writes to `$RESULTS_DIR/needle/` (or `$NEEDLE_OUT`). Its `results/agg.txt` holds the numbers of Tabs. C.6
and C.7 and of App. F's needle calibration. `needle/smoke/run_smoke.sh` runs every code path on the CPU with
8-second articles.

The 80-minute runs used the August harness, which fits its own prior on 40 RACE clips. Each run takes one
needle position (0.15, 0.5 or 0.85) and keeps 25% (4×) or 15% (6.7×) of the tokens:

```bash
python longaudio/needle/longaudio_qa.py --model_id "$AA_M3B" --durations 4800 --n_items 100 --needle_pos 0.15 \
  --keep 0.25 --out "$RESULTS_DIR/longaudio_qa_pos15_80m_n100.json"
```

## Natural recordings

**The recordings.** `longnat_build.py` matches QuALITY v1.0.1 articles to LibriVox narrations, checks each
narration against its text with faster-whisper on the CPU, and cuts it where the article ends. It needs
`faster-whisper`, `rapidfuzz`, `imageio-ffmpeg` and `requests` (see `requirements.txt`) and caches every
download under `$LONGNAT_WORK` (default `/tmp/longnat_build`).

```bash
for s in articles catalog details match verify recut; do python longaudio/natural/longnat_build.py $s; done
python longaudio/natural/longnat_build.py build --final
python longaudio/natural/longnat_build.py push --to "$AA_DATA_ROOT/longnat" && touch "$AA_DATA_ROOT/longnat/FULL_READY"
python longaudio/natural/longnat_build.py ext     # the continuation set
python longaudio/natural/longnat_build.py push --outdir "${LONGNAT_WORK:-/tmp/longnat_build}/out/longnat_ext" \
  --to "$AA_DATA_ROOT/longnat_ext" && touch "$AA_DATA_ROOT/longnat_ext/EXT_READY"
```

`natural/data/` holds both manifests as they ran, with their `SHA256SUMS` and data cards. LibriVox and the
Internet Archive change over time, so compare your `manifest.json` with ours before comparing results.

**Accuracy and latency.** Qwen 30B answers a fixed half of the questions (`--q_subset even`), and Qwen 3B answers
all of them.

```bash
# the harness takes a prior only under the name it ran with, universal_prior_<arch>_audio.npy (and checks its sha1)
P="$RESULTS_DIR/longnat/priors"; mkdir -p "$P"
cp priors/qwen2_5_omni_3b.npy "$P/universal_prior_qwen2_5_audio.npy"; cp priors/qwen3_omni_30b.npy "$P/universal_prior_qwen3_audio.npy"
Q3="--arch qwen2_5 --prior_npy $P/universal_prior_qwen2_5_audio.npy"; Q30="--arch qwen3 --prior_npy $P/universal_prior_qwen3_audio.npy"
python longaudio/natural/longnat_qa.py --mode acc $Q30 --tag main --arms full,trunc,noaudio --q_subset even
python longaudio/natural/longnat_qa.py --mode acc $Q30 --tag arms --q_subset even \
  --arms vote,fastv,fastv8,pool,vad,random,dart,s1,s1cov,s2
python longaudio/natural/longnat_qa.py --mode acc $Q3 --tag main --q_subset all
python longaudio/natural/fvtrunc_qa.py --mode acc $Q3 --tag fvtrunc --arms fastv --points cons,aggr --q_subset all \
  --batch_tokens 0 --out_root "$RESULTS_DIR/fvtrunc/longnat"
# Tab. C.10: one question per story at batch 1, on a GPU that runs nothing else
python longaudio/natural/longnat_qa.py --mode time $Q30 --tag main --q_subset time1
python longaudio/natural/longnat_qa.py --mode time $Q3 --tag main --q_subset time1
```

The continuation set runs the same `longnat_qa.py` commands with `--data_root "$AA_DATA_ROOT/longnat_ext"` and
`--out_root "$RESULTS_DIR/longnat_ext"`.

**Tables** (CPU only):

```bash
for d in longnat longnat_ext; do
  echo even > "$RESULTS_DIR/$d/Q30_SUBSET"; echo time1 > "$RESULTS_DIR/$d/T30_SUBSET"; echo time1 > "$RESULTS_DIR/$d/T3_SUBSET"
done
python longaudio/natural/longnat_table.py        # $RESULTS_DIR/longnat/TABLE.md: Tabs. C.8 and C.10
python longaudio/natural/longnat_table_ext.py    # $RESULTS_DIR/longnat_ext/TABLE.md: Tab. C.9
python longaudio/natural/longnat_pair_ext.py --ext_root "$RESULTS_DIR/longnat_ext" --ext_data "$AA_DATA_ROOT/longnat_ext" \
  --main_root "$RESULTS_DIR/longnat" --main_data "$AA_DATA_ROOT/longnat" --out "$RESULTS_DIR/longnat_ext"
# the fastv row of Tab. C.8b reads the manifest from $RESULTS_DIR/longnat/data_mirror
ln -s "$AA_DATA_ROOT/longnat" "$RESULTS_DIR/longnat/data_mirror"
python longaudio/natural/fvtrunc_cells.py; python longaudio/natural/fvtrunc_compare.py
```

**Batched serving** (Qwen 30B; the script loads the prior copied to `$RESULTS_DIR/longnat/priors/` above):

```bash
python longaudio/natural/longnat_throughput.py --arch qwen3 --tag exactenc --stages sanity,t1,t3 \
  --arms full,s2prec@cons,s2prec@aggr,s1@aggr,dart@aggr --Bs 1,2,4,8,16 --win_per_call 1 --fe_dev cpu
python longaudio/natural/longnat_throughput.py --arch qwen3 --tag ext --stride 1 --data_root "$AA_DATA_ROOT/longnat_ext" \
  --stages sanity,t1enc,t1,t3,maxb --arms noaudio,full,s2prec@cons,s2prec@aggr --Bs 1,2,4,8 --win_per_call 1 --fe_dev cpu
python longaudio/natural/longnat_throughput_table.py --tag exactenc     # and --tag ext
```

## Names in the code

The scripts and protocols keep the names we used while running them.

- `RERUN-A`, `Q13`, `Q21`, `F16` and "item (c)" are our labels for these runs and mean nothing else.
- `tab:longaudio` and `tab:multineedle` are Tabs. C.6 and C.7, and "C1's needle paragraph" is App. F's needle
  calibration. Other appendix letters and table labels in comments follow the paper draft of their date.
- `code0818` (also `backup/code_0818`) is our August 2026 code snapshot that both studies ran against. The
  functions they call from it are in `lib/`, `baselines/` and `analysis/`.
- `paper_finding/tex`, `paper/repro/...`, `s7gate_q21.sh` and `q21/...` are our paper sources, an older results
  folder and our GPU-sharing gate. None of them is included or needed.
- "The printed files" are the result files behind the tables of the paper's submitted version.
