#!/usr/bin/env python3
"""(C) Run Stage 1 / Stage 2 on multiple choice. Thin runner for msweep_ablation.py, unchanged.

Stage 1 cuts N -> mK on the prior alone, before the thinker runs. Stage 2 cuts mK -> K after
--L thinker layers by fusing the prior with the observed attention, via capture-replay so the
dropped tokens still shape the survivors through those first layers. The deployed arm is
`stage12`; `full`, `random`, `stage1` and `nocut` are its reference points in the same pass.

    python run_mcq.py --bench mmsu --model_id "$AA_M3B" --arch qwen2_5 --device cuda \
        --data_root "$AA_DATA_ROOT" --n_test 400 --L 2 --obs_rows text \
        --prior_npy priors/qwen2_5_omni_3b.npy \
        --ops "conservative:0.85,0.65;aggressive:0.35,0.25"

Has a real --device flag, so --device cpu works. It needs the standard split (--n_train and --n_test
400 on MMSU and DREAM; 100 and 400 on RACE) and an explicit --ops. Writes
$RESULTS_DIR/ablnamed_<arch>_<bench><out_tag>.json.

Reusing an --out_tag resumes that run from its checkpoint; the resume is announced at startup,
and --fresh recomputes everything instead.
"""
import aa_core
aa_core.run("msweep_ablation.py")
