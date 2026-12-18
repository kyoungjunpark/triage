# Hashes of the long-audio files

Each file here is the version that ran, with host names (now host A to E) and user paths replaced. In
the code, the other edits are path defaults, one import location (`span` now comes from
`lib/model_loader.py`, the same function) and two hash pins that name the released files
(`baselines/msweep_ablation.py` in `longnat_qa.py`, and `longnat_qa.py` in `fvtrunc_qa.py`). `run.sh`
also no longer mirrors results to a second host, `run.sh` and the CPU smoke test copy the released prior to
the name the harness checks (`universal_prior_<arch>_audio.npy`), and the two table scripts no longer name our paper
sources. In the documents, two operational notes of `PROTOCOL.txt` are shortened and the GPU's board
number is dropped. The data manifests are byte-identical.

| File | md5 as run | md5 here |
|---|---|---|
| `needle/run.sh` | `126f87e2a64f0c0132bd316ea5882f97` | `be2cbffce1d2c5844be0620d40c471bd` |
| `needle/PROTOCOL.txt` | `40f8d700c66de026f7b349373ee9c1ec` | `7b687a152c1c1f26d2ad5303f0ac75ab` |
| `needle/code/needle_q21.py` | `2a571118fafdcbe32bdbae09c999ea9f` | `d966ca8a4f3efd10f2f1434cb0cff059` |
| `needle/code/needle_overlap.py` | `a81b37e5d271f2ecca735eba4bbc1b3d` | `fe36ea3fd8936b04abb834a155efd318` |
| `needle/code/precheck_pool.py` | `3db00d28cb516ff087e0d1b499f303a8` | `4e10f7bb6613dd07d6a0ed8c01cdde16` |
| `needle/code/needle_meta.py` | `bca7511604c037a78e88f07f1d750f96` | `ae7d7ecbdf4571ee31731d7249f867cb` |
| `needle/code/needle_pick.py` | `f828209af70c8b1d363d121793ea9b3a` | same |
| `needle/code/needle_agg.py` | `a8342fe34a6a48750ba49590f1ca6e01` | same |
| `needle/code/precheck_variants.py` | `cc34b546713d716f44f26bcf48de3ba3` | same |
| `needle/code/pick_ops.py` | `f56856d1e7f63c9d4f402e54c372022f` | same |
| `needle/code/memcap_run.py` | `d775364e217c8005f4a0dc741dae4450` | same |
| `needle/smoke/run_smoke.sh` | `a0d22c50dca85bf6ae476c5466bec47d` | `ee2c6b7c494c14d93ad2d0ffa251a895` |
| `needle/smoke/smoke_cpu.py` | `de2f00d3411214a3aff2fe4915a00a77` | `3224e3b4e4f28a29a611e492254714a9` |
| `needle/longaudio_qa.py` | `233a88da1fd5a6f8e623d67e05af55f9` | `bde6b352dc4acbeb2b37b2d320150104` |
| `natural/longnat_build.py` | `93966fba883e4c07dab88f197b44d138` | same |
| `natural/longnat_qa.py` | `064e85102ab7c52df5649acbc66206d8` | `0015cb0d861d18c4ec3c1b7bd495d1b0` |
| `natural/longnat_table.py` | `ed3c784ecee91885f2c5eb91c22f77d8` | `c40626af6c1d7e9a8f3ac7ffb7d8ef99` |
| `natural/longnat_table_ext.py` | `4e0ffc49bc87a160bcb13c66c7e1b4ef` | `40b393e6195a34d75ef1d4f21bffccb1` |
| `natural/longnat_pair_ext.py` | `8748809bf1324e23334c6d549f756b06` | `2a8c0accb9e8b5a3b4129ebd9c4c5b85` |
| `natural/longnat_throughput.py` | `096a70fb01790ffcbe1fbdc4b5469a2d` | `2e0878d22af14c7837887a6b6735bd03` |
| `natural/longnat_throughput_table.py` | `d0d012260b798bac9adf0df8fcf0592a` | `2c503366eff3522157b74a1e88af80ed` |
| `natural/fvtrunc_qa.py` | `c8cfd1f2b9bf89e042ea814d46216cec` | `228282253f8c0e663c3ed4a5ec76fa83` |
| `natural/fvtrunc_cells.py` | `561c63eaf203b507bd1dc053dcc33bdc` | `6c55124a5e4afc575e44d5a9c697b7d1` |
| `natural/fvtrunc_compare.py` | `43cd4c5914724bf6b38629498e5fec80` | `c753fbbfc4b86e77f1f50f106ce637ed` |
| `natural/PREREG.md` | `d6323b5b2e49870e693e03ec2ddf0933` | `5221e122e8a3e83b95192fffc4d4467a` |
| `natural/PREREG_ADDENDUM6.md` | `a650f251ff493ec1a221c70f9860a70c` | `5c965d67acda196bbe65577ca4dcc74a` |
| `natural/PREREG_ADDENDUM7.md` | `549ba6ad791201540e52ed870dd247d8` | `18f56a7e4aaab53a0bf1dca99c3b8d0a` |
| `natural/PREREG_ADDENDUM10.md` | `1bc8745ec95baa539642806140cca89f` | `f14680fe155e936e844f153f50193f10` |
| `natural/data/longnat/manifest.json` | `4b7f86d0653dde2bcf88e86f593dfbe7` | same |
| `natural/data/longnat/SHA256SUMS` | `961ece9351fbc36d3ea10c01b2cf749f` | same |
| `natural/data/longnat/README.md` | `5b09a6823b4b7859c8f33bb765d78ad7` | same |
| `natural/data/longnat_ext/manifest.json` | `cbf0a3e572558b3f7c0e88f564827476` | same |
| `natural/data/longnat_ext/SHA256SUMS` | `b39db3f03bd52e4eb8fa4647d8757e36` | same |
| `natural/data/longnat_ext/README.md` | `da829ccb3f80a38eef5488196dc12d4f` | same |

`natural/PREREG.md` hashed `e32ad8849581153e13085b48f260097b` before Addendum 5 was appended;
its first 30,032 bytes still do in the as-run copy.
