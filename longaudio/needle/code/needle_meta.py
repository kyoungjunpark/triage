"""Q21 RERUN-A needle: meta.json, written once by run.sh BEFORE any result exists (CPU only; loads no weights).

Records what the coordinator's split rule asks for (the split of each file whose printed value this run replaces, and how
that was verified) plus the environment. Runs, as subprocesses, the two pre-run checks and stops the run if either fails:
  precheck_pool.py   rebuilds every printed stream's length from the audio headers with the harness's selection rules and
                     compares the printed fingerprints (tokens_full, voting forwards and tokens per item); fatal unless
                     "ALL FINGERPRINTS MATCH: True"
  needle_overlap.py  the article plan of every item this run scores and its overlap with the universal prior's fit set,
                     written to <overlap_dir>/overlap.json before any GPU result (needle_agg.py reads it)
Usage: python needle_meta.py --out <json> --gpu <G> --overlap_dir <dir> --log_dir <dir> --phase <phase>
"""
from __future__ import annotations
import os, sys, json, glob, hashlib, socket, subprocess, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def md5(f):
    return hashlib.md5(open(f, 'rb').read()).hexdigest()


def sha1(f):
    return hashlib.sha1(open(f, 'rb').read()).hexdigest()


def sha256(f):
    return hashlib.sha256(open(f, 'rb').read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', required=True)
    ap.add_argument('--overlap_dir', required=True)
    ap.add_argument('--log_dir', required=True)
    ap.add_argument('--phase', required=True)
    a = ap.parse_args()
    t0 = time.strftime('%F %T %Z')
    D = os.path.dirname(HERE)
    home = os.environ.get('AA_ROOT', os.path.dirname(os.path.dirname(D)))
    import needle_q21, needle_pick, needle_agg, precheck_pool      # top-level imports only (main() is guarded)
    import torch, transformers, numpy as np
    C = needle_q21.C
    loaded = {m.__name__: {'file': m.__file__, 'md5': md5(m.__file__)} for m in list(sys.modules.values())
              if getattr(m, '__file__', None) and m.__file__.startswith(home)}

    # ---- pre-run check 1: printed fingerprints (fatal unless all match)
    os.makedirs(a.log_dir, exist_ok=True)
    pl = os.path.join(a.log_dir, 'precheck_pool.log')
    p = subprocess.run([sys.executable, '-u', os.path.join(HERE, 'precheck_pool.py')], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    open(pl, 'w').write(p.stdout + p.stderr)
    last = [ln for ln in p.stdout.splitlines() if ln.startswith('ALL FINGERPRINTS MATCH')]
    if p.returncode != 0 or last != ['ALL FINGERPRINTS MATCH: True']:
        raise SystemExit(f'[meta] precheck_pool rc {p.returncode}, {last}: the printed streams are not reproduced; see {pl}')
    differ = [ln.strip() for ln in p.stdout.splitlines() if 'DIFFER' in ln]

    # ---- pre-run check 2: the article plan and the prior-fit overlap, fixed before any GPU result
    oj = os.path.join(a.overlap_dir, 'overlap.json')
    ol = os.path.join(a.log_dir, 'overlap.log')
    if not os.path.exists(oj):
        p = subprocess.run([sys.executable, '-u', os.path.join(HERE, 'needle_overlap.py'), '--out', a.overlap_dir],
                           capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        open(ol, 'w').write(p.stdout + p.stderr)
        if p.returncode != 0 or not os.path.exists(oj):
            raise SystemExit(f'[meta] needle_overlap rc {p.returncode}; see {ol}')
    ov = json.load(open(oj))
    n_plan = {m: sum(1 for r in ov['items'].values() if r['mode'] == m) for m in ('cal', 'long', 'multi')}
    want = {'cal': needle_q21.expected_count('cal'), 'long': needle_q21.expected_count('long'), 'multi': needle_q21.expected_count('multi')}
    if n_plan != want:
        raise SystemExit(f'[meta] the article plan has {n_plan} items, the run expects {want}')

    # ---- data
    AM, items = needle_q21.load_race(os.environ.get('AA_DATA_ROOT', os.path.join(home, 'data')), C['n_train'] + 400)
    bj = os.path.join(AM, 'race_benchmark.json')
    aud = hashlib.sha256()
    for it in items:
        aud.update(it['audio_path'].encode()); aud.update(open(os.path.join(AM, it['audio_path']), 'rb').read())
    pool = items[C['n_train']:]
    SEL = np.random.default_rng(12345).permutation(max(1, len(pool) - C['need_max_sel']))
    snap = sorted(glob.glob(os.path.join(os.environ.get('HF_HOME', ''), 'hub', 'models--Qwen--Qwen2.5-Omni-3B', 'snapshots', '*')))
    gpu = subprocess.run(['nvidia-smi', '-i', a.gpu, '--query-gpu=name,uuid,driver_version', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip()
    prior = os.environ['PRIOR']
    meta = {
        'item': 'needle: (c) Q13/F16, tab:longaudio + tab:multineedle + C1 needle paragraph with the deployed Triage', 'agent': 'RERUN-A',
        'host': socket.gethostname(), 'gpu_index': int(a.gpu), 'gpu': gpu, 'start': t0, 'written_by_phase': a.phase,
        'commands (@FRAC@ = NEED_GB/80 at run time)': {k[4:].lower(): os.environ[k] for k in sorted(os.environ) if k.startswith('CMD_')},
        'code_md5': {os.path.basename(f): md5(f) for f in sorted(glob.glob(HERE + '/*.py'))},
        'loaded_modules': loaded,
        'run_sh_md5': md5(os.path.join(D, 'run.sh')), 'protocol': os.path.join(D, 'PROTOCOL.txt'), 'protocol_md5': md5(os.path.join(D, 'PROTOCOL.txt')),
        'memcap': {'rule': 'memcap_run.py at NEED_GB/80 of the gate claim each GPU phase runs under; each phase appends its NEED_GB '
                           'and fraction to results/phases.jsonl', 'planned': {'selftest': [56, 0.70], 'cal/long/multi': [32, 0.40]},
                   'memcap_run_md5': md5(os.path.join(HERE, 'memcap_run.py'))},
        'gate': 'run.sh: selftest at NEED_GB 56, then all (cal, pick, long, multi, agg) at NEED_GB 32',
        'versions': {'torch': torch.__version__, 'transformers': transformers.__version__, 'numpy': np.__version__,
                     'python': sys.version.split()[0]},
        'model_id': os.environ['AA_M3B'], 'hf_snapshots': [os.path.basename(s) for s in snap],
        'attn_impl': 'eager load; selftest eager (in-run prior, self-test A), then sdpa (self-test B and every later mode, as the harness)',
        'prior': {'file': prior, 'sha1_expected': os.environ['PSHA1'], 'sha1': sha1(prior), 'md5': md5(prior)},
        'data': {'race_benchmark_json': bj, 'race_benchmark_sha256': sha256(bj), 'audio_dir': AM, 'n_articles': len(items),
                 'n_train (in-run prior fit)': C['n_train'], 'pool': len(pool), 'SEL_len': int(len(SEL)),
                 'audio_sha256_over_all_articles (path+bytes, load_race order)': aud.hexdigest()},
        'C': C,
        'split': {
            'rule': 'coordinator: each re-run uses the split of the file whose printed value it replaces; if a table mixes files from both '
                    'splits, report that instead of choosing',
            'tab:longaudio': 'the Aug-11 files (every tab:longaudio duration, 20-45 min, n 100 per duration and position): OLD selection '
                             '(backup/code_0818/longaudio_qa.py 233a88da: bases pool[(qi*7+13m) % (len(pool)-need)], fillers '
                             'pool[(qi*7+1+j) % len(pool)], no de-duplication), needle at .15/.5/.85, qi 0..99. The Aug-11 harness itself '
                             'is not on disk; its two differences from 233a88da (tokens_full assumed at 1500/min, a fixed 1500-token voting '
                             'window) are reproduced for the oracle and voting arms (PROTOCOL.txt section 5)',
            'tab:multineedle': 'the Aug-13 files (backup/code_0818/longaudio_qa.py 233a88da itself): OLD selection, 1200 s, k = 1,2,3,4,8, qi 0..99',
            'C1': 'the needle_v2 files (paper/repro/results/needle_v2/{cal,test}_r2-{10,25}_m{1,2,4}.json, code/longaudio_qa.py 563a9d2d): '
                  'SEL selection (default_rng(12345) permutation of len(pool) - 19), offsets 0 (cal) and 100 (held-out), n 30, needle at .5',
            'verification': 'the printed files are aggregate-only (no per-item ids), so per-item agreement cannot be checked; instead '
                            'precheck_pool.py rebuilt every printed stream from the audio headers and the selection code and compared the '
                            'printed per-file fingerprints (tokens_full; per-item voting forwards and tokens, which depend on which articles '
                            'were drawn once streams run short at >= 30 min; the SEL keep-.10/.25 voting-triage and merge counts): '
                            'ALL FINGERPRINTS MATCH: True (log below). tab:multineedle\'s check is weak: every printed stream is 30000 tokens.',
            'precheck_pool_log': pl, 'precheck_pool_log_sha1': sha1(pl), 'precheck_pool_md5': md5(os.path.join(HERE, 'precheck_pool.py')),
            'precheck_differ_lines': differ,
            'mixed_splits': 'none within a table: tab:longaudio all Aug-11 old selection, tab:multineedle all Aug-13 old selection, C1 all '
                            'needle_v2 SEL; the SEL extension of the long mode (offset 100, 30 and 45 min) is C1\'s held-out block',
            'labels': 'cal mode stores gold letters, but needle_pick.py reads only the letter logits (label-free rule); C1\'s printed rule '
                      'read labels, and its one reading here is reported only',
            'prior_fit_overlap': {'overlap_json': oj, 'overlap_json_sha1': sha1(oj), 'fit_articles': len(ov['fit_articles']),
                                  'summary': ov['summary'],
                                  'note': 'the universal prior was fit on standard_split RACE clips (FIT_N race 100); PRIMARY stays the '
                                          'printed items, the base-disjoint subset is SECONDARY (needle_agg.py)'},
        },
        'sample_ids': 'every item JSON stores its key, answer-bearing article(s), gold letter(s), article order and fillers used',
        'seeds': {'SEL': 'numpy default_rng(12345) permutation (harness)', 'bootstrap': 'numpy default_rng(0) per comparison, 10,000 resamples',
                  'model': 'deterministic forwards; no sampling'},
        'expected_counts': {'selftest': 1, **want},
        'picks': 'label-free, needle_pick.py on cal mode (paper rule, worse split, budgets .08 / .20); the 20-min picks transfer to every '
                 'long and multi duration (PROTOCOL.txt section 3)',
    }
    if meta['prior']['sha1'] != meta['prior']['sha1_expected']:
        raise SystemExit('[meta] prior sha1 differs')
    tmp = a.out + '.tmp'
    json.dump(meta, open(tmp, 'w'), indent=1)
    os.replace(tmp, a.out)
    print(f'[meta] {a.out} written: precheck all match, overlap.json sha1 {sha1(oj)[:12]} ({n_plan}), prior sha1 OK, '
          f'{len(items)} articles, pool {len(pool)}, SEL {len(SEL)}')


if __name__ == '__main__':
    main()
