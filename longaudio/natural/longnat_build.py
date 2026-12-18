#!/usr/bin/env python3
"""Build LongNat: natural long-form narrated audio (20-60 min) with human-written MCQs.

QuALITY v1.0.1 (train+dev, Gutenberg articles only) x LibriVox narrations of the same texts.

Stages (run in order; every network response is cached under WORK, so re-runs are cheap):
  articles   dedupe QuALITY Gutenberg articles by article_id, merge their questions
  catalog    LibriVox catalog, all projects, minimal fields
  details    LibriVox extended records (sections) for collections + author/title/Gutenberg-id hits
  match      title+author matching at project and section level -> candidates.json
  verify     archive.org metadata, WPM gate, download, whisper preamble/epilogue + spot check
  recut      second pass over the article-end cuts (earliest equal match, final words after a pause)
  build      16 kHz mono FLAC, manifest.json, README.md (20-60 min recordings only)
  push       rsync to the delivery locations and verify sha256 there (--outdir picks the ext build)
  ext        LongNat-ext add-on: cut stories continued past the article end to 45-60 min (after the main set)

Run inside the throwaway venv:  /tmp/longnat_build/venv/bin/python longnat_build.py <stage>
Nothing here is ever trained on; QuALITY questions are used for evaluation only.
"""
import argparse
import collections
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.parse
from pathlib import Path

WORK = Path(os.environ.get('LONGNAT_WORK', '/tmp/longnat_build'))
QDIR = WORK / 'quality'
LVDIR = WORK / 'lv'
IADIR = WORK / 'ia'
RAWDIR = WORK / 'raw'
TMPDIR = WORK / 'tmp'
OUTDIR = WORK / 'out' / 'longnat'
LOGDIR = WORK / 'logs'
for _d in (QDIR, LVDIR, IADIR, RAWDIR, TMPDIR, OUTDIR, LOGDIR):
    _d.mkdir(parents=True, exist_ok=True)

UA = 'longnat-build/1.0 (academic evaluation-set assembly; sequential low-rate requests)'
SPLITS = ('train', 'dev')
MIN_S, MAX_S = 20 * 60, 60 * 60           # kept duration range
WPM_LO, WPM_HI = 120.0, 190.0             # words/min implied by narration time
SPOT_WIN_S = 60.0                         # whisper spot-check window after the preamble
SPOT_MIN_OVERLAP = 0.70                   # content-word overlap threshold
SPOT_MAX_POS = 0.20                       # spot window must match the first 20% of the article (no missing opening)
SEC_WIN_S, SEC_MIN_OVERLAP = 30.0, 0.60   # lighter check at the start of each later section


def log(*a):
    msg = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOGDIR / 'build.log', 'a') as f:
        f.write(msg + '\n')


def jdump(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def jload(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- HTTP
_last_hit = {}


def http_get(url, *, min_interval=1.0, timeout=120, tries=7, dest=None, allow_404=True):
    """Polite GET with per-host spacing and exponential backoff.

    Returns bytes (or the dest Path when dest is given); None on 404 when allow_404.
    """
    import requests
    host = urllib.parse.urlparse(url).netloc
    err = None
    for k in range(tries):
        wait = min_interval - (time.time() - _last_hit.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        _last_hit[host] = time.time()
        try:
            r = requests.get(url, headers={'User-Agent': UA}, timeout=timeout, stream=dest is not None)
            if r.status_code == 404 and allow_404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f'HTTP {r.status_code}')
            r.raise_for_status()
            if dest is None:
                return r.content
            dest = Path(dest)
            part = dest.with_suffix(dest.suffix + '.part')
            n = 0
            with open(part, 'wb') as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    n += len(chunk)
            clen = r.headers.get('Content-Length')
            if clen is not None and int(clen) != n:
                raise RuntimeError(f'short read {n}/{clen}')
            os.replace(part, dest)
            return dest
        except Exception as e:  # noqa: BLE001 - network errors of all kinds get retried
            err = e
            back = min(300, 5 * 2 ** k)
            log(f'  http retry {k + 1}/{tries} in {back}s: {url[:120]} ({e})')
            time.sleep(back)
    raise RuntimeError(f'GET failed after {tries} tries: {url} ({err})')


def lv_api(params, cache):
    """LibriVox audiobooks API; cached. Returns the list of books ([] when none)."""
    cache = Path(cache)
    if cache.exists():
        return jload(cache)
    q = dict(params)
    q['format'] = 'json'
    url = 'https://librivox.org/api/feed/audiobooks/?' + urllib.parse.urlencode(q, safe='{},^')
    raw = http_get(url, min_interval=1.0)
    books = [] if raw is None else json.loads(raw).get('books', [])
    jdump(books, cache)
    return books


# ----------------------------------------------------------------------------- text utils
STOP = set("""a about above after again against all am an and any are aren't as at be because been before being
below between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each
few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him
himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself
no nor not of off on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's
should shouldn't so some such than that that's the their theirs them themselves then there there's these they
they'd they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've
were weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't
you you'd you'll you're you've your yours yourself yourselves said says say just like one two now well yes oh
also get got go going gone come came back know see saw look looked way thing things man men make made even still
upon us ever much many must shall will may might""".split())


def ascii_fold(s):
    return unicodedata.normalize('NFKD', s or '').encode('ascii', 'ignore').decode()


def norm_title(s):
    s = ascii_fold(s).lower().replace('&', ' and ')
    s = re.sub(r"['`’]", '', s)
    s = re.sub(r'\((?:version|dramatic reading|abridged|unabridged)[^)]*\)', ' ', s)
    s = re.sub(r'[^a-z0-9 ]+', ' ', s)
    toks = s.split()
    while toks and toks[0] in ('the', 'a', 'an'):
        toks = toks[1:]
    return ' '.join(toks)


def norm_name(s):
    return re.sub(r'[^a-z ]', '', ascii_fold(s).lower()).strip()


def words(text):
    return re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*", text)


def content_tokens(text):
    out = []
    for w in words(ascii_fold(text).lower().replace('’', "'")):
        w = re.sub(r"'s$", '', w)
        if len(w) < 3 or w in STOP or w.isdigit():
            continue
        out.append(w)
    return out


def best_window_overlap(trans_tokens, art_tokens, win=None, step=5):
    """Max fraction of transcript content tokens found in some window of the article."""
    if not trans_tokens:
        return 0.0, -1
    win = win or max(2 * len(trans_tokens) + 20, 100)
    best, pos = 0.0, -1
    for i in range(0, max(1, len(art_tokens) - win + step), step):
        s = set(art_tokens[i:i + win])
        hit = sum(1 for t in trans_tokens if t in s)
        r = hit / len(trans_tokens)
        if r > best:
            best, pos = r, i
    return best, pos


def parse_authors(q_author):
    """'Young, Robert F.' / 'Roberts, Scott; Phillips, Vic' -> [(last, first)] normalised."""
    out = []
    for a in q_author.split(';'):
        a = a.strip()
        if not a:
            continue
        last, first = (a.split(',', 1) + [''])[:2] if ',' in a else (a, '')
        first = re.sub(r'\(.*?\)', '', first)
        out.append((norm_name(last), norm_name(first)))
    return out


# ----------------------------------------------------------------------------- stage: articles
def stage_articles(args):
    arts = collections.OrderedDict()
    nrec = collections.Counter()
    for split in SPLITS:
        with open(QDIR / f'QuALITY.v1.0.1.htmlstripped.{split}') as f:
            for line in f:
                r = json.loads(line)
                nrec[(split, r['source'])] += 1
                if r['source'] != 'Gutenberg':
                    continue
                a = arts.get(r['article_id'])
                if a is None:
                    a = arts[r['article_id']] = {
                        'article_id': r['article_id'], 'title': r['title'].strip(), 'author': r['author'].strip(),
                        'split': split, 'url': r['url'], 'year': r.get('year'), 'text': r['article'],
                        'writer_ids': [], 'questions': collections.OrderedDict()}
                assert a['split'] == split and a['text'] == r['article'] and a['title'] == r['title'].strip()
                a['writer_ids'].append(r['writer_id'])
                for q in r['questions']:
                    qid = q['question_unique_id']
                    if qid in a['questions']:
                        continue
                    assert len(q['options']) == 4 and 1 <= int(q['gold_label']) <= 4
                    a['questions'][qid] = {
                        'qid': qid, 'question': q['question'].strip(),
                        'options': [o.strip() for o in q['options']],
                        'answer_idx': int(q['gold_label']) - 1, 'hard': bool(int(q['difficult']))}
    out = []
    for a in arts.values():
        a['questions'] = list(a['questions'].values())
        a['word_count'] = len(words(a['text']))
        a['authors_norm'] = parse_authors(a['author'])
        out.append(a)
    jdump(out, WORK / 'articles.json')
    nq = sum(len(a['questions']) for a in out)
    nh = sum(q['hard'] for a in out for q in a['questions'])
    log(f'articles: {len(out)} unique Gutenberg articles '
        f'({sum(a["split"] == "train" for a in out)} train / {sum(a["split"] == "dev" for a in out)} dev), '
        f'{nq} questions ({nh} hard); records by (split,source): {dict(nrec)}')


# ----------------------------------------------------------------------------- stage: catalog
def stage_catalog(args):
    d = LVDIR / 'catalog'
    d.mkdir(exist_ok=True)
    off, n = 0, 0
    while True:
        books = lv_api({'limit': 1000, 'offset': off,
                        'fields': '{id,title,authors,language,totaltimesecs,url_text_source,num_sections}'},
                       d / f'page_{off:06d}.json')
        n += len(books)
        if len(books) < 1000:
            break
        off += 1000
    log(f'catalog: {n} LibriVox projects')


def load_catalog():
    books = []
    for fn in sorted((LVDIR / 'catalog').glob('page_*.json')):
        books += jload(fn)
    return books


def gutenberg_ids(url):
    return set(re.findall(r'gutenberg\.org/(?:ebooks|etext|files|cache/epub)/(\d+)', url or ''))


def author_hit(article, lv_authors):
    """Last name equal and first names compatible (same initial, or either side empty)."""
    for (ql, qf) in article['authors_norm']:
        for a in lv_authors:
            ll, lf = norm_name(a.get('last_name', '')), norm_name(a.get('first_name', ''))
            if ll == ql and (not qf or not lf or qf[0] == lf[0]):
                return True
    return False


# ----------------------------------------------------------------------------- stage: details
def stage_details(args):
    arts = jload(WORK / 'articles.json')
    books = [b for b in load_catalog() if b.get('language') == 'English']
    # 1) every "Various" collection with its sections (paged)
    d = LVDIR / 'various'
    d.mkdir(exist_ok=True)
    off, nvar = 0, 0
    while True:
        page = lv_api({'author': 'Various', 'extended': 1, 'limit': 100, 'offset': off}, d / f'page_{off:06d}.json')
        nvar += len(page)
        if len(page) < 100:
            break
        off += 100
    # 2) per-project extended records for author / title / Gutenberg-id hits
    titles = {norm_title(a['title']) for a in arts}
    gids = {a['article_id'] for a in arts}
    want = {}
    for b in books:
        why = []
        if any(author_hit(a, b.get('authors', [])) for a in arts):
            why.append('author')
        if norm_title(b['title']) in titles:
            why.append('title')
        if gutenberg_ids(b.get('url_text_source')) & gids:
            why.append('gutenberg_id')
        if why:
            want[b['id']] = why
    d = LVDIR / 'proj'
    d.mkdir(exist_ok=True)
    for i, pid in enumerate(sorted(want, key=int)):
        lv_api({'id': pid, 'extended': 1}, d / f'{pid}.json')
        if i % 50 == 0:
            log(f'details: project {i}/{len(want)}')
    jdump(want, LVDIR / 'proj_reasons.json')
    log(f'details: {nvar} Various collections, {len(want)} author/title/id-matched projects')


def load_extended_projects():
    projs = {}
    for fn in sorted((LVDIR / 'various').glob('page_*.json')):
        for b in jload(fn):
            projs[b['id']] = b
    for fn in sorted((LVDIR / 'proj').glob('*.json')):
        for b in jload(fn):
            projs[b['id']] = b
    return {k: v for k, v in projs.items() if v.get('language') == 'English'}


# ----------------------------------------------------------------------------- stage: match
_PART_RE = re.compile(
    r'\s+(?:part|pt|chapter|chapters|chap|section|sections|installment|episode)\s+'
    r'(?:[0-9]+|[ivxlc]+|one|two|three|four|five|six|seven|eight|nine|ten)'
    r'(?:\s+(?:of|and|to|through)\s+(?:[0-9]+|[ivxlc]+|one|two|three|four|five|six|seven|eight|nine|ten))?$')
_NUM_OF_RE = re.compile(r'\s+[0-9]+\s+of\s+[0-9]+$')


def section_base_title(title_n, article=None):
    s = title_n
    for _ in range(3):
        s2 = _NUM_OF_RE.sub('', _PART_RE.sub('', s)).strip()
        if s2 == s:
            break
        s = s2
    if article is not None and ' by ' in s:
        head, tail = s.split(' by ', 1)
        if any(last and last in tail for last, _ in article['authors_norm']):
            s = head.strip()
    return s


def reader_names(sec):
    return [r.get('display_name', '').strip() for r in sec.get('readers', []) if r.get('display_name')]


def ia_identifier(url):
    m = re.search(r'archive\.org/details/([^/?#]+)', url or '')
    return m.group(1) if m else None


def stage_match(args):
    from rapidfuzz import fuzz
    arts = jload(WORK / 'articles.json')
    by_title = collections.defaultdict(list)
    for a in arts:
        by_title[norm_title(a['title'])].append(a)
    projs = load_extended_projects()
    cands = collections.defaultdict(dict)   # article_id -> key -> candidate

    def title_matches(t_n):
        """Exact normalised title, else a close fuzzy match on titles of >= 8 chars."""
        if t_n in by_title:
            return [(a, 'title_exact') for a in by_title[t_n]]
        out = []
        if len(t_n) >= 8:
            for k, v in by_title.items():
                if len(k) >= 8 and fuzz.ratio(t_n, k) >= 92:
                    out += [(a, 'title_fuzzy') for a in v]
        return out

    def add(a, p, secs, kind, evidence):
        secs = sorted(secs, key=lambda s: int(s.get('section_number') or 0))
        key = (p['id'], tuple(s['id'] for s in secs))
        readers = []
        for s in secs:
            for r in reader_names(s):
                if r not in readers:
                    readers.append(r)
        total = sum(int(s.get('playtime') or 0) for s in secs)
        title_l = (p['title'] + ' ' + ' '.join(s['title'] for s in secs)).lower()
        c = {
            'article_id': a['article_id'], 'kind': kind, 'evidence': sorted(set(evidence)),
            'lv_project_id': p['id'], 'lv_title': p['title'], 'lv_url': p.get('url_librivox'),
            'lv_authors': [f"{x.get('first_name', '')} {x.get('last_name', '')}".strip() for x in p.get('authors', [])],
            'lv_text_source': p.get('url_text_source'), 'ia_identifier': ia_identifier(p.get('url_iarchive')),
            'sections': [{'section_id': s['id'], 'section_number': int(s.get('section_number') or 0),
                          'title': s['title'], 'file_name': s.get('file_name'), 'playtime': int(s.get('playtime') or 0),
                          'listen_url': s.get('listen_url'), 'readers': reader_names(s)} for s in secs],
            'lv_playtime_s': total, 'readers': readers, 'solo': len(readers) == 1,
            'dramatic': 'dramatic' in title_l, 'n_project_sections': len(p.get('sections', [])),
            'wpm_lv': round(a['word_count'] / (total / 60.0), 1) if total else None,
        }
        old = cands[a['article_id']].get(key)
        if old:
            old['evidence'] = sorted(set(old['evidence']) | set(c['evidence']))
        else:
            cands[a['article_id']][key] = c

    for p in projs.values():
        secs = p.get('sections') or []
        if not secs:
            continue
        various = any(norm_name(x.get('last_name', '')) == 'various' for x in p.get('authors', []))
        pgids = gutenberg_ids(p.get('url_text_source'))
        # case 1: the whole project is the story (possibly split into parts)
        for a, how in title_matches(norm_title(p['title'])):
            ev = [how]
            if author_hit(a, p.get('authors', [])):
                ev.append('author_project')
            if a['article_id'] in pgids:
                ev.append('gutenberg_id')
            add(a, p, secs, 'project', ev)   # title-only hits are kept so verify can log the rejection
        for a in arts:
            if a['article_id'] in pgids:
                add(a, p, secs, 'project', ['gutenberg_id'] + (['author_project'] if author_hit(a, p.get('authors', [])) else []))
        # case 2: one or more sections of a larger project carry the story title
        groups = collections.defaultdict(list)
        for s in secs:
            for a, how in title_matches(section_base_title(norm_title(s['title']))):
                groups[(a['article_id'], how)].append(s)
            # "Title by Author" style section titles need the article to strip the byline
            t_n = norm_title(s['title'])
            if ' by ' in t_n:
                for a in arts:
                    b = section_base_title(t_n, a)
                    if b != section_base_title(t_n) and norm_title(a['title']) == b:
                        groups[(a['article_id'], 'title_exact')].append(s)
        amap = {a['article_id']: a for a in arts}
        for (aid, how), ss in groups.items():
            a = amap[aid]
            ev = [how]
            if author_hit(a, p.get('authors', [])) and not various:
                ev.append('author_project')
            fn = ' '.join(re.sub(r'[^a-z]', '', (s.get('file_name') or '').lower()) for s in ss)
            if any(last and last.replace(' ', '') in fn for last, _ in a['authors_norm']):
                ev.append('author_filename')
            uniq = {s['id']: s for s in ss}
            add(a, p, list(uniq.values()), 'section', ev)

    out = {}
    for aid, d in cands.items():
        out[aid] = list(d.values())
    jdump(out, WORK / 'candidates.json')
    n_c = sum(len(v) for v in out.values())
    log(f'match: {len(out)}/{len(arts)} articles with >=1 title candidate, {n_c} candidates')
    ev = collections.Counter(e for v in out.values() for c in v for e in c['evidence'])
    log(f'match: evidence counts {dict(ev)}')


# ----------------------------------------------------------------------------- archive.org
FMT_PREF = [('128Kbps MP3', 'original'), ('VBR MP3', 'original'), ('128Kbps MP3', None), ('64Kbps MP3', None),
            ('VBR MP3', None), ('MP3', None)]


def ia_meta(ident):
    if not ident:
        return None
    cache = IADIR / f'{ident}.json'
    if cache.exists():
        d = jload(cache)
    else:
        raw = http_get(f'https://archive.org/metadata/{ident}', min_interval=1.0)
        d = json.loads(raw) if raw else {}
        jdump(d, cache)
    return d if d.get('files') else None


def parse_len(s):
    if s is None:
        return None
    s = str(s)
    if ':' in s:
        parts = [float(x) for x in s.split(':')]
        v = 0.0
        for p in parts:
            v = v * 60 + p
        return v
    try:
        return float(s)
    except ValueError:
        return None


BAD_FILES_PATH = WORK / 'bad_files.json'      # archive.org files that kept failing (e.g. persistent HTTP 500)


def _bad_files():
    return {tuple(x) for x in (jload(BAD_FILES_PATH) if BAD_FILES_PATH.exists() else [])}


def _mark_bad(ident, name):
    bad = _bad_files() | {(ident, name)}
    jdump(sorted(bad), BAD_FILES_PATH)


def pick_file(ia, file_name, listen_url):
    bad = {n for i, n in _bad_files() if i == ia.get('metadata', {}).get('identifier')}
    files = [f for f in ia['files'] if f['name'] not in bad]
    byname = {f['name']: f for f in files}
    names = [n for n in (file_name, os.path.basename(urllib.parse.urlparse(listen_url or '').path)) if n]
    stems = {re.sub(r'(_64kb|_128kb)?\.mp3$', '', n) for n in names}
    pool = [f for f in files if f['name'].lower().endswith('.mp3')
            and re.sub(r'(_64kb|_128kb)?\.mp3$', '', f['name']) in stems]
    if not pool:
        return None
    for fmt, src in FMT_PREF:
        for f in pool:
            if f.get('format') == fmt and (src is None or f.get('source') == src):
                return f
    return pool[0]


def ia_url(ident, name):
    return f'https://archive.org/download/{ident}/{urllib.parse.quote(name)}'


def fetch_range(ident, f, which, nbytes):
    """Head/tail byte range of an archive.org file (cached). Whole file when it is small."""
    import requests
    d = RAWDIR / ident
    d.mkdir(parents=True, exist_ok=True)
    full = d / f['name']
    if full.exists():
        return full
    size = int(f.get('size') or 0)
    if size and size <= nbytes * 1.3:
        return fetch_full(ident, f)
    out = d / (f['name'] + f'.{which}')
    if out.exists():
        return out
    rng = f'bytes=0-{nbytes - 1}' if which == 'head' else f'bytes=-{nbytes}'
    url = ia_url(ident, f['name'])
    for k in range(6):
        try:
            time.sleep(max(0.0, 1.0 - (time.time() - _last_hit.get('archive.org', 0.0))))
            _last_hit['archive.org'] = time.time()
            r = requests.get(url, headers={'User-Agent': UA, 'Range': rng}, timeout=120)
            if r.status_code not in (200, 206):
                raise RuntimeError(f'HTTP {r.status_code}')
            data = r.content
            if r.status_code == 200:          # server ignored Range: keep the full file
                full.write_bytes(data)
                return full
            out.write_bytes(data)
            return out
        except Exception as e:  # noqa: BLE001
            back = min(300, 5 * 2 ** k)
            log(f'  range retry {k + 1}: {url} ({e}); sleep {back}s')
            time.sleep(back)
    _mark_bad(ident, f['name'])
    raise RuntimeError(f'range fetch failed: {url}')


def fetch_full(ident, f):
    d = RAWDIR / ident
    d.mkdir(parents=True, exist_ok=True)
    out = d / f['name']
    if out.exists() and (not f.get('md5') or md5sum(out) == f['md5']):
        return out
    for k in range(4):
        try:
            http_get(ia_url(ident, f['name']), min_interval=1.0, timeout=600, dest=out, allow_404=False)
        except Exception:
            _mark_bad(ident, f['name'])
            raise
        if not f.get('md5') or md5sum(out) == f['md5']:
            return out
        log(f'  md5 mismatch on {out.name}, retry {k + 1}')
        out.unlink()
        time.sleep(10 * (k + 1))
    _mark_bad(ident, f['name'])
    raise RuntimeError(f'md5 mismatch after retries: {ident}/{f["name"]}')


def md5sum(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256sum(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- audio + ASR
SR = 16000
WHISPER_MODEL = os.environ.get('LONGNAT_WHISPER', 'small.en')
_whisper = None


def run_retry(cmd, tries=120, **kw):
    """subprocess.run that waits out EAGAIN when the machine is at its process limit (fork fails)."""
    for k in range(tries):
        try:
            return subprocess.run(cmd, **kw)
        except BlockingIOError:
            if k == tries - 1:
                raise
            time.sleep(min(30, 2 + k))


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode(path, fmt='f32le'):
    """Whole file (or partial head/tail chunk) -> mono 16 kHz numpy array."""
    import numpy as np
    cmd = [ffmpeg_exe(), '-nostdin', '-v', 'error', '-err_detect', 'ignore_err', '-f', 'mp3', '-i', str(path),
           '-ac', '1', '-ar', str(SR), '-f', fmt, '-']
    p = run_retry(cmd, capture_output=True)
    dt = np.float32 if fmt == 'f32le' else np.int16
    return np.frombuffer(p.stdout, dtype=dt)


def whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(WHISPER_MODEL, device='cpu', compute_type='int8',
                                cpu_threads=int(os.environ.get('LONGNAT_THREADS', '4')),
                                download_root=str(WORK / 'whisper_models'))
    return _whisper


def transcribe(audio, word_ts=False):
    segs, _ = whisper().transcribe(audio, language='en', beam_size=1, word_timestamps=word_ts,
                                   condition_on_previous_text=False, vad_filter=False)
    segs = list(segs)
    text = ' '.join(s.text.strip() for s in segs).strip()
    wl = [(w.word.strip(), float(w.start), float(w.end)) for s in segs for w in (s.words or [])] if word_ts else []
    return text, wl


def _tok(w):
    return re.sub(r'[^a-z0-9]', '', ascii_fold(w).lower())


@functools.lru_cache(maxsize=500_000)
def _feq(a, b, thr=72):
    """Token equality that tolerates whisper's spelling of names (Feetch/Feach, Talkative/Talketive)."""
    if a == b:
        return True
    if len(a) < 4 or len(b) < 4 or a[:2] != b[:2]:
        return False
    from rapidfuzz import fuzz
    return fuzz.ratio(a, b) >= thr


_LV_WORDS = {'libri', 'librivoxorg', 'liberbox', 'libribox', 'librabox', 'leibovac', 'leibovacs', 'livervox'}


def _is_lv(t):
    """A whisper rendering of 'LibriVox' (LibriVox, LibraVox, Leibovox, Lebervax, Liberbox, 'Sleeper-Vox', ...)."""
    return ('vox' in t or 'vax' in t or t in _LV_WORDS
            or re.fullmatch(r'l[ei][bv][aeiour]{1,3}[bv][aeo][xkc]s?', t) is not None)


def _strong_trigger(toks, i):
    return _is_lv(toks[i]) or (toks[i] == 'public' and i + 1 < len(toks) and toks[i + 1].startswith('domain'))


def _weak_trigger(toks, i):
    """Boilerplate words that also occur in stories; they only count right after a strong trigger."""
    t = toks[i]
    t2 = toks[i + 1] if i + 1 < len(toks) else ''
    return (t.startswith('volunteer') or t == 'visit'
            or (t in ('recording', 'recorded', 'read', 'reading', 'narrated', 'narration') and t2 == 'by'))


def _is_trigger(toks, i):
    return _strong_trigger(toks, i) or _weak_trigger(toks, i)


HEADER_WORDS = set('''chapter chapters section sections part parts book story stories volume vol number read reads
reading recorded recording illustrated illustrator illustration edited translated written prologue epilogue episode
installment conclusion one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
sixteen seventeen eighteen nineteen twenty thirty forty fifty first second third fourth fifth sixth seventh eighth
ninth tenth'''.split())
_ROMAN = re.compile(r'^(?:[ivxlc]{2,}|v|x)$')
DISCLAIMER_WORDS = {'librivox', 'recording', 'recordings', 'public', 'domain', 'information', 'volunteer', 'please',
                    'visit', 'org', 'recorded'}


def header_vocab(a, c):
    """Words a reader speaks when announcing the piece: its title, author, LibriVox project and section titles."""
    names = [a['title'], a['author'], c.get('lv_title', '')] + [s['title'] for s in c.get('sections', [])]
    names += list(c.get('lv_authors', []))
    return frozenset(_tok(w) for n in names for w in words(n)) - {''}


def _is_header(t, hv):
    return (t in HEADER_WORDS or t.isdigit() or bool(_ROMAN.match(t)) or t in hv
            or (len(t) >= 4 and any(_feq(t, h) for h in hv)))


def _gap_after(wl, j):
    """Silence after word j. Whisper stretches a word over speech it skipped, so a word counts as at most 1.5 s."""
    return wl[j + 1][1] - min(wl[j][2], wl[j][1] + 1.5)


def skip_header_block(wl, i, hv, min_gap=5.0, max_words=25):
    """If the words from index i are a spoken header (title, byline, section number) followed by a pause, return the
    index after the pause. Whisper usually drops the LibriVox disclaimer read between two title announcements, so
    the first announcement would otherwise be taken for the start of the story."""
    hdr = other = 0
    for j in range(i, min(len(wl) - 1, i + max_words)):
        t = _tok(wl[j][0])
        if t and (content_tokens(wl[j][0]) or t.isdigit() or _ROMAN.match(t)):
            if _is_header(t, hv):
                hdr += 1
            else:
                other += 1
        if other > min(2, hdr):
            return i
        if _gap_after(wl, j) >= min_gap:
            return j + 1 if hdr else i
    return i


def _in_open(t, art_open):
    return t in art_open or (len(t) >= 5 and any(u[:2] == t[:2] and _feq(t, u, 80) for u in art_open))


def find_preamble_end(wl, art_open, hv=frozenset(), horizon=60.0):
    """Where the story itself starts (seconds): the LibriVox boilerplate before it is the preamble.

    Whisper tends to skip the spoken LibriVox disclaimer entirely (its training transcripts omit it), so the
    boilerplate words are often missing from the transcript. We therefore locate the first run of words that
    matches the article opening (title/byline/first lines), searching after any boilerplate words that were heard,
    and step over a title announcement that is followed by a pause (where the unheard disclaimer was read).
    """
    toks = [_tok(w) for w, _, _ in wl]
    strong = [i for i in range(len(wl)) if wl[i][1] <= horizon and _strong_trigger(toks, i)]
    after = 0.0
    boiler = ''
    if strong:
        j = strong[-1]
        k = j + 1
        while k < len(wl) and k <= j + 12:        # 'For more information ... visit ... Recording by X.'
            if _weak_trigger(toks, k) or _strong_trigger(toks, k):
                j = k
            k += 1
        i = j
        while (j < len(wl) - 1 and j - i < 15 and not re.search(r'[.!?]["\u201d]?$', wl[j][0])
               and wl[j + 1][1] - wl[j][2] < 0.7):
            j += 1
        after = wl[j][2]
        boiler = ' '.join(w for w, _, _ in wl[:j + 1])
    ct = [(content_tokens(w) or [None])[0] for w, _, _ in wl]
    idx = [i for i, t in enumerate(ct) if t and after - 0.05 <= wl[i][1] <= horizon]
    for k, i in enumerate(idx):
        if ct[i] in DISCLAIMER_WORDS or not _in_open(ct[i], art_open):
            continue
        nxt = [ct[j] for j in idx[k:k + 6]]
        if len(nxt) >= 4 and sum(_in_open(t, art_open) for t in nxt) / len(nxt) >= 0.67:
            while i > 0 and not ct[i - 1] and wl[i][1] - wl[i - 1][2] < 0.4 and wl[i - 1][1] >= after - 0.05:
                i -= 1
            i = skip_header_block(wl, i, hv)
            return round(wl[i][1], 2), boiler
    return round(after, 2), boiler


# ----------------------------------------------------------------------------- stage: verify (+ build)
STATE = WORK / 'state'
STATE.mkdir(exist_ok=True)
HEAD_BYTES, TAIL_BYTES, SEC_HEAD_BYTES = 3_500_000, 1_600_000, 1_600_000
AUTHOR_EVIDENCE = {'author_project', 'author_filename', 'author_ia', 'gutenberg_id'}


def _stem(name):
    return re.sub(r'(_64kb|_128kb)?\.(mp3|ogg|png|flac)$', '', re.sub(r'_spectrogram\.png$', '', name))


def cand_rank(c):
    in_range = MIN_S <= c['lv_playtime_s'] <= MAX_S
    wpm_ok = bool(c['wpm_lv']) and WPM_LO * 0.9 <= c['wpm_lv'] <= WPM_HI * 1.1
    author = bool(set(c['evidence']) & AUTHOR_EVIDENCE)
    return (not author, not wpm_ok, not in_range, c['dramatic'], not c['solo'], c['kind'] != 'project',
            int(c['lv_project_id']))


# ----------------------------------------------------------------------------- article-end alignment
END_K = 30                                # article-final content tokens aligned against the recording
MAX_FETCH_S = 2.5 * 3600                  # never download more than this much audio for one story


def story_text(text):
    """Article text as narrated: Gutenberg transcriber's notes (bracketed, leading or closing) and a final 'THE END'
    removed."""
    t = re.sub(r"\[\s*Transcriber['’]s Note.*?\]", ' ', text, flags=re.S | re.I)
    m = re.match(r"\s*Transcriber['’]s Note:?.{0,700}?renewed\.", t, flags=re.S | re.I)
    if m:
        t = re.sub(r"^\s*Minor spelling and\s+typographical errors have been corrected\s+without note\.", ' ',
                   t[m.end():], flags=re.I)
    last = None
    for last in re.finditer(r"(?mi)^\s*Transcriber['’]s Note", t):
        pass
    if last is not None and len(t) - last.start() < 1500:
        t = t[:last.start()]
    return re.sub(r'\n\s*(THE\s+)?END\.?\s*$', '', t.rstrip())


def _lcs(x, y, eq=_feq):
    if not x or not y:
        return 0
    prev = [0] * (len(y) + 1)
    for a_ in x:
        cur = [0]
        for jj, b_ in enumerate(y):
            cur.append(prev[jj] + 1 if eq(a_, b_) else max(prev[jj + 1], cur[jj]))
        prev = cur
    return prev[-1]


def align_article_end(wl, end_toks, min_lcs=None):
    """Transcript word that speaks the article's final content token, or None if the ending is not heard.

    LCS of the transcript's content tokens against the article's last len(end_toks) content tokens, constrained to
    finish on one of the article's last three tokens (tokens compared with _feq)."""
    k = len(end_toks)
    min_lcs = min_lcs or max(8, k // 2)
    tw = [(i, t) for i, (w, _, _) in enumerate(wl) for t in content_tokens(w)]
    best = None
    for j, (_, tj) in enumerate(tw):
        for m in range(max(0, k - 3), k):
            if not _feq(end_toks[m], tj):
                continue
            n = _lcs([t for _, t in tw[max(0, j - 2 * k):j]], end_toks[:m]) + 1
            if n >= min_lcs and (best is None or (n, m, j) > best):
                best = (n, m, j)
    if best is None:
        return None
    n, m, j = best
    return {'index': tw[j][0], 'm': m, 'lcs': n}


def _closing_start(toks, i):
    return _is_trigger(toks, i) or (toks[i] == 'end' and i + 1 < len(toks) and toks[i + 1] == 'of')


def extend_story_end(wl, e, allowance):
    """Carry the story end over the rest of the final sentence (function words; `allowance` content words)."""
    toks = [_tok(w) for w, _, _ in wl]
    while e + 1 < len(wl) and wl[e + 1][1] - wl[e][2] < 0.5 and not _closing_start(toks, e + 1):
        if content_tokens(wl[e + 1][0]):
            if allowance <= 0:
                break
            allowance -= 1
        e += 1
    return e


def story_words_after(wl, e):
    """Content words after index e, up to the LibriVox closing lines ('End of ...', 'This recording ...')."""
    toks = [_tok(w) for w, _, _ in wl]
    n = 0
    for i in range(e + 1, len(wl)):
        if _closing_start(toks, i):
            break
        n += len(content_tokens(wl[i][0]))
    return n


TAIL_CHECK_K = 80                          # article-final content tokens used to reject an early false match


def continues_article(wl, e, m, tail_toks, n_end=END_K, n_max=12, min_n=5, frac=0.6):
    """True when the match was an earlier occurrence of the ending's words: the words after index e go on to speak
    the article text that follows an earlier occurrence (in the article's last tail_toks) of the matched token
    end_toks[m], so the real ending is still to come."""
    toks = [_tok(w) for w, _, _ in wl]
    cont = []
    for i in range(e + 1, len(wl)):
        if _closing_start(toks, i):
            break
        cont += content_tokens(wl[i][0])
        if len(cont) >= n_max:
            break
    cont = cont[:n_max]
    if len(cont) < min_n:
        return False
    at = len(tail_toks) - n_end + m                  # position of the matched token in tail_toks
    return any(_feq(tail_toks[p], tail_toks[at]) and _lcs(cont, tail_toks[p + 1:p + 1 + 2 * len(cont)])
               >= frac * len(cont) for p in range(max(0, at)))


def align_pos(tt, art_tokens):
    """(overlap, article token index aligned with transcript token 0): best window, then median unique-hit offset."""
    ov, i0 = best_window_overlap(tt, art_tokens)
    if i0 < 0:
        return ov, None
    win = max(2 * len(tt) + 20, 100)
    where = collections.defaultdict(list)
    for i in range(max(0, i0 - 20), min(len(art_tokens), i0 + win + 20)):
        where[art_tokens[i]].append(i)
    offs = sorted(where[t][0] - j for j, t in enumerate(tt) if len(where.get(t, ())) == 1)
    return ov, (offs[len(offs) // 2] if len(offs) >= 5 else None)


def locate_article_end(audio, pre, art_tokens, end_toks, tail_toks, n_words, hint=None, win_s=100.0):
    """Find the article's last words in a recording that runs past them (probe the rate, then align the ending)."""
    dur = len(audio) / SR
    n_tok = len(art_tokens)
    trace = []
    if hint is not None:
        t_c = hint
    else:
        rate, tp = None, min(pre + 0.75 * n_words / 155.0 * 60.0, dur - 31.0)
        for _ in range(4):
            text, _ = transcribe(audio[int(tp * SR):int((tp + 30.0) * SR)])
            tt = content_tokens(text)
            ov, off = align_pos(tt, art_tokens)
            trace.append({'probe_s': round(tp, 1), 'overlap': round(ov, 3), 'article_pos': off})
            if ov >= 0.6 and off is not None:
                rate = (off + len(tt) / 2.0) / max(1.0, tp + 15.0 - pre)
                break
            tp = pre + 0.6 * (tp - pre)            # probe landed past the article (or was unreadable): go earlier
        if not rate:
            return None, trace
        t_c = pre + n_tok / rate
    relaxed = False
    fallback, n_recentre = None, 0
    for _ in range(10):
        ws = max(pre, min(t_c - win_s / 2.0, dur - win_s))
        we = min(dur, ws + win_s)
        _, wl = transcribe(audio[int(ws * SR):int(we * SR)], word_ts=True)
        hit = align_article_end(wl, end_toks, min_lcs=(max(8, len(end_toks) // 3) if relaxed else None))
        trace.append({'window_s': [round(ws, 1), round(we, 1)], 'hit': bool(hit), 'relaxed': relaxed})
        if fallback is not None and not hit:
            return fallback, trace                        # re-centred window lost the match: keep the first one
        if hit:
            e2 = extend_story_end(wl, hit['index'], len(end_toks) - 1 - hit['m'])
            t_hit = ws + wl[e2][2]
            if continues_article(wl, e2, hit['m'], tail_toks, len(end_toks)):
                fallback = None
                trace[-1]['false_early_match_s'] = round(t_hit, 1)
                t_c = t_hit - 5.0 + win_s / 2.0           # the real ending comes later: next window starts here
                if max(pre, min(t_c - win_s / 2.0, dur - win_s)) <= ws + 1.0:
                    break                                 # no audio left after the false match
                continue
            # A match near a window edge has little context before it (weak LCS) or after it (the false-early check
            # cannot see on): transcribe a window around it, [t-70 s, t+30 s], and align again.
            if n_recentre < 2 and ((t_hit - ws < 0.45 * win_s and ws > pre + 1.0)
                                   or (we - t_hit < 15.0 and we < dur - 1.0)):
                n_recentre += 1
                fallback = (ws, we, wl, hit)
                trace[-1]['recentre_on_s'] = round(t_hit, 1)
                t_c = t_hit - 0.2 * win_s
                continue
            return (ws, we, wl, hit), trace
        tt = [t for w, _, _ in wl for t in content_tokens(w)]
        ov, off = align_pos(tt, art_tokens)
        if ov >= 0.6 and off is not None:          # window lies inside the article: predict from the local rate
            t_new = ws + (n_tok - off) / max(0.2, len(tt) / (we - ws))
            if ws - 5.0 <= t_new <= we + 5.0:       # ending should be in this window: retry once, relaxed
                if relaxed:
                    break
                relaxed = True
            t_c = t_new
        else:                                      # window is past the article (or unreadable): step back
            t_c = ws - win_s / 2.0 + 10.0
        if t_c <= pre or t_c >= dur + win_s / 2.0:
            break
    return None, trace


def verify_candidate(a, c, art_tokens):
    import numpy as np
    info = {'lv_project_id': c['lv_project_id'], 'lv_title': c['lv_title'], 'kind': c['kind'],
            'ia_identifier': c['ia_identifier'], 'sections': [s['title'] for s in c['sections']],
            'readers': c['readers'], 'evidence': list(c['evidence']), 'lv_playtime_s': c['lv_playtime_s']}

    def rej(reason, **kw):
        info.update(kw)
        info.update(status='rejected', reason=reason)
        return False, info

    ident = c['ia_identifier']
    ia = ia_meta(ident)
    if ia is None:
        return rej('no_archive_org_item')
    files = [pick_file(ia, s['file_name'], s['listen_url']) for s in c['sections']]
    if any(f is None for f in files):
        return rej('audio_file_not_found_on_archive_org')
    if len({f['name'] for f in files}) != len(files):
        return rej('duplicate_audio_files')
    info['archive_files'] = [f['name'] for f in files]
    stems = {_stem(f['name']) for f in files}
    meta = [g for g in ia['files'] if _stem(g['name']) in stems]
    creators = sorted({str(g.get(k)) for g in meta for k in ('creator', 'artist') if g.get(k)})
    ev = set(c['evidence'])
    if any(last and last in norm_name(' '.join(creators)) for last, _ in a['authors_norm']):
        ev.add('author_ia')
    info['evidence'] = sorted(ev)
    if not ev & AUTHOR_EVIDENCE:
        return rej('author_mismatch', ia_creators=creators[:6], lv_authors=c['lv_authors'])
    story = story_text(a['text'])
    n_story = len(words(story))
    story_toks = content_tokens(story)
    end_toks, tail_toks = story_toks[-END_K:], story_toks[-TAIL_CHECK_K:]
    hv = header_vocab(a, c)
    lens = [parse_len(f.get('length')) or float(s['playtime']) for f, s in zip(files, c['sections'])]
    total = sum(lens)
    wpm_raw = n_story / (total / 60.0)
    info.update(recording_duration_s=round(total, 1), wpm_raw=round(wpm_raw, 1), story_word_count=n_story)
    if wpm_raw > WPM_HI * 1.1:
        return rej('recording_shorter_than_article')
    starts = [sum(lens[:k]) for k in range(len(lens))]
    need_s = n_story / (WPM_LO * 0.9) * 60.0 + 240.0           # generous upper bound on where the article ends
    n_need = max(1, sum(1 for s0 in starts if s0 < need_s))
    if sum(lens[:n_need]) > MAX_FETCH_S:
        return rej('recording_too_long_to_cut')
    # ---- first section: preamble + 60 s spot check
    art_open = set(story_toks[:250])
    head_p = fetch_range(ident, files[0], 'head', HEAD_BYTES)
    head = decode(head_p)
    _, wl = transcribe(head[:int(100 * SR)], word_ts=True)
    pre, boiler = find_preamble_end(wl, art_open, hv)
    if pre + SPOT_WIN_S <= 100.0 and len(head) / SR >= 100.0:
        text = ' '.join(w for w, st, en in wl if pre - 0.05 <= st < pre + SPOT_WIN_S)
    else:
        if len(head) / SR < pre + SPOT_WIN_S + 1 and not str(head_p).endswith('.mp3'):
            head = decode(fetch_full(ident, files[0]))
        text, _ = transcribe(head[int(pre * SR):int((pre + SPOT_WIN_S) * SR)])
    tt = content_tokens(text)
    ov, pos = best_window_overlap(tt, art_tokens)
    _, off = align_pos(tt, story_toks)          # story words before the first narrated words (skipped front matter)
    info.update(preamble_s=pre, preamble_boilerplate_heard=boiler[-300:],
                preamble_first_words=' '.join(w for w, st, en in wl if st >= pre)[:200],
                spot_window_s=[pre, round(pre + SPOT_WIN_S, 2)], spot_text=text, spot_n_content_tokens=len(tt),
                spot_overlap=round(ov, 3), spot_article_pos=round(pos / max(1, len(art_tokens)), 3),
                spot_story_offset_words=(round(off * n_story / max(1, len(story_toks))) if off is not None
                                         else None))
    if len(tt) < 25:
        return rej('spot_check_too_few_words')
    if ov < SPOT_MIN_OVERLAP:
        return rej('spot_check_low_overlap')
    if pos / max(1, len(art_tokens)) > SPOT_MAX_POS:
        return rej('spot_check_not_at_article_start')
    # ---- does the recording end where the article ends? (last 50 s of the last section)
    tail_p = fetch_range(ident, files[-1], 'tail', TAIL_BYTES)
    tail = decode(tail_p)[-int(50 * SR):]
    tail_dur = len(tail) / SR
    _, wlt = transcribe(tail, word_ts=True)
    hit = align_article_end(wlt, end_toks)
    false_early = bool(hit) and continues_article(
        wlt, extend_story_end(wlt, hit['index'], END_K - 1 - hit['m']), hit['m'], tail_toks)
    if false_early:
        hit = None
    extra = story_words_after(wlt, hit['index']) if hit else None
    info.update(tail_text=' '.join(w for w, _, _ in wlt)[-400:], tail_article_end_heard=bool(hit),
                tail_story_words_after_end=extra, tail_false_early_match=false_early)
    if hit and extra <= 6:
        e2 = extend_story_end(wlt, hit['index'], END_K - 1 - hit['m'])
        epi = round(tail_dur - wlt[e2][2], 2)
        n_use, delivered = len(files), total
        wpm = n_story / ((total - pre - epi) / 60.0)
        info.update(cut_at_article_end=False, epilogue_s=epi, article_end_lcs=hit['lcs'],
                    epilogue_text=' '.join(w for w, _, _ in wlt[e2 + 1:])[:400],
                    article_end_text=' '.join(w for w, _, _ in wlt[max(0, e2 - 25):e2 + 1]))
    else:
        # The recording runs past the article's last line (QuALITY truncates long stories) or its ending was not
        # heard in the tail: find the article's last words in the full recording and cut there.
        n_use = len(files) if hit else n_need
        pcs = [decode(fetch_full(ident, f)) for f in files[:n_use]]
        offs = [sum(len(p) for p in pcs[:k]) / SR for k in range(n_use)]
        audio = np.concatenate(pcs)
        del pcs
        hint = len(audio) / SR - (tail_dur - wlt[hit['index']][2]) if hit else None
        res, trace = locate_article_end(audio, pre, art_tokens, end_toks, tail_toks, n_story, hint)
        info['cut_search'] = trace
        if res is None:
            return rej('article_end_not_found')
        ws, we, wlw, h2 = res
        e2 = extend_story_end(wlw, h2['index'], END_K - 1 - h2['m'])
        t_end = ws + wlw[e2][2]
        nxt = ws + wlw[e2 + 1][1] if e2 + 1 < len(wlw) else t_end + 1.0
        cut = round(min(t_end + 0.8, max(t_end + 0.15, nxt - 0.05)), 3)
        n_use = max(1, sum(1 for o in offs if o < cut))
        epi, delivered = 0.0, cut
        wpm = n_story / ((t_end - pre) / 60.0)
        info.update(cut_at_article_end=True, cut_at_s=cut, story_end_s=round(t_end, 3), sections_used=n_use,
                    epilogue_s=0.0,
                    removed_after_article_end_s=round(total - cut, 1), article_end_lcs=h2['lcs'],
                    article_end_text=' '.join(w for w, _, _ in wlw[max(0, e2 - 25):e2 + 1]),
                    after_cut_text=' '.join(w for w, _, _ in wlw[e2 + 1:e2 + 30]))
    info.update(wpm=round(wpm, 1), duration_s_est=round(delivered, 1), sections_used=n_use)
    if not (WPM_LO <= wpm <= WPM_HI):
        return rej('wpm_out_of_range')
    # ---- later sections in use: lighter check right after each section's own preamble
    info['section_checks'] = []
    for k, (f, s) in enumerate(zip(files[1:n_use], c['sections'][1:n_use]), start=2):
        h = decode(fetch_range(ident, f, 'head', SEC_HEAD_BYTES))
        _, wlk = transcribe(h[:int(75 * SR)], word_ts=True)
        pk, _ = find_preamble_end(wlk, set(art_tokens), hv, horizon=40.0)
        tk = ' '.join(w for w, st, en in wlk if pk - 0.05 <= st < pk + SEC_WIN_S)
        ovk, _ = best_window_overlap(content_tokens(tk), art_tokens)
        info['section_checks'].append({'section': k, 'preamble_s': pk, 'overlap': round(ovk, 3), 'text': tk})
        if ovk < SEC_MIN_OVERLAP:
            return rej('section_check_low_overlap')
    info['status'] = 'verified'
    return True, info


def write_flac(pcm, out):
    out = Path(out)
    tmp = out.with_suffix('.tmp.flac')
    cmd = [ffmpeg_exe(), '-nostdin', '-v', 'error', '-y', '-f', 's16le', '-ar', str(SR), '-ac', '1', '-i', '-',
           '-c:a', 'flac', '-compression_level', '8', str(tmp)]
    run_retry(cmd, input=pcm.tobytes(), check=True)
    os.replace(tmp, out)


def build_audio(a, c, info):
    """Concatenate the sections in use (whole files, md5-checked), cut at the article end if needed -> FLAC."""
    import numpy as np
    ident = c['ia_identifier']
    ia = ia_meta(ident)
    n_use = info.get('sections_used') or len(c['sections'])
    files = [pick_file(ia, s['file_name'], s['listen_url']) for s in c['sections']][:n_use]
    pcs, secs, t = [], [], 0.0
    for f, s in zip(files, c['sections'][:n_use]):
        pcm = decode(fetch_full(ident, f), fmt='s16le')
        d = len(pcm) / SR
        ref = parse_len(f.get('length'))
        if ref and abs(ref - d) > 3.0:
            log(f'  WARNING duration mismatch {ident}/{f["name"]}: decoded {d:.1f}s vs archive.org {ref:.1f}s')
        secs.append({'title': s['title'], 'archive_file': f['name'], 'archive_md5': f.get('md5'),
                     'readers': s['readers'], 'start_s': round(t, 3), 'duration_s': round(d, 3)})
        pcs.append(pcm)
        t += d
    pcm = np.concatenate(pcs)
    cut = info.get('cut_at_s') if info.get('cut_at_article_end') else None
    if cut:
        n = int(round(cut * SR))
        pcm = pcm[:n].copy()
        fade = min(len(pcm), int(0.03 * SR))                 # 30 ms fade-out at the cut
        pcm[-fade:] = (pcm[-fade:].astype(np.float32) * np.linspace(1.0, 0.0, fade)).astype(np.int16)
        last = secs[-1]
        last['duration_s'] = round(len(pcm) / SR - last['start_s'], 3)
        last['cut_at_article_end'] = True
    (OUTDIR / 'audio').mkdir(exist_ok=True)
    out = OUTDIR / 'audio' / f'{a["article_id"]}.flac'
    write_flac(pcm, out)
    return {'audio_path': f'audio/{out.name}', 'duration_s': round(len(pcm) / SR, 3), 'sections': secs,
            'cut_at_article_end': bool(cut), 'recording_duration_s': round(t, 3),
            'sha256': sha256sum(out), 'bytes': out.stat().st_size}


def article_order(a, cands):
    cs = sorted(cands, key=cand_rank)
    best = cand_rank(cs[0]) if cs else (True,) * 7
    return (best[0], best[1], best[2], -len(a['questions']))


def stage_verify(args):
    arts = jload(WORK / 'articles.json')
    cands = jload(WORK / 'candidates.json')
    order = sorted(arts, key=lambda a: article_order(a, cands.get(a['article_id'], [])))
    n_built = sum(1 for p in STATE.glob('*.json') if jload(p).get('build'))
    done = 0
    for a in order:
        aid = a['article_id']
        st_path = STATE / f'{aid}.json'
        if args.ids and aid not in args.ids.split(','):
            continue
        if st_path.exists() and not args.redo:
            continue
        cs = sorted(cands.get(aid, []), key=cand_rank)
        st = {'article_id': aid, 'title': a['title'], 'author': a['author'], 'split': a['split'],
              'word_count': a['word_count'], 'n_candidates': len(cs), 'attempts': []}
        if not cs:
            st['status'] = 'no_librivox_match'
            jdump(st, st_path)
            continue
        art_tokens = content_tokens(a['text'])
        log(f'verify {aid} "{a["title"]}" ({a["author"]}): {len(cs)} candidate(s)')
        for c in cs:
            for attempt in range(3):      # a file that keeps failing is marked bad; retry with the next format
                try:
                    ok, info = verify_candidate(a, c, art_tokens)
                    break
                except Exception as e:  # noqa: BLE001 - log and try the next candidate
                    ok, info = False, {'lv_project_id': c['lv_project_id'], 'lv_title': c['lv_title'],
                                       'status': 'rejected', 'reason': f'error: {type(e).__name__}: {e}'}
                    if not re.search(r'range fetch failed|md5 mismatch|HTTP|Resource temporarily unavailable', str(e)):
                        break
            st['attempts'].append(info)
            with open(LOGDIR / 'candidates_log.jsonl', 'a') as f:
                f.write(json.dumps({'article_id': aid, 'title': a['title'], **{k: v for k, v in info.items()
                                    if k not in ('spot_text', 'preamble_text', 'epilogue_text', 'section_checks')}}) + '\n')
            log(f'   LV#{c["lv_project_id"]} {c["kind"]} "{c["lv_title"][:50]}": {info["status"]}'
                f'{" (" + info.get("reason", "") + ")" if not ok else ""}'
                f' wpm={info.get("wpm", info.get("wpm_raw"))} ov={info.get("spot_overlap")}'
                f' pre={info.get("preamble_s")} epi={info.get("epilogue_s")}'
                f'{" CUT@" + str(info.get("cut_at_s")) if info.get("cut_at_article_end") else ""}')
            if ok:
                st['status'] = 'verified'
                st['accepted'] = {'candidate': c, 'info': info}
                break
        else:
            st['status'] = 'all_candidates_rejected'
        if st['status'] == 'verified' and MIN_S - 60 <= info['duration_s_est'] <= MAX_S + 60:
            b = build_audio(a, st['accepted']['candidate'], info)
            st['build'] = b
            n_built += 1
            log(f'   built {b["audio_path"]} {b["duration_s"] / 60:.1f} min ({n_built} built)')
        jdump(st, st_path)
        done += 1
        if args.limit and done >= args.limit:
            break


# ----------------------------------------------------------------------------- stage: recut (article-end refinement)
# Second pass over the cut recordings. The first pass picked, among equally long LCS matches, the LATEST one, so a
# repeat of the ending's last word in the narration that goes on past a truncated article (a name, 'want'/'wait') moved
# the cut too late; and it carried the end only over words that follow without a pause, so a final line spoken after a
# pause ('"Here!"') was cut off. Here: the earliest of the equally long matches, the end carried over the article's own
# remaining words (pauses up to RECUT_MAX_PAUSE s), and a LibriVox 'End of <title> by <author>' line is left out.
RECUT_BEFORE_S, RECUT_AFTER_S = 100.0, 30.0     # transcribed window around the first-pass cut
RECUT_MAX_PAUSE = 2.5
RECUT_MIN_SHIFT_S = 0.5     # a smaller move is Whisper timestamp noise on the same word: the first-pass cut is kept
RECUT_CACHE = WORK / 'tmp' / 'recut'


def align_end_candidates(wl, end_toks, min_lcs=None):
    """Every match align_article_end considers, best first: longest LCS, then earliest in the transcript."""
    k = len(end_toks)
    min_lcs = min_lcs or max(8, k // 2)
    tw = [(i, t) for i, (w, _, _) in enumerate(wl) for t in content_tokens(w)]
    out = []
    for j, (_, tj) in enumerate(tw):
        for m in range(max(0, k - 3), k):
            if _feq(end_toks[m], tj):
                n = _lcs([t for _, t in tw[max(0, j - 2 * k):j]], end_toks[:m]) + 1
                if n >= min_lcs:
                    out.append((n, j, m, tw[j][0]))
    out.sort(key=lambda x: (-x[0], x[1], -x[2]))
    return [{'lcs': n, 'm': m, 'index': i} for n, _, m, i in out]


def article_rest(story, m, k=END_K):
    """_tok()s of the article's words after the word that holds end_toks[m] (end_toks = its last k content tokens)."""
    ws = words(ascii_fold(story).lower().replace('’', "'"))
    need, cnt = k - m, 0
    for i in range(len(ws) - 1, -1, -1):
        cnt += len(content_tokens(ws[i]))
        if cnt >= need:
            return [_tok(w) for w in ws[i + 1:]]
    return []


def extend_over_rest(wl, e, rest, hv, max_pause=RECUT_MAX_PAUSE, max_miss=2):
    """Carry the end from transcript word e over the article's remaining words: follow the transcript while it speaks
    them (misspellings and pauses up to max_pause s allowed); if the last one or two were not recognised, carry over
    that many more words provided they follow without a pause."""
    toks = [_tok(w) for w, _, _ in wl]
    r, i, miss, last = 0, e + 1, 0, e
    while i < len(wl) and r < len(rest):
        if wl[i][1] - wl[i - 1][2] > max_pause or _closing_confirmed(toks, i, hv):
            break
        q = next((q for q in range(r, min(len(rest), r + 3)) if _feq(toks[i], rest[q])), None)
        if q is None:
            miss += 1
            if miss > max_miss:
                break
        else:
            r, last, miss = q + 1, i, 0
        i += 1
    e, left = last, len(rest) - r
    if left <= 2:
        while left > 0 and e + 1 < len(wl) and wl[e + 1][1] - wl[e][2] < 0.5 and not _closing_confirmed(toks, e + 1, hv):
            e, left = e + 1, left - 1
    return e


def _story_audio(c, upto_s):
    """The candidate's sections decoded (float32) and concatenated until upto_s is covered; (audio, section starts)."""
    import numpy as np
    ident = c['ia_identifier']
    ia = ia_meta(ident)
    pcs, offs, t = [], [], 0.0
    for s in c['sections']:
        if t >= upto_s:
            break
        p = decode(fetch_full(ident, pick_file(ia, s['file_name'], s['listen_url'])))
        offs.append(round(t, 3))
        pcs.append(p)
        t += len(p) / SR
    return np.concatenate(pcs), offs


def _frame_db(audio, t0, t1, hop=0.01):
    import numpy as np
    a = audio[int(max(0.0, t0) * SR):int(t1 * SR)].astype(np.float32)
    n = int(hop * SR)
    k = len(a) // n
    fr = a[:k * n].reshape(k, n)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)


def guard_cut(audio, cut, word_start, hop=0.01, min_sil=0.15, ctx=3.0):
    """(cut, status, speech_end). Whisper stretches a final word over the silence after it, which can put a timestamp-based cut
    just inside the next utterance (a chapter heading, LibriVox closing words, the next line). If there is speech in
    the 50 ms before the cut and that speech began after a pause of >= min_sil that itself began well after the last
    word started, move the cut into that pause (<= 0.8 s after it starts, >= 50 ms before the speech). status: 'ok'
    (cut in a pause), 'moved', or 'unclear' (cut in speech that may be the last word itself; left alone)."""
    import numpy as np
    t0 = max(0.0, word_start - ctx)
    db = _frame_db(audio, t0, cut + 0.5, hop)
    if len(db) < 20:
        return cut, 'unclear', None
    thr = max(np.percentile(db, 5) + 8.0, np.percentile(db, 95) - 30.0)
    loud = db > thr
    kc = min(len(db), int(round((cut - t0) / hop)))
    if not loud[max(0, kc - 5):kc].any():
        return cut, 'ok', None
    need = int(round(min_sil / hop))
    k, run, first_loud = kc - 1, 0, kc - 1
    while k >= 0:
        if loud[k]:
            run, first_loud = 0, k
        else:
            run += 1
            if run >= need:
                break
        k -= 1
    if k < 0:
        return cut, 'unclear', None
    while k >= 0 and not loud[k]:
        k -= 1
    s0, b0 = t0 + (k + 1) * hop, t0 + first_loud * hop
    if s0 < word_start + 0.3:
        return cut, 'unclear', None
    return round(min(s0 + 0.8, b0 - 0.05), 3), 'moved', round(s0, 3)


def recut_one(a, st):
    """New article-end cut for a cut recording (dict), or None when the ending is not found again."""
    c, info = st['accepted']['candidate'], st['accepted']['info']
    aid = a['article_id']
    cp = RECUT_CACHE / f'{aid}.json'
    if cp.exists():
        d = jload(cp)
    else:
        need = info['cut_at_s'] + RECUT_AFTER_S
        audio, offs = _story_audio(c, need)
        ws = max(info['preamble_s'], info['cut_at_s'] - RECUT_BEFORE_S)
        we = min(len(audio) / SR, need)
        _, wl = transcribe(audio[int(ws * SR):int(we * SR)], word_ts=True)
        del audio
        d = {'ws': ws, 'we': we, 'offs': offs, 'wl': wl}
        RECUT_CACHE.mkdir(parents=True, exist_ok=True)
        jdump(d, cp)
    ws, offs, wl = d['ws'], d['offs'], [tuple(x) for x in d['wl']]
    story = story_text(a['text'])
    story_toks = content_tokens(story)
    end_toks, tail_toks = story_toks[-END_K:], story_toks[-TAIL_CHECK_K:]
    hv = header_vocab(a, c) | frozenset(_tok(w) for r in c['readers'] for w in words(r))
    toks = [_tok(w) for w, _, _ in wl]
    for h in align_end_candidates(wl, end_toks):
        e2 = extend_over_rest(wl, h['index'], article_rest(story, h['m']), hv)
        if not continues_article(wl, e2, h['m'], tail_toks, END_K):
            break
    else:
        return None
    closing = next((i for i in range(max(1, h['index'] - 10), e2 + 1)
                    if toks[i] == 'end' and _closing_confirmed(toks, i, hv)), None)
    if closing is not None:                        # 'End of The Repairman by Harry Harrison' matched the byline
        e2 = closing - 1
    t_end = ws + wl[e2][2]
    nxt = ws + wl[e2 + 1][1] if e2 + 1 < len(wl) else t_end + 1.0
    cut = round(min(t_end + 0.8, max(t_end + 0.15, nxt - 0.05)), 3)
    return {'cut_at_s': cut, 'story_end_s': round(t_end, 3), 'article_end_lcs': h['lcs'], 'offs': offs,
            'word_start_s': round(ws + wl[e2][1], 3), 'sections_used': max(1, sum(1 for o in offs if o < cut)),
            'article_end_text': ' '.join(w for w, _, _ in wl[max(0, e2 - 25):e2 + 1]),
            'after_cut_text': ' '.join(w for w, _, _ in wl[e2 + 1:e2 + 30]),
            'left_out_closing_line': closing is not None}


def stage_recut(args):
    """--dry: report only. Otherwise update the verify state of every recording whose end moved and rebuild its audio."""
    arts = {a['article_id']: a for a in jload(WORK / 'articles.json')}
    rows = []
    for p in sorted(STATE.glob('*.json')):
        st = jload(p)
        aid = st['article_id']
        if not (st.get('build') and st['build'].get('cut_at_article_end')):
            continue
        if args.ids and aid not in args.ids.split(','):
            continue
        a, info = arts[aid], st['accepted']['info']
        new = recut_one(a, st)
        if new is None:
            log(f'recut {aid}: ending not found again, first-pass cut kept')
            rows.append((aid, None))
            continue
        shift = new['story_end_s'] - info['story_end_s']
        moved = abs(shift) >= RECUT_MIN_SHIFT_S or new['left_out_closing_line']
        audio, _ = _story_audio(st['accepted']['candidate'], max(new['cut_at_s'], info['cut_at_s']) + 1.0)
        g_cut, guard, sp_end = guard_cut(audio, new['cut_at_s'], new['word_start_s'])
        if not moved:
            _, g_old, _ = guard_cut(audio, info['cut_at_s'], new['word_start_s'])
            if g_old != 'ok':
                moved, guard = True, f'first-pass cut {g_old}; ' + guard
        del audio
        new['cut_at_s'] = g_cut
        if sp_end is not None:                      # the stretched word end: the speech stopped at the pause
            new['story_end_s'] = min(new['story_end_s'], sp_end)
        new['sections_used'] = max(1, sum(1 for o in new['offs'] if o < g_cut))
        log(f'recut {aid} "{st["title"][:40]}": {"MOVED" if moved else "same "} {shift:+8.2f}s'
            f'  old_end={info["story_end_s"]} new_end={new["story_end_s"]} cut={new["cut_at_s"]} (was '
            f'{info["cut_at_s"]}) energy check: {guard}')
        log(f'    ART  : {" ".join(story_text(a["text"]).split()[-18:])}')
        log(f'    HEARD: ...{new["article_end_text"][-160:]}')
        log(f'    AFTER: {new["after_cut_text"][:120]}')
        rows.append((aid, moved))
        if not moved or args.dry:
            continue
        old = {k: info.get(k) for k in ('cut_at_s', 'story_end_s', 'article_end_lcs', 'sections_used')}
        n_story = info['story_word_count']
        info.update({k: v for k, v in new.items() if k not in ('left_out_closing_line', 'offs', 'word_start_s')})
        info.update(removed_after_article_end_s=round(info['recording_duration_s'] - new['cut_at_s'], 1),
                    duration_s_est=round(new['cut_at_s'], 1),
                    wpm=round(n_story / ((new['story_end_s'] - info['preamble_s']) / 60.0), 1),
                    end_refined={'first_pass': old, 'shift_s': round(shift, 2), 'energy_check': guard,
                                 'left_out_closing_line': new['left_out_closing_line']})
        st['build'] = build_audio(a, st['accepted']['candidate'], info)
        jdump(st, p)
        log(f'    rebuilt {st["build"]["audio_path"]} {st["build"]["duration_s"] / 60:.2f} min')
    n_moved = sum(1 for _, s in rows if s)
    log(f'recut: {len(rows)} cut recordings, {n_moved} moved, '
        f'{sum(1 for _, s in rows if s is None)} not found again{" (dry run)" if args.dry else ""}')


# ----------------------------------------------------------------------------- stage: build (manifest + README)
BINS = ((20, 30), (30, 45), (45, 60))


def _quality_counts():
    recs, arts = collections.Counter(), {}
    for split in SPLITS:
        with open(QDIR / f'QuALITY.v1.0.1.htmlstripped.{split}') as f:
            for line in f:
                r = json.loads(line)
                recs[split] += 1
                arts.setdefault(r['article_id'], (split, r['source']))
    return recs, arts


def _uniq(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def _story_entry(a, st):
    c, i, b = st['accepted']['candidate'], st['accepted']['info'], st['build']
    readers = _uniq(r for s in b['sections'] for r in s['readers'])
    dur = b['duration_s']
    cut = bool(b.get('cut_at_article_end'))
    end_s = i['story_end_s'] if cut else round(dur - i['epilogue_s'], 3)
    qs = a['questions']
    return {
        'story_id': a['article_id'],
        'title': a['title'], 'author': a['author'], 'year': a.get('year'),
        'split': a['split'],
        'quality_article_id': a['article_id'], 'gutenberg_url': a['url'],
        'librivox_project_id': c['lv_project_id'], 'librivox_title': c['lv_title'], 'librivox_url': c['lv_url'],
        'librivox_recording_kind': 'standalone' if c['kind'] == 'project' else 'section_of_collection',
        'archive_org_identifier': c['ia_identifier'],
        'archive_org_url': f'https://archive.org/details/{c["ia_identifier"]}',
        'reader': ', '.join(readers), 'readers': readers, 'solo_reader': len(readers) == 1,
        'dramatic_reading': bool(c.get('dramatic')),
        'duration_s': dur,
        'word_count': i['story_word_count'], 'article_word_count': a['word_count'],
        'audio_path': b['audio_path'], 'text_path': f'text/{a["article_id"]}.txt',
        'sample_rate': SR, 'channels': 1, 'sha256': b['sha256'], 'bytes': b['bytes'],
        'preamble_s': i['preamble_s'], 'epilogue_s': 0.0 if cut else i['epilogue_s'],
        'story_end_s': end_s,
        'cut_at_article_end': cut,
        'source_recording_duration_s': i['recording_duration_s'],
        'sections': [{'title': s['title'], 'archive_file': s['archive_file'], 'readers': s['readers'],
                      'start_s': s['start_s'], 'duration_s': s['duration_s']} for s in b['sections']],
        'verification': {
            'spot_check_window_s': i['spot_window_s'], 'spot_check_overlap': i['spot_overlap'],
            'spot_check_content_words': i['spot_n_content_tokens'],
            'opening_words_not_narrated': max(0, i.get('spot_story_offset_words') or 0),
            'article_end_located_in': 'final_50s' if not cut else 'full_recording',
            'article_end_lcs_of_30': i['article_end_lcs'],
            'cut_moved_by_second_pass_s': ((i.get('end_refined') or {}).get('shift_s', 0.0) if cut else None),
            'words_per_minute': i['wpm'],
            'section_start_overlaps': [s['overlap'] for s in i.get('section_checks', [])]},
        'n_questions': len(qs), 'n_hard': sum(q['hard'] for q in qs),
        'questions': [{'qid': q['qid'], 'question': q['question'], 'options': q['options'],
                       'answer_idx': q['answer_idx'], 'hard': q['hard']} for q in qs],
    }


def _stats(stories):
    ds = sorted(s['duration_s'] for s in stories)
    med = (ds[(len(ds) - 1) // 2] + ds[len(ds) // 2]) / 2 if ds else 0
    bins = {f'{lo}-{hi}min': sum(1 for d in ds if lo * 60 <= d < hi * 60 or (hi == 60 and d == 3600))
            for lo, hi in BINS}
    return {'n_stories': len(stories), 'n_questions': sum(s['n_questions'] for s in stories),
            'n_hard_questions': sum(s['n_hard'] for s in stories),
            'total_hours': round(sum(ds) / 3600, 2),
            'duration_min_s': ds[0] if ds else None, 'duration_median_s': round(med, 1),
            'duration_max_s': ds[-1] if ds else None, 'duration_bins': bins,
            'n_cut_at_article_end': sum(s['cut_at_article_end'] for s in stories),
            'n_solo_reader': sum(s['solo_reader'] for s in stories),
            'n_distinct_readers': len({r for s in stories for r in s['readers']}),
            'n_train_split': sum(s['split'] == 'train' for s in stories),
            'n_dev_split': sum(s['split'] == 'dev' for s in stories)}


def _funnel(arts, cands, states):
    recs, qarts = _quality_counts()
    arts_by = {a['article_id']: a for a in arts}
    n_cand = sum(1 for aid in arts_by if cands.get(aid))
    verified = [st for st in states.values() if st.get('status') == 'verified']
    reasons = collections.Counter()
    art_fail = collections.Counter()
    for st in states.values():
        for at in st.get('attempts', []):
            if at.get('status') == 'rejected':
                reasons[re.sub(r':.*', '', at.get('reason', '?'))] += 1
        if st.get('status') == 'all_candidates_rejected':
            art_fail[re.sub(r':.*', '', st['attempts'][-1].get('reason', '?'))] += 1
    in_range = [st for st in verified if st.get('build') and MIN_S <= st['build']['duration_s'] <= MAX_S]
    short = sum(1 for st in verified if (st.get('build') or {}).get('duration_s', st['accepted']['info']
                ['duration_s_est']) < MIN_S)
    return {
        'quality_records_train_dev': sum(recs.values()),
        'quality_unique_articles_train_dev': len(qarts),
        'gutenberg_articles': len(arts_by),
        'gutenberg_questions': sum(len(a['questions']) for a in arts),
        'articles_with_librivox_candidate': n_cand,
        'candidate_recordings': sum(len(cands.get(aid, [])) for aid in arts_by),
        'articles_processed': len(states),
        'articles_verified': len(verified),
        'articles_verified_in_20_60min': len(in_range),
        'articles_verified_shorter_than_20min': short,
        'articles_verified_longer_than_60min': len(verified) - len(in_range) - short,
        'articles_all_candidates_rejected': sum(st.get('status') == 'all_candidates_rejected' for st in states.values()),
        'articles_no_librivox_match': len(arts_by) - n_cand,
        'candidate_rejections_by_reason': dict(reasons.most_common()),
        'article_failures_by_last_reason': dict(art_fail.most_common()),
    }


def stage_build(args):
    arts = jload(WORK / 'articles.json')
    cands = jload(WORK / 'candidates.json')
    states = {p.stem: jload(p) for p in sorted(STATE.glob('*.json'))}
    by_id = {a['article_id']: a for a in arts}
    stories = []
    for aid, st in states.items():
        b = st.get('build')
        if st.get('status') != 'verified' or not b or not (MIN_S <= b['duration_s'] <= MAX_S):
            continue
        p = OUTDIR / b['audio_path']
        if not p.exists() or p.stat().st_size != b['bytes']:
            log(f'build: skipping {aid}: audio missing or size changed')
            continue
        stories.append(_story_entry(by_id[aid], st))
    stories.sort(key=lambda s: int(s['story_id']))
    seen = {}
    for s_ in stories:                      # one recording must never serve two stories
        for sec in s_['sections']:
            key = (s_['archive_org_identifier'], sec['archive_file'])
            if key in seen:
                raise SystemExit(f'build: {key} used by both {seen[key]} and {s_["story_id"]}')
            seen[key] = s_['story_id']
    if args.pilot and args.limit:
        stories = stories[:args.limit]
    (OUTDIR / 'text').mkdir(exist_ok=True)
    for s in stories:
        tp = OUTDIR / s['text_path']
        txt = by_id[s['story_id']]['text']
        if not tp.exists() or tp.read_text() != txt:
            tmp = tp.with_suffix('.tmp')
            tmp.write_text(txt)
            os.replace(tmp, tp)
    stats = _stats(stories)
    funnel = _funnel(arts, cands, states)
    status = 'final' if args.final else ('pilot' if args.pilot else 'draft')
    manifest = {
        'name': 'LongNat', 'version': '1.0', 'status': status,
        'description': (f'Natural long-form narrated audio ({_fmt_min(stats["duration_min_s"] or 0)}-'
                        f'{_fmt_min(stats["duration_max_s"] or 0)} min per recording, public-domain LibriVox human '
                        'narrations) of '
                        'Project Gutenberg short stories from QuALITY v1.0.1, with QuALITY human-written '
                        '4-option multiple-choice questions. Evaluation only.'),
        'audio_format': '16 kHz mono 16-bit FLAC',
        'answer_idx': '0-based index into options (QuALITY gold_label - 1)',
        'hard': 'QuALITY "difficult" flag',
        'stats': stats, 'funnel': funnel, 'stories': stories,
    }
    jdump(manifest, OUTDIR / 'manifest.json')
    readme = render_readme(manifest)
    tmp = OUTDIR / 'README.md.tmp'
    tmp.write_text(readme)
    os.replace(tmp, OUTDIR / 'README.md')
    lines = [f'{sha256sum(OUTDIR / rel)}  {rel}' for rel in
             [s['audio_path'] for s in stories] + [s['text_path'] for s in stories] + ['manifest.json', 'README.md']]
    tmp = OUTDIR / 'SHA256SUMS.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    os.replace(tmp, OUTDIR / 'SHA256SUMS')
    log(f'build ({status}): {stats["n_stories"]} stories, {stats["n_questions"]} questions '
        f'({stats["n_hard_questions"]} hard), {stats["total_hours"]} h, bins {stats["duration_bins"]}')


def _fmt_min(s):
    return f'{s / 60:.1f}'


def render_readme(m):
    st, fu, stories = m['stats'], m['funnel'], m['stories']
    rej = '\n'.join(f'| {k.replace("_", " ")} | {v} |' for k, v in fu['candidate_rejections_by_reason'].items()) \
        or '| (none) | 0 |'
    bins = '\n'.join(f'| {k.replace("min", " min")} | {v} | '
                     f'{sum(s["n_questions"] for s in stories if _in_bin(s["duration_s"], k))} |'
                     for k, v in st['duration_bins'].items())
    status_line = {'pilot': 'PILOT subset (the full set replaces this manifest).', 'draft': 'Draft.',
                   'final': 'Final. The question set is frozen; later changes go in an addendum file.'}[m['status']]
    return f"""# LongNat: natural long-form narrated audio with human-written multiple-choice questions

Status: {status_line}

LongNat pairs **natural, human-narrated long audio** ({_fmt_min(st['duration_min_s'] or 0)} to {_fmt_min(st['duration_max_s'] or 0)} minutes per recording) with **human-written
4-option multiple-choice questions**. Each item is a public-domain LibriVox volunteer narration of a Project
Gutenberg short story that appears in QuALITY v1.0.1 (train and dev splits), together with that article's
QuALITY questions.

- {st['n_stories']} recordings, {st['total_hours']} hours in total; duration min / median / max =
  {_fmt_min(st['duration_min_s'] or 0)} / {_fmt_min(st['duration_median_s'] or 0)} / {_fmt_min(st['duration_max_s'] or 0)} min
- {st['n_questions']} questions, of which {st['n_hard_questions']} carry QuALITY's `difficult` flag
- {st['n_distinct_readers']} distinct readers; {st['n_solo_reader']} of {st['n_stories']} recordings are read by a single person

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
`{{qid, question, options[4], answer_idx (0-3), hard}}`.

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
| QuALITY v1.0.1 train+dev, unique articles | {fu['quality_unique_articles_train_dev']} |
| ... of which from Project Gutenberg | {fu['gutenberg_articles']} |
| ... with at least one LibriVox candidate (title + author) | {fu['articles_with_librivox_candidate']} |
| ... with a candidate that passed verification | {fu['articles_verified']} |
| ... and 20-60 min long | {fu['articles_verified_in_20_60min']} |

Verified but outside 20-60 min: {fu['articles_verified_shorter_than_20min']} shorter, \
{fu['articles_verified_longer_than_60min']} longer.

Candidate rejections by reason (one article can have several candidates):

| reason | candidates |
|---|---|
{rej}

## Duration bins

| bin | recordings | questions |
|---|---|---|
{bins}

{_bins_note(st)}

## Caveats

- **Read speech.** The audio is literary text read aloud by volunteers, not spontaneous or conversational
  speech. {_readers_note(m)}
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
"""


def _readers_note(m):
    S = m['stories']
    multi = [s for s in S if not s['solo_reader']]
    drama = sum(bool(s['dramatic_reading']) for s in S)
    if not multi:
        note = 'Every recording has a single reader'
    elif all(len(sec['readers']) == 1 for s in multi for sec in s['sections']):
        note = (f'The {len(multi)} recording{"s" if len(multi) > 1 else ""} with more than one reader change'
                f'{"" if len(multi) > 1 else "s"} reader between sections')
    else:
        note = f'{len(multi)} of the {len(S)} recordings have more than one reader'
    return note + ('; none is a dramatic (multi-voice) reading.' if not drama else
                   f'; {drama} {"is a dramatic reading" if drama == 1 else "are dramatic readings"}.')


def _bins_note(st):
    note = f"The longest recording is {_fmt_min(st['duration_max_s'] or 0)} min."
    empty = [k.replace('min', ' min') for k, v in st['duration_bins'].items() if v == 0]
    if empty:
        note += (f" The {' and '.join(empty)} bin{'s are' if len(empty) > 1 else ' is'} empty: the audio stops where "
                 f"the QuALITY article stops (at most about 6,100 words), and at these readers' speaking rates no "
                 f"article takes that long to read.")
    return note


def _in_bin(d, key):
    lo, hi = (int(x) for x in key.replace('min', '').split('-'))
    return lo * 60 <= d < hi * 60 or (hi == 60 and d == 3600)


# ----------------------------------------------------------------------------- stage: ext (45-60 min add-on)
EXT_OUTDIR = WORK / 'out' / 'longnat_ext'
EXT_MIN_S, EXT_MAX_S = 45 * 60, 60 * 60
EXT_TAIL_S, EXT_WIN_S = 90.0, 100.0


def decode_flac(path):
    import numpy as np
    p = run_retry([ffmpeg_exe(), '-nostdin', '-v', 'error', '-i', str(path), '-f', 's16le', '-'], capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.int16)


def _sentence_final(w):
    return re.search(r'[.!?][\'"’”)\]]*$', w.strip()) is not None


def _sentence_start(w):
    """The word can open a sentence (capital or digit, after any opening quote): 'Go to hell!' followed by 'screamed'
    is not a sentence end."""
    w = re.sub(r'^[\'"‘“(\[—–-]+', '', w.strip())
    return bool(w) and (w[0].isupper() or w[0].isdigit())


def _pause_cut(wl, i):
    """Cut point in the pause after word i (the rule used for the article-end cut)."""
    t_end = wl[i][2]
    nxt = wl[i + 1][1] if i + 1 < len(wl) else t_end + 1.0
    return min(t_end + 0.8, max(t_end + 0.15, nxt - 0.05))


def _closing_confirmed(toks, i, hv):
    """Token i starts LibriVox closing lines: a disclaimer word, or 'End of' / 'read by' followed by the title,
    author, reader or a section word ('End of section 3', 'End of The Frozen Planet by Keith Laumer')."""
    if _strong_trigger(toks, i):
        return True
    if not _closing_start(toks, i):
        return False
    if any(_strong_trigger(toks, j) for j in range(i + 1, min(len(toks), i + 20))):
        return True
    nxt = [t for t in toks[i + 2:i + 10] if t and t not in STOP]
    hdr = sum(1 for t in nxt if _is_header(t, hv))
    return hdr >= 2 and hdr >= len(nxt) - 1


def _find_closing(wl, hv, max_from_end=60.0):
    toks = [_tok(w) for w, _, _ in wl]
    t_last = wl[-1][2] if wl else 0.0
    for i in range(1, len(wl)):
        if t_last - wl[i][1] <= max_from_end and _closing_confirmed(toks, i, hv):
            return i
    return None


def _sentence_cut(wl, t0, limit, hv):
    """Last sentence-final word whose pause cut falls at or before `limit`, outside LibriVox lines."""
    toks = [_tok(w) for w, _, _ in wl]
    bad = [False] * len(wl)
    for i in range(len(wl)):
        if _closing_confirmed(toks, i, hv):
            for j in range(i, min(len(wl), i + 25)):
                bad[j] = True
    best = None
    for i in range(len(wl)):
        if _sentence_final(wl[i][0]) and not bad[i] and t0 + _pause_cut(wl, i) <= limit:
            best = i
    return best


def _same_story_sections(a, c):
    """How many of the candidate's sections, from the first, narrate this story. When sections carry story titles,
    they must carry this one ('The Repairman, Part 2' counts, 'Toy Shop' does not); generic titles all count."""
    from rapidfuzz import fuzz
    tn = norm_title(a['title'])

    def is_story(t):
        b = section_base_title(norm_title(t), a)
        return bool(tn) and (b == tn or tn in b or fuzz.ratio(b, tn) >= 92)

    secs = c['sections']
    if not is_story(secs[0]['title']):
        return len(secs)
    n = 0
    while n < len(secs) and is_story(secs[n]['title']):
        n += 1
    return n


EXT_SCAN_CHUNK_S = 300.0
EXT_FILE_START_S, EXT_FILE_END_S = 90.0, 60.0
SECTION_WORDS = {'chapter', 'chapters', 'part', 'parts', 'section', 'sections', 'book', 'installment', 'episode'}


def _quiet_point(audio, t, win=3.0):
    """The quietest 100 ms within +-win s of t: a chunk boundary that does not split a word."""
    import numpy as np
    t0 = max(0.0, t - win)
    db = _frame_db(audio, t0, t + win, hop=0.1)
    return round(t0 + (int(np.argmin(db)) + 0.5) * 0.1, 3) if len(db) else t


def _scan_words(audio, t0, t1, chunk=EXT_SCAN_CHUNK_S):
    """Whisper words (word, start, end) in seconds of `audio` (int16) over [t0, t1], transcribed in ~5 min chunks that
    start and end at quiet points."""
    import numpy as np
    wl, a = [], t0
    while a < t1 - 0.5:
        b = t1 if t1 - a <= 1.5 * chunk else _quiet_point(audio, a + chunk)
        _, w = transcribe(audio[int(a * SR):int(b * SR)].astype(np.float32) / 32768.0, word_ts=True)
        wl += [(x, round(a + ws, 3), round(a + we, 3)) for x, ws, we in w]
        a = b
    return wl


LV_OPENERS = {'this', 'is', 'a', 'an', 'recording', 'recordings', 'all', 'are', 'in', 'the', 'for', 'more',
              'information', 'or', 'to', 'please', 'and'}


def _utterance_start(wl, j, max_back=6, gap=0.35):
    """First word of the LibriVox line holding trigger word j ('This recording is in the public domain'): walks back
    only over the words such lines open with, never across a sentence end or a pause (unpunctuated story text right
    before the line stays out of it)."""
    k = j
    while (k > 0 and j - k < max_back and _tok(wl[k - 1][0]) in LV_OPENERS and not _sentence_final(wl[k - 1][0])
           and wl[k][1] - wl[k - 1][2] < gap):
        k -= 1
    return k


def _block_start(wl, toks, i, title_start=False):
    """First word of a LibriVox line whose trigger is word i. 'End of' / 'And of' open the line themselves (with a
    repeated 'end' before them: 62139 has 'could I end End of section 17'); a title line ('Princess and the Physicist
    by ...') takes its 'End of the' along; other triggers start where their line starts."""
    if toks[i] in ('end', 'and') and i + 1 < len(toks) and toks[i + 1] == 'of':
        k = i
        while k > 0 and i - k < 2 and toks[k - 1] == 'end':
            k -= 1
        return k
    if title_start:
        k = i
        while k > 0 and i - k < 4 and toks[k - 1] in ('end', 'and', 'of', 'the', 'a', 'an'):
            k -= 1
        return k
    return _utterance_start(wl, i)


def _title_toks(a):
    return frozenset(_tok(w) for w in words(a['title'])) - STOP - {''}


def _title_closing(toks, i, title_toks):
    """'End of <the story's title> ...': a closing line even when the rest does not pass the header test (a reader
    can name the wrong author: 63899's reader says 'The Giant's Return by Jerome Bixby', the story is Abernathy's)."""
    if not title_toks or toks[i] != 'end' or i + 1 >= len(toks) or toks[i + 1] != 'of':
        return False
    nxt = [t for t in toks[i + 2:i + 9] if t and t not in STOP][:4]
    hits = sum(1 for t in nxt if t in title_toks or (len(t) >= 4 and any(_feq(t, h) for h in title_toks)))
    return hits >= min(2, len(title_toks))


def _is_title_tok(t, title_toks):
    return t in title_toks or (len(t) >= 4 and any(_feq(t, h) for h in title_toks))


def _title_by(toks, i, title_toks, hv):
    """Token i starts the story's title followed by 'by' and a name ('Princess and the Physicist by Evelyn E. Smith'):
    a spoken LibriVox line even when Whisper mishears its opening 'End of' (51126: 'And of Princess and ...')."""
    if not title_toks or not _is_title_tok(toks[i], title_toks) or (i > 0 and _is_title_tok(toks[i - 1], title_toks)):
        return False
    j, hits = i, 0
    while j < len(toks) and j < i + 12 and toks[j] != 'by':
        if _is_title_tok(toks[j], title_toks):
            hits += 1
        elif toks[j] and toks[j] not in STOP:
            return False
        j += 1
    if j >= len(toks) or toks[j] != 'by' or hits < min(2, len(title_toks)):
        return False
    nxt = [t for t in toks[j + 1:j + 4] if t and t not in STOP]
    return bool(nxt) and nxt[0] not in HEADER_WORDS and _is_header(nxt[0], hv)


def _misheard_end_of(wl, toks, i, title_toks):
    """'And of <the story's title>' opening an utterance: Whisper's rendering of a spoken 'End of <title>'."""
    if toks[i] != 'and' or i + 1 >= len(toks) or toks[i + 1] != 'of':
        return False
    if i > 0 and not _sentence_final(wl[i - 1][0]) and wl[i][1] - wl[i - 1][2] < 0.35:
        return False
    return _title_closing(['end', 'of'] + toks[i + 2:i + 9], 0, title_toks)


def _lv_blocks(wl, hv, title_toks=frozenset(), gap=20.0):
    """Spoken LibriVox lines in a transcript: [first word, last confirmed word] index pairs, merged when < gap s apart."""
    toks = [_tok(w) for w, _, _ in wl]
    blocks = []
    for i in range(len(wl)):
        by = False
        if (_closing_confirmed(toks, i, hv) or _title_closing(toks, i, title_toks)
                or _misheard_end_of(wl, toks, i, title_toks) or (by := _title_by(toks, i, title_toks, hv))):
            if blocks and wl[i][1] - wl[blocks[-1][1]][1] <= gap:
                blocks[-1][1] = i
            else:
                blocks.append([_block_start(wl, toks, i, title_start=by), i])
    return blocks, toks


def _classify_block(wl, toks, b0, b1, offs, n_all, n_files):
    """Where a block of LibriVox lines sits in the continuation:
    section_start / section_end: at the start or end of one of the story's section files (expected between parts);
    chapter_boundary: inside a file, no LibriVox statement, a chapter/part word ('End of chapter 3');
    story_end: at the end of the story's last file, or anywhere else (the story is over; something else may follow)."""
    t_first, t_last = wl[b0][1], wl[b1][2]
    kf = max(k for k in range(len(offs)) if offs[k] <= t_first + 1e-6)
    f_end = offs[kf + 1] if kf + 1 < len(offs) else n_all
    if kf >= 1 and t_first - offs[kf] <= EXT_FILE_START_S:
        return 'section_start'
    if f_end - t_last <= EXT_FILE_END_S:
        return 'section_end' if kf + 1 < n_files else 'story_end'
    if not any(_strong_trigger(toks, i) for i in range(b0, b1 + 1)) and \
            any(toks[i] in SECTION_WORDS for i in range(b0, min(len(toks), b1 + 6))):
        return 'chapter_boundary'
    return 'story_end'


def _story_closing_at(toks, i, hv, title_toks=frozenset()):
    """Token i opens a closing line that ends the story itself ('End of The Repairman by Harry Harrison'), not a part
    of it ('End of section 5', 'End of chapter 3', 'End of The Repairman, part 1')."""
    if not (i + 1 < len(toks) and toks[i + 1] == 'of' and (toks[i] == 'end' or (toks[i] == 'and' and i == 0))):
        return False                                  # 'And of <title>' right after the article: Whisper's 'End of'
    if not ((toks[i] == 'end' and _closing_confirmed(toks, i, hv))
            or _title_closing(['end', 'of'] + toks[i + 2:i + 9], 0, title_toks)):
        return False
    return not any(t in SECTION_WORDS for t in toks[i + 2:i + 8])


def ext_one(a, s, c, after_article=''):
    """One continuation recording, or (skip_reason, detail)."""
    import numpy as np
    ident = c['ia_identifier']
    hv0 = header_vocab(a, c) | frozenset(_tok(w) for r in s['readers'] for w in words(r))
    at = [_tok(w) for w in after_article.split()]
    tt = _title_toks(a)
    if any(_story_closing_at(at, i, hv0, tt) for i in range(min(3, len(at)))):
        return 'article_is_the_whole_story', {'heard_after_article_end': after_article[:120]}
    ia = ia_meta(ident)
    n_story_secs = _same_story_sections(a, c)
    if n_story_secs < len(s['sections']):
        raise RuntimeError(f'{s["story_id"]}: main-set sections fail the same-story title test')
    c = dict(c, sections=c['sections'][:n_story_secs])          # never continue into another story's sections
    files = [pick_file(ia, x['file_name'], x['listen_url']) for x in c['sections']]
    if [f['name'] for f in files[:len(s['sections'])]] != [x['archive_file'] for x in s['sections']]:
        raise RuntimeError(f'{s["story_id"]}: section files differ from the main set')
    lens = [parse_len(f.get('length')) or float(x['playtime']) for f, x in zip(files, c['sections'])]
    if sum(lens) < EXT_MIN_S + 10:
        return 'full_narration_shorter_than_45min', {'full_narration_s': round(sum(lens), 1)}
    starts = [sum(lens[:k]) for k in range(len(lens))]
    n_sec = max(len(s['sections']), sum(1 for s0 in starts if s0 < EXT_MAX_S))
    new = sorted({r for x in c['sections'][:n_sec] for r in x['readers']} - set(s['readers']))
    if new:
        return 'continuation_read_by_another_reader', {'other_readers': new}
    pcs = [decode(fetch_full(ident, f), fmt='s16le') for f in files[:n_sec]]
    offs = [sum(len(q) for q in pcs[:k]) / SR for k in range(n_sec)]
    audio = np.concatenate(pcs)
    del pcs
    n_all = len(audio) / SR
    main_pcm = decode_flac(OUTDIR / s['audio_path'])
    n0 = len(main_pcm) - int(0.03 * SR) - 2
    if n0 <= 0 or len(audio) < len(main_pcm) or not np.array_equal(main_pcm[:n0], audio[:n0]):
        raise RuntimeError(f'{s["story_id"]}: decoded sections do not reproduce the main-set audio')
    del main_pcm
    hv = hv0 | header_vocab(a, c)
    t_art = s['story_end_s']
    t_scan = round(min(n_all, EXT_MAX_S + 1.5), 3)
    cache = WORK / 'tmp' / 'ext_scan' / f'{s["story_id"]}.json'
    key = {'t_art': t_art, 't_scan': t_scan, 'files': [f['name'] for f in files[:n_sec]], 'model': WHISPER_MODEL}
    cached = jload(cache) if cache.exists() else None
    if cached and cached.get('key') == key:
        wl = [tuple(x) for x in cached['wl']]
    else:
        wl = _scan_words(audio, t_art, t_scan)         # the whole continuation, heard once
        cache.parent.mkdir(parents=True, exist_ok=True)
        jdump({'key': key, 'wl': wl}, cache)
    if not wl:
        return 'no_speech_after_article_end', None
    blocks, toks = _lv_blocks(wl, hv, tt)
    events, end_b = [], None
    for b0, b1 in blocks:
        kind = _classify_block(wl, toks, b0, b1, offs, n_all, len(files))
        events.append({'t_s': wl[b0][1], 'kind': kind,
                       'words': ' '.join(w for w, _, _ in wl[b0:max(b1 + 1, b0 + 12)])[:200]})
        if kind == 'story_end':
            end_b = b0
            break
    if end_b is None and t_scan >= n_all - 0.01:      # heard to the end of the story's last file
        for i in range(max(1, len(wl) - 4), len(wl) - 1):
            if (toks[i] == 'end' and toks[i + 1] == 'of' and n_all - wl[i][1] <= EXT_FILE_END_S
                    and _sentence_final(wl[i - 1][0])):
                end_b = i                             # 'End of' and then nothing: a closing line Whisper cut short
                events.append({'t_s': wl[i][1], 'kind': 'story_end', 'words': ' '.join(w for w, _, _ in wl[i:])})
                break
    tail2 = None
    if end_b is None and t_scan >= n_all - 0.01 and n_all - wl[-1][2] >= 3.0:
        # Whisper can drop the last seconds of a long chunk: hear the untranscribed end of the last file on its own.
        # It must open with a closing line, so no story words can hide between the last word and the closing.
        t0 = round(wl[-1][2] + 0.05, 3)
        _, tw = transcribe(audio[int(t0 * SR):].astype(np.float32) / 32768.0, word_ts=True)
        tw = [(x, round(t0 + w0, 3), round(t0 + w1, 3)) for x, w0, w1 in tw]
        tt2 = [_tok(x) for x, _, _ in tw]
        tail2 = ' '.join(x for x, _, _ in tw)
        if any(_closing_confirmed(tt2, k, hv) or _title_closing(tt2, k, tt) or _misheard_end_of(tw, tt2, k, tt)
               or _title_by(tt2, k, tt, hv) for k in range(min(3, len(tw)))):
            end_b = len(wl)
            events.append({'t_s': tw[0][1], 'kind': 'story_end',
                           'words': (tail2[:160] + ' (heard on a second pass over the untranscribed end of the '
                                     'last file)')})
            wl = wl + tw
            toks = toks + tt2
    for j in range(len(wl) - 1):                      # untranscribed stretches (Whisper often skips LibriVox lines)
        g0, g1 = wl[j][2], wl[j + 1][1]
        if g1 - g0 < 8.0 or (end_b is not None and j + 1 > end_b):
            continue
        kf = max(k for k in range(len(offs)) if offs[k] <= g0 + 1e-6)
        f_end = offs[kf + 1] if kf + 1 < len(offs) else n_all
        at_edge = ((kf + 1 < len(offs) and g1 >= offs[kf + 1] - 1.0) or f_end - g0 <= EXT_FILE_END_S
                   or (kf >= 1 and g0 - offs[kf] <= EXT_FILE_START_S))
        events.append({'t_s': round(g0, 3), 'kind': 'gap_at_section_boundary' if at_edge else 'gap_inside_file',
                       'words': f'{g1 - g0:.1f} s without words, then: ' + ' '.join(w for w, _, _ in wl[j + 1:j + 13])})
    events.sort(key=lambda e: e['t_s'])

    def text(i0, i1):
        return ' '.join(w for w, _, _ in wl[max(0, i0):max(0, i1)])

    res = None
    if end_b is not None:
        i = end_b - 1
        if i < 0 or wl[i][2] <= t_art + 1.0:
            return 'article_is_the_whole_story', {'heard_after_article_end': text(0, 20)}
        cut = round(_pause_cut(wl, i), 3)
        if cut <= EXT_MAX_S:
            g, status, s0 = guard_cut(audio, cut, wl[i][1])
            if status == 'unclear':
                return 'story_end_not_in_a_clear_pause', {'t_s': cut, 'end_text': text(i - 12, i + 1)}
            res = dict(rule='story_end', cut=g, narr_end=round(min(wl[i][2], s0 or wl[i][2]), 3), energy=status,
                       end_text=text(i - 25, i + 1), removed_text=text(i + 1, i + 40)[:300])
    if res is None:
        if n_sec == len(files) and n_all <= EXT_MAX_S:
            return 'closing_lines_not_heard', {'tail_text': text(len(wl) - 40, len(wl)),
                                               'untranscribed_end_s': round(n_all - wl[-1][2], 2),
                                               'second_pass_over_end': tail2}
        bad = [False] * len(wl)
        for b0, b1 in blocks:
            for j in range(b0, min(len(wl), b1 + 25)):
                bad[j] = True
        tried = 0
        for i in range(len(wl) - 1, -1, -1):
            if tried >= 8:
                break
            if ((end_b is not None and i >= end_b) or bad[i] or not _sentence_final(wl[i][0])
                    or (i + 1 < len(wl) and not _sentence_start(wl[i + 1][0])) or _pause_cut(wl, i) > EXT_MAX_S):
                continue
            tried += 1
            g, status, s0 = guard_cut(audio, round(_pause_cut(wl, i), 3), wl[i][1])
            if status != 'unclear' and g <= EXT_MAX_S:
                res = dict(rule='sentence_boundary_before_60min', cut=g, energy=status,
                           narr_end=round(min(wl[i][2], s0 or wl[i][2]), 3),
                           end_text=text(i - 25, i + 1), removed_text=text(i + 1, i + 40)[:300])
                break
        if res is None:
            return 'no_clear_sentence_boundary_before_60min', None
    if res['cut'] < EXT_MIN_S:
        return 'continuation_ends_before_45min', {'would_end_s': res['cut']}
    pcm = audio[:int(round(res['cut'] * SR))].copy()
    del audio
    fade = int(0.03 * SR)
    pcm[-fade:] = (pcm[-fade:].astype(np.float32) * np.linspace(1.0, 0.0, fade)).astype(np.int16)
    (EXT_OUTDIR / 'audio').mkdir(parents=True, exist_ok=True)
    out = EXT_OUTDIR / 'audio' / f'{a["article_id"]}.flac'
    write_flac(pcm, out)
    dur = round(len(pcm) / SR, 3)
    secs = []
    for k, (f, x) in enumerate(zip(files[:n_sec], c['sections'][:n_sec])):
        if offs[k] >= dur:
            break
        end_k = offs[k + 1] if k + 1 < n_sec else n_all
        secs.append({'title': x['title'], 'archive_file': f['name'], 'readers': x['readers'],
                     'start_s': round(offs[k], 3), 'duration_s': round(min(end_k, dur) - offs[k], 3)})
    drop = ('duration_s', 'sha256', 'bytes', 'audio_path', 'sections', 'epilogue_s', 'story_end_s',
            'cut_at_article_end', 'verification', 'n_questions', 'n_hard', 'questions')
    e = {k: v for k, v in s.items() if k not in drop}
    e.update({'duration_s': dur, 'audio_path': f'audio/{out.name}', 'sha256': sha256sum(out),
              'bytes': out.stat().st_size, 'article_end_s': s['story_end_s'], 'main_set_duration_s': s['duration_s'],
              'continuation_s': round(dur - s['story_end_s'], 3), 'narration_end_s': res['narr_end'],
              'end_rule': res['rule'], 'epilogue_s': 0.0, 'sections': secs,
              'verification': {**s['verification'], 'first_part_identical_to_main_set': True,
                               'continuation_transcribed_s': [t_art, t_scan],
                               'librivox_lines_in_continuation': events,
                               'end_text_heard': res['end_text'], 'removed_after_end_text': res['removed_text'],
                               'end_energy_check': res['energy']},
              'n_questions': s['n_questions'], 'n_hard': s['n_hard'], 'questions': s['questions']})
    return e, None


def _med(xs):
    xs = sorted(xs)
    return round((xs[(len(xs) - 1) // 2] + xs[len(xs) // 2]) / 2, 1) if xs else None


def stage_ext(args):
    """LongNat-ext: the same stories and questions, audio continued past the article end (see render_ext_readme)."""
    main_path = OUTDIR / 'manifest.json'
    main = jload(main_path)
    if main.get('status') != 'final':
        raise SystemExit('ext: the main set must be final first')
    arts = {a['article_id']: a for a in jload(WORK / 'articles.json')}
    only = set(args.ids.split(',')) if args.ids else None
    stories, skipped = [], collections.defaultdict(list)
    n_cut = 0
    for s in main['stories']:
        if not s['cut_at_article_end']:
            continue                                  # the recording already ends where the story ends
        n_cut += 1
        if only and s['story_id'] not in only:
            continue
        st = jload(STATE / f'{s["story_id"]}.json')
        t_start = time.time()
        e, detail = ext_one(arts[s['story_id']], s, st['accepted']['candidate'],
                            after_article=st['accepted']['info'].get('after_cut_text') or '')
        log(f'ext {s["story_id"]}: {time.time() - t_start:.0f} s')
        if isinstance(e, str):
            skipped[e].append({'story_id': s['story_id'], **(detail or {})})
            log(f'ext {s["story_id"]}: skipped ({e}) {detail or ""}')
            continue
        log(f'ext {s["story_id"]}: {e["duration_s"] / 60:.1f} min ({e["end_rule"]}), article part '
            f'{e["article_end_s"] / 60:.1f} min | ...{e["verification"]["end_text_heard"][-80:]} || '
            f'{e["verification"]["removed_after_end_text"][:60]}')
        stories.append(e)
    stories.sort(key=lambda x: int(x['story_id']))
    (EXT_OUTDIR / 'text').mkdir(parents=True, exist_ok=True)
    for x in stories:
        tp = EXT_OUTDIR / x['text_path']
        tmp = tp.with_suffix('.tmp')
        tmp.write_text((OUTDIR / x['text_path']).read_text())
        os.replace(tmp, tp)
    ds = [x['duration_s'] for x in stories]
    cs = [x['continuation_s'] for x in stories]
    stats = {'n_stories': len(stories), 'n_questions': sum(x['n_questions'] for x in stories),
             'n_hard_questions': sum(x['n_hard'] for x in stories), 'total_hours': round(sum(ds) / 3600, 2),
             'duration_min_s': min(ds) if ds else None, 'duration_median_s': _med(ds),
             'duration_max_s': max(ds) if ds else None,
             'continuation_min_s': min(cs) if cs else None, 'continuation_median_s': _med(cs),
             'continuation_max_s': max(cs) if cs else None,
             'n_end_story_end': sum(x['end_rule'] == 'story_end' for x in stories),
             'n_end_sentence_boundary_before_60min': sum(x['end_rule'] != 'story_end' for x in stories),
             'n_solo_reader': sum(x['solo_reader'] for x in stories),
             'end_gap_min_s': min((round(x['duration_s'] - x['narration_end_s'], 3) for x in stories), default=None),
             'end_gap_max_s': max((round(x['duration_s'] - x['narration_end_s'], 3) for x in stories), default=None),
             'n_cut_moved_by_energy_check': sum(x['verification']['end_energy_check'] == 'moved' for x in stories),
             'n_end_second_pass': sum(any('second pass' in e['words'] for e in x['verification']
                                          ['librivox_lines_in_continuation']) for x in stories)}
    funnel = {'main_set_stories': len(main['stories']), 'main_set_cut_at_article_end': n_cut,
              'included': len(stories), 'skipped_by_reason': {k: len(v) for k, v in skipped.items()},
              'skipped': dict(skipped)}
    manifest = {
        'name': 'LongNat-ext', 'version': '1.0', 'status': 'add-on',
        'base_set': f'LongNat {main["version"]} ({main["status"]})', 'base_manifest_sha256': sha256sum(main_path),
        'description': ('Add-on to LongNat: the same stories, questions and readers, with the audio continued past '
                        'the QuALITY article end into the rest of the same narration (to the story end or the last '
                        'sentence boundary before 60 min). Questions cover only the article part (up to '
                        'article_end_s). Evaluation only.'),
        'audio_format': '16 kHz mono 16-bit FLAC',
        'answer_idx': '0-based index into options (QuALITY gold_label - 1)',
        'hard': 'QuALITY "difficult" flag',
        'stats': stats, 'funnel': funnel, 'stories': stories}
    jdump(manifest, EXT_OUTDIR / 'manifest.json')
    tmp = EXT_OUTDIR / 'README.md.tmp'
    tmp.write_text(render_ext_readme(manifest))
    os.replace(tmp, EXT_OUTDIR / 'README.md')
    lines = [f'{sha256sum(EXT_OUTDIR / rel)}  {rel}' for rel in
             [x['audio_path'] for x in stories] + [x['text_path'] for x in stories] + ['manifest.json', 'README.md']]
    tmp = EXT_OUTDIR / 'SHA256SUMS.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    os.replace(tmp, EXT_OUTDIR / 'SHA256SUMS')
    log(f'ext: {stats["n_stories"]} stories, {stats["n_questions"]} questions, {stats["total_hours"]} h, '
        f'skipped {funnel["skipped_by_reason"]}')


REVIEWED_GAPS = {'61097': 23.5, '62139': 8.7}   # re-transcribed on their own during review: the same story's narration


def _n(k, one, many):
    return f'{k} {one if k == 1 else many}'


def _gaps_note(m):
    g = sorted((x['story_id'], e['t_s']) for x in m['stories'] for e in x['verification']['librivox_lines_in_continuation']
               if e['kind'] == 'gap_inside_file')
    unreviewed = [sid for sid, _ in g if sid not in REVIEWED_GAPS]
    if unreviewed:
        raise SystemExit(f'ext README: gap_inside_file in {unreviewed} not reviewed')
    if not g:
        return 'No such stretch was found inside a file.'
    ids = ', '.join(sorted({sid for sid, _ in g}))
    return (f"The {_n(len(g), 'stretch', 'stretches')} inside a file ({ids}) were transcribed again on their own; "
            f"{'it is' if len(g) == 1 else 'each is'} the same story's narration, which Whisper had skipped.")


EXT_REASONS = {'article_is_the_whole_story': "the QuALITY article already reaches the story's end",
               'full_narration_shorter_than_45min': 'full narration shorter than 45 min',
               'continuation_read_by_another_reader': 'continuation read by another reader',
               'continuation_ends_before_45min': 'story ends before 45 min',
               'story_end_not_in_a_clear_pause': 'story end not in a clear pause',
               'closing_lines_not_heard': "closing line not heard at the end of the story's last file",
               'no_clear_sentence_boundary_before_60min': 'no clear sentence boundary before 60 min',
               'no_speech_after_article_end': 'no speech after the article end'}


def render_ext_readme(m):
    st, fu = m['stats'], m['funnel']
    skipped = '\n'.join(f'| {EXT_REASONS.get(k, k.replace("_", " "))} | {v} |'
                        for k, v in fu['skipped_by_reason'].items()) or '| (none) | 0 |'
    n_sec_pass, n_moved = st['n_end_second_pass'], st['n_cut_moved_by_energy_check']
    return f"""# LongNat-ext: 45-60 minute continuation add-on to LongNat

Status: separate add-on to {m['base_set']}. It is not part of the main set, and the main set does not depend on it.
Base set: the LongNat manifest with SHA-256 `{m['base_manifest_sha256']}`.

LongNat-ext holds longer versions of {st['n_stories']} LongNat recordings, so that 45-60 minute audio can be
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

- {st['n_stories']} recordings, {st['total_hours']} hours; duration min / median / max =
  {_fmt_min(st['duration_min_s'] or 0)} / {_fmt_min(st['duration_median_s'] or 0)} / {_fmt_min(st['duration_max_s'] or 0)} min
- continuation after the article's last word: min / median / max =
  {_fmt_min(st['continuation_min_s'] or 0)} / {_fmt_min(st['continuation_median_s'] or 0)} / {_fmt_min(st['continuation_max_s'] or 0)} min
- {st['n_questions']} questions ({st['n_hard_questions']} with QuALITY's `difficult` flag), identical to the
  LongNat questions for these stories (same `qid`s)
- {st['n_end_story_end']} recordings end where the story ends; {st['n_end_sentence_boundary_before_60min']} are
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
    {_gaps_note(m)}
  - `end_text_heard` and `removed_after_end_text`: the words heard just before the end, and the words removed
    after it.
  - `end_energy_check`: the loudness check on the cut (`ok` or `moved`).

## How it was built

1. **Candidates.** The LongNat stories cut at the article end ({fu['main_set_cut_at_article_end']} of
   {fu['main_set_stories']}), whose full LibriVox narration runs on after the article.
2. **Same reader.** The continuation uses the same LibriVox recording. A story is skipped if any file needed
   for the continuation is read by someone who does not already read in the LongNat recording.
3. **End.** The whole continuation, from the article's last word to 60:00 (or to the end of the story's last
   file), is transcribed with Whisper (small.en, on CPU), and every spoken LibriVox line in it is located.
   - Lines where one of the story's own section files ends or the next one begins (the closings and headers
     between parts of the same story) stay in the audio, as they do in LongNat's multi-section recordings.
   - A closing line anywhere else, or at the end of the story's last file, is the end of the story. The audio
     ends in the pause after the story's last word, before the closing line (`end_rule: story_end`,
     `epilogue_s` = 0). When the transcript stops before the end of the story's last file, that last stretch is
     transcribed again on its own, and it must open with a closing line ({_n(n_sec_pass, 'recording', 'recordings')}).
   - If the story goes on past 60:00, the audio ends in the pause after the last sentence that ends before
     60:00: a word ending in ".", "!" or "?" and followed by a word that opens a new sentence
     (`end_rule: sentence_boundary_before_60min`). The cut is never inside spoken LibriVox lines.
   - The loudness check used for LongNat's cuts then confirms that each cut lies in a pause
     ({_n(n_moved, 'cut was', 'cuts were')} moved back into the pause before the next utterance). The audio ends
     {st['end_gap_min_s'] or 0:.2f}-{st['end_gap_max_s'] or 0:.2f} s after the last word, with a 30 ms fade-out.
4. **Selection.** Recordings shorter than 45 minutes after step 3 are skipped, as are stories whose QuALITY
   article already reaches the story's end (the narration after the article is a different story) and stories
   whose end could not be placed in a clear pause.
5. **Check.** The sections are decoded exactly as for LongNat, and the first part of each recording is
   compared with the LongNat audio sample by sample.

Skipped stories by reason:

| reason | stories |
|---|---|
{skipped}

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
"""


# ----------------------------------------------------------------------------- stage: push
def stage_push(args):
    """rsync the selected files to --to (host:path or a local path), manifest last via tmp+mv, verify sha256."""
    dest = args.to
    remote = ':' in dest and not dest.startswith('/')
    host, path = dest.split(':', 1) if remote else (None, dest)
    ssh = (args.ssh or 'ssh').split()
    od = Path(args.outdir) if args.outdir else OUTDIR
    sums = [ln.split('  ', 1) for ln in (od / 'SHA256SUMS').read_text().splitlines() if ln.strip()]
    rels = [r for _, r in sums]

    def sh(cmd, ok=(0,), **kw):
        """Run one command; on a dropped or refused ssh session (the shared ControlMaster can refuse new
        sessions while others are open: ssh rc 255, rsync rc 12/255) wait and retry the same call, sequentially.
        Never opens a new login: the ssh command given is reused as is."""
        log('  $ ' + ' '.join(cmd))
        for k in range(10):
            r = run_retry(cmd, **kw)
            if r.returncode in ok:
                return r
            if not remote or r.returncode not in (12, 255) or k == 9:
                err = (getattr(r, 'stderr', '') or '')
                raise SystemExit(f'push: command failed (rc={r.returncode}): {" ".join(cmd)}\n{err}')
            log(f'  session refused or dropped (rc={r.returncode}); retry {k + 1} in {20 * (k + 1)} s')
            time.sleep(20 * (k + 1))

    if args.manifest_only:
        keep = {'manifest.json', 'README.md'}
        sums = [(h, r) for h, r in sums if r in keep]
        rels = [r for _, r in sums]
    payload = [r for r in rels if r != 'manifest.json'] + (['SHA256SUMS'] if not args.manifest_only else [])
    lst = TMPDIR / 'push_files.txt'
    lst.write_text('\n'.join(payload) + '\n')
    # A destination that already carries a *_READY flag is a delivered, frozen set (the evaluated set is pinned by its
    # manifest hash): never write into it again. Changes go to a new directory or an addendum file.
    if remote:
        r = sh(ssh + [host, f'ls -d {path}/*_READY 2>/dev/null; true'], capture_output=True, text=True)
        flags = r.stdout.split()
    else:
        flags = [str(p) for p in Path(path).glob('*_READY')]
    if flags:
        raise SystemExit(f'push: {dest} already has {flags}: it is a delivered, frozen set; nothing was written')
    if remote:
        sh(ssh + [host, f'mkdir -p {path}'])
        sh(['rsync', '-a', '--partial', '-e', ' '.join(ssh), f'--files-from={lst}', f'{od}/', f'{host}:{path}/'])
        sh(['rsync', '-a', '-e', ' '.join(ssh), str(od / 'manifest.json'), f'{host}:{path}/.manifest.json.tmp'])
        sh(ssh + [host, f'mv -f {path}/.manifest.json.tmp {path}/manifest.json'])
        check = '\n'.join(f'{h}  {r}' for h, r in sums)
        cmd = ssh + [host, f'cd {path} && sha256sum -c --quiet -']
        r = sh(cmd, ok=(0, 1), input=check + '\n', text=True, capture_output=True)
        if r.returncode != 0:
            raise SystemExit(f'push: checksum verification FAILED at {dest}:\n{r.stdout}{r.stderr}')
        log(f'push: {len(sums)} files verified at {dest}')
        if args.flag:
            sh(ssh + [host, f'touch {path}/{args.flag}'])
    else:
        Path(path).mkdir(parents=True, exist_ok=True)
        sh(['rsync', '-a', f'--files-from={lst}', f'{od}/', f'{path}/'])
        sh(['cp', str(od / 'manifest.json'), f'{path}/.manifest.json.tmp'])
        os.replace(f'{path}/.manifest.json.tmp', f'{path}/manifest.json')
        bad = [r for h, r in sums if sha256sum(Path(path) / r) != h]
        if bad:
            raise SystemExit(f'push: checksum verification FAILED at {dest}: {bad}')
        log(f'push: {len(sums)} files verified at {dest}')



if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--ids', default='', help='comma-separated article_ids (verify only these)')
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--final', action='store_true')
    ap.add_argument('--to', default='', help='push destination: host:path or local path')
    ap.add_argument('--ssh', default='', help='ssh command used for rsync -e and remote commands')
    ap.add_argument('--flag', default='', help='file to touch at the destination after verification')
    ap.add_argument('--manifest-only', action='store_true', help='push only manifest.json + README.md')
    ap.add_argument('--outdir', default='', help='push: directory to push (default: the main LongNat build)')
    ap.add_argument('--dry', action='store_true', help='recut: report only')
    args = ap.parse_args()
    globals()['stage_' + args.stage](args)
