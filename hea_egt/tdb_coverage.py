"""Which binary pairs of the benchmark elements have assessed Redlich-Kister
parameters (FCC_A1, BCC_A2, LIQUID, B2) in the MatCalc open databases."""
import json, itertools, collections, sys, os, io, contextlib
from pycalphad import Database
from tdb_loader import clean

TDB = os.path.join('external_data', 'tdb')
FILES = ['mc_ni_v2036.tdb', 'mc_fe_v2062.tdb', 'mc_al_v2037.tdb']
rows = json.load(open('results/large_benchmark_M1@0.5@-2000@7.4.json'))['results']
pair_count = collections.Counter()
elems = collections.Counter()
for r in rows:
    els = sorted(e.upper() for e in r['comp'])
    elems.update(els)
    for a, b in itertools.combinations(els, 2):
        pair_count[(a, b)] += 1

have = collections.defaultdict(set)   # (a,b) -> {"FCC@ni", ...}
for f in FILES:
    with contextlib.redirect_stderr(io.StringIO()):
        db = Database(clean(os.path.join(TDB, f)))
    tag = f.split('_')[1]
    for p in db._parameters.all():
        if p['parameter_type'] != 'L': continue
        ph = p['phase_name']
        if ph not in ('FCC_A1', 'BCC_A2', 'LIQUID', 'HCP_A3'): continue
        subl = p['constituent_array'][0]
        rest = p['constituent_array'][1:]
        if len(subl) != 2: continue
        if rest and not all(len(s) == 1 and str(list(s)[0]) == 'VA' for s in rest): continue
        a, b = sorted(str(s) for s in subl)
        have[(a, b)].add(f'{ph.split("_")[0]}@{tag}')

tot = sum(pair_count.values())
cov_fb = sum(n for k, n in pair_count.items() if any(t.startswith('FCC') for t in have[k]) and any(t.startswith('BCC') for t in have[k]))
print(f'alloys {len(rows)}, distinct pairs {len(pair_count)}, pair-occurrences {tot}')
print(f'pair-occurrences with BOTH FCC and BCC assessed L: {cov_fb}/{tot} = {100*cov_fb/tot:.1f}%')
print('\nmissing FCC or BCC (most frequent first):')
for k, n in pair_count.most_common():
    t = have[k]
    if not (any(x.startswith('FCC') for x in t) and any(x.startswith('BCC') for x in t)):
        print(f'  {k[0]}-{k[1]:3s} n={n:3d}  have={sorted(t)}')
json.dump({f'{a}-{b}': sorted(have[(a, b)]) for (a, b) in pair_count}, open('results/tdb_coverage.json', 'w'), indent=1)
