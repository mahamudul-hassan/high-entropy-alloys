import sys, re, traceback
from pycalphad import Database

# MatCalc-specific lines pycalphad does not understand
DROP = re.compile(r'^\s*(REFERENCE_ELEMENT|ADD_COMPOSITION_SET|ATTACH_CONTRIBUTION|CREATE_NEW_PHASE)\b', re.I)

def clean(path):
    txt = open(path, encoding='latin-1').read().replace('\r\n', '\n')
    # drop MatCalc-only commands (statement ends at '!')
    out, skip = [], False
    for line in txt.split('\n'):
        if not skip and DROP.match(line):
            skip = '!' not in line
            continue
        if skip:
            skip = '!' not in line
            continue
        out.append(line)
    txt = '\n'.join(out)
    # drop HMVA (vacancy enthalpy) and SE (MatCalc-only) parameters
    txt = re.sub(r'PARAMETER\s+(HMVA|SE)\([^!]*!', '', txt, flags=re.I)
    # known typos in MatCalc release files
    txt = txt.replace('6000.00.00', '6000.00')
    txt = re.sub(r'G\((\w+);', r'G(\1,', txt)          # G(G_PHASE;FE:..  -> G(G_PHASE,FE:..
    txt = re.sub(r'6000\.00\s+N\$', '6000.00  N', txt)  # stray '$' after N
    txt = re.sub(r'(\d)\s+273\s+\+', r'\1 +', txt)      # '273.00 273 +46000' duplicate T
    txt = re.sub(r'6000\.00\s+N\s*;\s*6000\.00\s+N', '6000.00  N', txt)
    txt = re.sub(r'REF:\s+', 'REF:', txt)
    txt = re.sub(r'REF:test koze10', 'REF:koze10', txt, flags=re.I)
    # a keyword that starts a new statement while the previous one lacks its '!'
    KW = re.compile(r'^\s*(PARAMETER|PARAM|PHASE|FUNCTION|CONSTITUENT|CONST|TYPE_DEFINITION|ELEMENT)\b', re.I)
    out, open_stmt = [], False
    for line in txt.split('\n'):
        code = line.split('$')[0] if line.lstrip().startswith('$') else line
        if KW.match(code) and open_stmt:
            out.append('!')
        out.append(line)
        if code.strip() and not line.lstrip().startswith('$'):
            open_stmt = not code.rstrip().endswith('!') and (open_stmt or bool(KW.match(code)) or True)
            if '!' in code:
                open_stmt = code.rsplit('!', 1)[1].strip() != ''
    txt = '\n'.join(out)
    # strip reference list after the last parameter block
    for marker in ('LIST_OF_REFERENCES', '\nA00201-0'):
        i = txt.find(marker)
        if i > 0: txt = txt[:i]
    txt = re.sub(r'(CONSTITUENT[^!>]*?)>\s*>>\s*\d+\s*!', r'\1!', txt)  # misplaced '> >> n'
    return txt

if __name__ == '__main__':
  for p in sys.argv[1:]:
    try:
        db = Database(clean(p))
        print(f'OK {p}: {len(db.elements)} el, {len(db.phases)} phases, {len(db._parameters)} params')
    except Exception as e:
        print(f'FAIL {p}: {type(e).__name__}: {str(e)[:400]}')
