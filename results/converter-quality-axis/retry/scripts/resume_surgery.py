#!/usr/bin/env python3
"""resume_surgery.py — incident recovery state surgery (pre-positioned).
Rewinds s_leg 72->53: windows 53-71 were skipped by the 32s-cycle arg-parse
crash loop (environment failure, never processed — NOT legitimate skips).
Reloads the at_42 bank (C=84,992 = 50.0%) and arms the stall guard."""
import json, time
P = '~/models/converter/t2r/state.json'
s = json.load(open(P))
# bank identity (c_leg is NOT a state key — the bank truth is c_leg_start + the file)
assert s.get('load_file', '').endswith('imatrix_t2r.gguf.at_42'), \
    f"unexpected load_file {s.get('load_file')} — inspect state before surgery"
assert s.get('c_leg_start') == 84992, \
    f"unexpected c_leg_start {s.get('c_leg_start')} — inspect state before surgery"
s.update(s_leg=53,
         load_file='~/models/converter/t2r/imatrix_t2r.gguf.at_42',
         c_leg_start=84992, relaunches=0, stall_relaunches=0,
         child_pid=None, child_start=None, done=False)
s['resume_note'] = ('incident-gpu-wedge 2026-12-11: s_leg 72->53 (w53-71 were '
                    'crash-loop artifacts, never processed); load at_42 (C=84992); '
                    'stall guard armed; surgery at ' +
                    time.strftime('%FT%TZ', time.gmtime()))
json.dump(s, open(P, 'w'), indent=1)
print('surgery ok: s_leg=%d load=%s stall_guard=armed' % (s['s_leg'], s['load_file'].split('/')[-1]))
