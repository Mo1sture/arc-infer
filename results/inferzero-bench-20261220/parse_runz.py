#!/usr/bin/env python3
# parse_runz.py — extract the measurement lines from inferzero runz logs (lane tool, committed for re-parse provenance).
# Usage: python3 parse_runz.py <log-file> [<log-file> ...]
# Prints one CSV row per log with: file, load_ms, ssd_fill_gb, ssd_fill_s,
#   pp_runs (run:ms:tok/s triplets), pp_mean_warm (mean of runs >=1), tg_agg_ms, tg_agg_tps,
#   tg_step_min/med/max_ms, tg_steady_tps (=1000/median), cold_excl_tps (engine's own note),
#   weights_mb_per_token, weights_gbps, gen_hits, gen_misses, routing_ms, ple_ms, first_step_ms.
import re, sys, statistics

RE_PP      = re.compile(r'pp(\d+) run (\d+):\s*([\d.]+) ms\s*->\s*([\d.]+) tokens/s')
RE_TG      = re.compile(r'tg(\d+):\s*([\d.]+) ms\s*->\s*([\d.]+) tokens/s')
RE_STEPS   = re.compile(r'tg steps: min ([\d.]+), median ([\d.]+), max ([\d.]+) ms')
RE_FIRST8  = re.compile(r'first 8:\s*([\d. ]+)')
RE_LOAD    = re.compile(r'load (\d+) ms')
RE_FILL    = re.compile(r'cache filled from the SSD:\s*([\d.]+) GB in ([\d.]+) s')
RE_COLDX   = re.compile(r'without it:\s*([\d.]+) tokens/s')
RE_FIRSTST = re.compile(r'the first step took ([\d.]+) ms')
RE_WREAD   = re.compile(r'weights read:\s*(\d+) MB per token,\s*([\d.]+) GB/s')
RE_EXP     = re.compile(r'experts: generation (\d+) hits / (\d+) misses')
RE_HOST    = re.compile(r'host: routing reads (\d+) ms.*?PLE rows (\d+) ms')
RE_GENLINE = re.compile(r'(generation:.*)')          # E-arm / MTP lines (free-form, kept raw)
RE_ACCEPT  = re.compile(r'(\d+ drafts.*?accepted.*)')

def parse(path):
    txt = open(path, encoding='utf-8', errors='replace').read()
    out = {'file': path}
    pp = {}
    for m in RE_PP.finditer(txt):
        n, run, ms, tps = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
        pp.setdefault(n, {})[run] = (ms, tps)
    if pp:
        n = sorted(pp, key=int)[-1]  # the bench-pp size in play
        out['pp_size'] = n
        out['pp_runs'] = ';'.join(f'{r}:{ms:.1f}ms:{tps:.1f}' for r, (ms, tps) in sorted(pp[n].items()))
        warm = [tps for r, (ms, tps) in pp[n].items() if r >= 1]
        out['pp_mean_warm'] = f'{statistics.mean(warm):.2f}' if warm else ''
        out['pp_best'] = f'{max(tps for _, tps in pp[n].values()):.1f}'
    m = RE_TG.search(txt)
    if m:
        out['tg_size'] = m.group(1)
        out['tg_agg_ms'] = m.group(2)
        out['tg_agg_tps'] = m.group(3)
    m = RE_STEPS.search(txt)
    if m:
        out['tg_step_min'], out['tg_step_med'], out['tg_step_max'] = m.groups()
        out['tg_steady_tps'] = f'{1000.0/float(m.group(2)):.2f}'
    m = RE_FIRST8.search(txt)
    if m:
        vals = [float(x) for x in m.group(1).split()]
        out['tg_first8'] = m.group(1).strip()
        if vals:
            out['first_step_ms'] = f'{vals[0]:.1f}'
    m = RE_LOAD.search(txt)
    if m: out['load_ms'] = m.group(1)
    m = RE_FILL.search(txt)
    if m: out['ssd_fill_gb'], out['ssd_fill_s'] = m.group(1), m.group(2)
    m = RE_COLDX.search(txt)
    if m: out['cold_excl_tps'] = m.group(1)
    m = RE_FIRSTST.search(txt)
    if m: out['first_step_ms_engine_note'] = m.group(1)
    m = RE_WREAD.search(txt)
    if m: out['weights_mb_per_token'], out['weights_gbps'] = m.group(1), m.group(2)
    m = RE_EXP.search(txt)
    if m: out['gen_hits'], out['gen_misses'] = m.group(1), m.group(2)
    m = RE_HOST.search(txt)
    if m: out['routing_reads_ms'], out['ple_rows_ms'] = m.group(1), m.group(2)
    gens = RE_GENLINE.findall(txt)
    if gens: out['gen_lines_raw'] = ' | '.join(g.strip()[:160] for g in gens[-3:])
    acc = RE_ACCEPT.findall(txt)
    if acc: out['mtp_accept_raw'] = acc[-1][:160]
    return out

FIELDS = ['file','pp_size','pp_runs','pp_mean_warm','pp_best','tg_size','tg_agg_ms','tg_agg_tps',
          'tg_step_min','tg_step_med','tg_step_max','tg_steady_tps','first_step_ms','first_step_ms_engine_note',
          'cold_excl_tps','load_ms','ssd_fill_gb','ssd_fill_s','weights_mb_per_token','weights_gbps',
          'gen_hits','gen_misses','routing_reads_ms','ple_rows_ms','gen_lines_raw','mtp_accept_raw']

if __name__ == '__main__':
    rows = [parse(p) for p in sys.argv[1:]]
    print(','.join(FIELDS))
    for r in rows:
        print(','.join(str(r.get(f, '')).replace(',', ';') for f in FIELDS))