#!/usr/bin/env python3
"""Independent per-column statistics; total only with explicit source."""
import argparse
import csv
import math
import statistics
from pathlib import Path


def summarize(values, hz):
    values = sorted(values)
    ms = 1000 / hz
    return [v * ms for v in (values[0], statistics.median(values),
                              values[math.ceil(0.95 * len(values)) - 1], values[-1])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--frequency-hz', type=float, required=True)
    p.add_argument('--rep-min', type=int)
    p.add_argument('--kv-length', type=int)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--total-column', help='Measured full-call ticks column')
    g.add_argument('--exclusive', help='Comma-separated complete, mutually exclusive wall intervals; caller verifies semantics')
    a = p.parse_args()
    if not math.isfinite(a.frequency_hz) or a.frequency_hz <= 0:
        p.error('frequency must be finite and positive')
    try:
        with a.file.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t')
            fields = reader.fieldnames or []
            if not fields or len(set(fields)) != len(fields) or any(not k for k in fields):
                raise ValueError('invalid or duplicate TSV headers')
            if a.rep_min is not None and 'rep' not in fields:
                raise ValueError('--rep-min requires rep column')
            if a.kv_length is not None and 'L' not in fields:
                raise ValueError('--kv-length requires L column')
            cols = [k for k in fields if k not in ('rep', 'L')]
            if not cols:
                raise ValueError('no timer columns')
            rows = []
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f'wrong column count at line {reader.line_num}')
                if a.rep_min is not None and int(row['rep']) < a.rep_min:
                    continue
                if a.kv_length is not None and int(row['L']) != a.kv_length:
                    continue
                parsed = {k: int(row[k]) for k in cols}
                if any(v < 0 for v in parsed.values()):
                    raise ValueError(f'negative ticks at line {reader.line_num}')
                rows.append(parsed)
            if not rows:
                raise ValueError('no selected samples')
        total = None
        if a.total_column:
            if a.total_column not in cols:
                raise ValueError('unknown total column')
            total = [r[a.total_column] for r in rows]
        elif a.exclusive:
            exclusive = [s.strip() for s in a.exclusive.split(',')]
            if len(set(exclusive)) != len(exclusive) or any(k not in cols for k in exclusive):
                raise ValueError('unknown or duplicate exclusive columns')
            total = [sum(r[k] for k in exclusive) for r in rows]
        print(f'# n={len(rows)}; frequency={a.frequency_hz:g} Hz; unit=ms; p95=nearest-rank')
        print('# Columns are independently summarized; do not add p50 values.')
        print('field\tmin_ms\tp50_ms\tp95_ms\tmax_ms')
        for k in cols:
            print(k + '\t' + '\t'.join(f'{v:.6f}' for v in summarize([r[k] for r in rows], a.frequency_hz)))
        if total is not None:
            print('# Total source: ' + (a.total_column or 'user-declared exclusive intervals: ' + a.exclusive))
            print('FULL_CALL\t' + '\t'.join(f'{v:.6f}' for v in summarize(total, a.frequency_hz)))
        else:
            print('# FULL_CALL omitted: no explicit total source.')
    except (OSError, ValueError, OverflowError) as e:
        p.error(str(e))


if __name__ == '__main__':
    main()
