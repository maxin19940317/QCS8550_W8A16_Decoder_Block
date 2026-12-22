#!/usr/bin/env python3
"""Compare contiguous raw integer tensors. Exit 0 if identical, 1 if mismatch, 2 on bad input."""
import argparse
import json
import struct
from pathlib import Path


def compare(ref, cand, dtype, endian):
    fmt = {'u8':'B','i8':'b','u16':'H','i16':'h','i32':'i','u32':'I','i64':'q','u64':'Q'}[dtype]
    fmt = ('<' if endian == 'little' else '>') + fmt
    width = struct.calcsize(fmt)
    a, b = Path(ref).read_bytes(), Path(cand).read_bytes()
    if len(a) != len(b) or not a or len(a) % width:
        raise ValueError('nonempty equal byte lengths divisible by dtype width required')
    count, mismatches, max_abs, total, first, worst = len(a)//width, 0, 0, 0, None, None
    for i, ((x,), (y,)) in enumerate(zip(struct.iter_unpack(fmt,a),struct.iter_unpack(fmt,b))):
        d = abs(y-x)
        if d:
            mismatches += 1
            if first is None: first = {'index':i,'reference':x,'candidate':y}
            if d > max_abs: max_abs, worst = d, {'index':i,'reference':x,'candidate':y}
            total += d
    return dict(dtype=dtype, endian=endian, count=count, mismatches=mismatches,
                mismatch_ratio=mismatches/count,max_abs_code_error=max_abs,mean_abs_code_error=total/count,
                first_mismatch=first,worst_mismatch=worst,identical=mismatches==0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference'); p.add_argument('candidate')
    p.add_argument('--dtype',required=True,choices=['u8','i8','u16','i16','i32','u32','i64','u64'])
    p.add_argument('--endian',required=True,choices=['little','big'])
    a=p.parse_args()
    try: r=compare(a.reference,a.candidate,a.dtype,a.endian)
    except (ValueError,OSError) as e: p.error(str(e))
    print(json.dumps(r,indent=2)); return 0 if r['identical'] else 1

if __name__=='__main__': raise SystemExit(main())
