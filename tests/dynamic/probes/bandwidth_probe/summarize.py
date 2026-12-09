"""把每个模式的探针报告和 sysMon CSV 合成一张表；只取计时区间内部（两端各去掉 0.5 s）的采样。"""
import csv
import re
import sys
from pathlib import Path

HZ = 19200000.0


def column(header, prefix):
    return next(i for i, name in enumerate(header) if name.strip().startswith(prefix))


def main(out):
    print('mode\tprobe\tsamples\twindow_s\tread_GBps\twrite_GBps\tq6_MHz\tbus_MHz')
    for report in sorted(Path(out).glob('*/report.txt')):
        mode = report.parent.name
        line = report.read_text().strip()
        found = re.search(r'start=(\d+) end=(\d+)', line)
        if not found:
            print(mode, line, sep='\t')
            continue
        start, end = int(found.group(1)) + int(0.5 * HZ), int(found.group(2)) - int(0.5 * HZ)
        rows = list(csv.reader(open(report.parent / 'sysmon' / 'post_processed_metrics.csv')))
        header = rows[0]
        period, stamp = column(header, 'Sampling period'), column(header, 'Raw Timestamp')
        want = [column(header, p) for p in ('AXI_RD_BW', 'AXI_WR_BW', 'QDSP6 clk', 'Measured BIMC')]
        total, sums, count = 0.0, [0.0] * len(want), 0
        for row in rows[1:]:
            if start <= int(row[stamp].strip(), 16) <= end:
                weight = float(row[period])
                total += weight
                count += 1
                for k, i in enumerate(want):
                    sums[k] += weight * float(row[i])
        probe = re.sub(r'^RESULT | start=.*$', '', line)
        if not total:
            print(mode, probe, 0, sep='\t')
            continue
        read, write, q6, bus = (s / total for s in sums)
        print(mode, probe, count, '%.1f' % (total / 1000), '%.2f' % (read / 1000), '%.2f' % (write / 1000),
              '%.0f' % q6, '%.0f' % bus, sep='\t')


if __name__ == '__main__':
    main(sys.argv[1])
