"""把每个模式的时钟探针报告和 sysMon CSV 合成一张表；只取计时区间内部（两端各去掉 0.5 s）的采样。
列：HAP 查询的核心时钟（MHz，三次）、pcycles 实测核心频率（MHz，全程与后半程）、sysMon 的 Q6 与总线（BIMC）时钟
（MHz，加权均值与最小、最大）。"""
import csv
import re
import sys
from pathlib import Path

HZ = 19200000.0


def column(header, prefix):
    return next(i for i, name in enumerate(header) if name.strip().startswith(prefix))


def main(out):
    print('mode\tvote_rc\tdcvs\thap_core_MHz\thap_hmx_MHz\tpcycle_MHz\tpcycle_half2_MHz\tsamples\tq6_MHz\tq6_min\tq6_max\t'
          'bus_MHz\tbus_min\tbus_max')
    for report in sorted(Path(out).glob('*/report.txt')):
        mode = report.parent.name
        line = report.read_text().strip()
        found = re.search(r'start=(\d+) end=(\d+)', line)
        if not found:
            print(mode, line, sep='\t')
            continue
        field = dict(re.findall(r'(\w+)=(\S+)', line))
        hap = '/'.join('%.0f' % (int(v) / 1e6) for v in field['core_hz'].split(','))
        hmx = '/'.join('%.0f' % (int(v) / 1e6) for v in field['hmx_clk_hz'].split(','))
        start, end = int(found.group(1)) + int(0.5 * HZ), int(found.group(2)) - int(0.5 * HZ)
        rows = list(csv.reader(open(report.parent / 'sysmon' / 'post_processed_metrics.csv')))
        header = rows[0]
        period, stamp = column(header, 'Sampling period'), column(header, 'Raw Timestamp')
        want = [column(header, p) for p in ('QDSP6 clk', 'Measured BIMC')]
        total, sums, count = 0.0, [0.0, 0.0], 0
        low, high = [1e18, 1e18], [0.0, 0.0]
        for row in rows[1:]:
            if start <= int(row[stamp].strip(), 16) <= end:
                weight = float(row[period])
                total += weight
                count += 1
                for k, i in enumerate(want):
                    value = float(row[i])
                    sums[k] += weight * value
                    low[k], high[k] = min(low[k], value), max(high[k], value)
        head = (mode, field['vote_rc'], field['dcvs_enabled'], hap, hmx, field['pcycle_mhz'], field['pcycle_mhz_half2'])
        if not total:
            print(*head, 0, sep='\t')
            continue
        print(*head, count, '%.0f' % (sums[0] / total), '%.0f' % low[0], '%.0f' % high[0],
              '%.0f' % (sums[1] / total), '%.0f' % low[1], '%.0f' % high[1], sep='\t')


if __name__ == '__main__':
    main(sys.argv[1])
