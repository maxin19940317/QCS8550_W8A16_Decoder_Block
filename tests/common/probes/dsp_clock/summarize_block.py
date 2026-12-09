"""汇总一次 sysMon 采样里“忙碌”样本的时钟：MPPS 高于阈值的样本才算（DSP 空闲和推送文件的时段不算）。
用法：summarize_block.py <post_processed_metrics.csv> [MPPS 阈值，默认 50]
输出每个时钟列在忙碌样本上的加权均值、最小、最大，以及 Q6 与总线时钟取值的时间占比。"""
import csv
import sys
from collections import defaultdict

COLUMNS = ('Effec Q6 Freq', 'QDSP6 clk', 'Measured BIMC', 'Bus Clk vote', 'Thermal Q6 throttle', 'User Q6 Clock Limit',
           'MPPS (MPackets', 'HVX MPPS')


def column(header, prefix):
    return next(i for i, name in enumerate(header) if name.strip().startswith(prefix))


def main(path, threshold):
    rows = list(csv.reader(open(path)))
    header = rows[0]
    period, mpps = column(header, 'Sampling period'), column(header, 'MPPS (MPackets')
    cols = {name: column(header, name) for name in COLUMNS}
    busy_ms = idle_ms = 0.0
    sums, low, high = defaultdict(float), {}, {}
    share = {'QDSP6 clk': defaultdict(float), 'Measured BIMC': defaultdict(float)}
    for row in rows[1:]:
        weight = float(row[period])
        if float(row[mpps]) <= threshold:
            idle_ms += weight
            continue
        busy_ms += weight
        for name, i in cols.items():
            value = float(row[i])
            sums[name] += weight * value
            low[name] = min(low.get(name, value), value)
            high[name] = max(high.get(name, value), value)
        for name in share:
            share[name][round(float(row[cols[name]]))] += weight
    print('busy_s=%.1f idle_s=%.1f (MPPS > %g)' % (busy_ms / 1000, idle_ms / 1000, threshold))
    if not busy_ms:
        return 1
    print('column\tmean\tmin\tmax')
    for name in COLUMNS:
        print('%s\t%.1f\t%.1f\t%.1f' % (name, sums[name] / busy_ms, low[name], high[name]))
    for name, table in share.items():
        print('%s share: %s' % (name, ', '.join('%d MHz %.1f%%' % (v, 100 * w / busy_ms)
                                                 for v, w in sorted(table.items(), key=lambda kv: -kv[1])[:6])))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 50.0))
