"""把每个模式的探针报告和 sysMon CSV 合成一张表；只取计时区间内部（两端各去掉 0.5 s）的采样。"""
import csv
import re
import sys
from pathlib import Path

HZ = 19200000.0


def column(header, prefix):
    return next(i for i, name in enumerate(header) if name.strip().startswith(prefix))


def sysmon_hvx_active_cycles(path, start, end):
    if not path.is_file():
        return None

    active_cycles = total_cycles = sample_count = event_sample_count = 0
    period_ms = 0.0
    with path.open(newline='') as source:
        reader = csv.DictReader(source)
        period_key = next(name for name in reader.fieldnames if name.strip().startswith('Sampling period'))
        for row in reader:
            timestamp = int(row['Raw Timestamp'].strip(), 16)
            if not start <= timestamp <= end:
                continue
            sample_count += 1
            period_ms += float(row[period_key])
            total_cycles += int(row['pcycles'])
            for index in range(8):
                event = row.get('PMU_%d_Num' % index, '').strip()
                if event and int(event, 16) == 0x100:
                    active_cycles += int(row['PMU_%d_Val' % index])
                    event_sample_count += 1
                    break

    if not sample_count:
        raise ValueError('%s: no raw PMU samples align to the measurement window' % path)
    if event_sample_count not in (0, sample_count):
        raise ValueError('%s: SysMon event 0x100 is missing from some aligned samples' % path)
    if not event_sample_count:
        return None
    if total_cycles <= 0:
        raise ValueError('%s: Pcycles is zero in the measurement window' % path)
    if period_ms <= 0:
        raise ValueError('%s: sampling period is zero in the measurement window' % path)
    return active_cycles, total_cycles, period_ms


def main(out):
    print('mode\tprobe\tsamples\twindow_s\tread_GBps\twrite_GBps\tq6_MHz\tbus_MHz\tq6_load_MCPS'
          '\thmx_active_MCPS\thmx_util_pct\thvx_active_est_MCPS\thvx_util_pct'
          '\tsysmon_hvx_event_id\tsysmon_hvx_active_MCPS\tsysmon_hvx_active_cycles\tpcycles_total'
          '\tsysmon_hvx_active_over_pcycles_pct')
    for report in sorted(Path(out).glob('*/report.txt')):
        mode = report.parent.name
        line = report.read_text().strip()
        found = re.search(r'start=(\d+) end=(\d+)', line)
        if not found:
            print(mode, line, sep='\t')
            continue
        start, end = int(found.group(1)) + int(0.5 * HZ), int(found.group(2)) - int(0.5 * HZ)
        pmu_dir = report.parent / 'sysmon'
        if not pmu_dir.is_dir() and (report.parent / 'parsed').is_dir():
            pmu_dir = report.parent / 'parsed'
        rows = list(csv.reader(open(pmu_dir / 'post_processed_metrics.csv')))
        header = rows[0]
        period, stamp = column(header, 'Sampling period'), column(header, 'Raw Timestamp')
        indices = {name: column(header, prefix) for name, prefix in (
            ('read', 'AXI_RD_BW'), ('write', 'AXI_WR_BW'), ('q6', 'QDSP6 clk'),
            ('bus', 'Measured BIMC'), ('mpps', 'MPPS'), ('pcpp', 'pCPP'),
            ('hvx_mpps', 'HVX MPPS'), ('hmx_active', 'HMX Active'))}
        total, sums, q6_load, hmx_active, hvx_active, count = 0.0, [0.0] * 4, 0.0, 0.0, 0.0, 0
        for row in rows[1:]:
            if start <= int(row[stamp].strip(), 16) <= end:
                weight = float(row[period])
                total += weight
                count += 1
                values = {name: float(row[index]) for name, index in indices.items()}
                for k, name in enumerate(('read', 'write', 'q6', 'bus')):
                    sums[k] += weight * values[name]
                q6_load += weight * values['mpps'] * values['pcpp']
                hmx_active += weight * values['hmx_active']
                hvx_active += weight * values['hvx_mpps'] * values['pcpp']
        probe = re.sub(r'^RESULT | start=.*$', '', line)
        if not total:
            print(mode, probe, 0, sep='\t')
            continue
        hvx_cycles = sysmon_hvx_active_cycles(pmu_dir / 'raw_pmu.csv', start, end)
        read, write, q6, bus = (s / total for s in sums)
        q6_load /= total
        hmx_active /= total
        hvx_active /= total
        if q6_load <= 0:
            raise ValueError('%s: Q6 load is zero in the measurement window' % mode)
        print(mode, probe, count, '%.1f' % (total / 1000), '%.2f' % (read / 1000), '%.2f' % (write / 1000),
              '%.0f' % q6, '%.0f' % bus, '%.2f' % q6_load, '%.2f' % hmx_active,
              '%.2f' % (100 * hmx_active / q6_load), '%.2f' % hvx_active,
              '%.2f' % (100 * hvx_active / q6_load),
              '0x100' if hvx_cycles else 'NA',
              '%.2f' % (hvx_cycles[0] / (hvx_cycles[2] * 1000)) if hvx_cycles else 'NA',
              str(hvx_cycles[0]) if hvx_cycles else 'NA',
              str(hvx_cycles[1]) if hvx_cycles else 'NA',
              '%.2f' % (100 * hvx_cycles[0] / hvx_cycles[1]) if hvx_cycles else 'NA', sep='\t')


if __name__ == '__main__':
    main(sys.argv[1])
