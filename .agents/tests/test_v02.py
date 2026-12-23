import hashlib, importlib.util, json, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def load(n):
    spec=importlib.util.spec_from_file_location(n,ROOT/'tools'/f'{n}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
abba=load('abba_analyzer'); identity=load('build_identity_verify')
class V02(unittest.TestCase):
    def setUp(self):
        self.example=ROOT/'examples/abba';self.conf=json.loads((self.example/'manifest.json').read_text())
    def test_abba_paired(self):
        r=abba.analyze(self.conf,self.example)['comparisons'];self.assertEqual(r['T512']['A']['p50_ms'],81);self.assertEqual(r['T512']['B']['p50_ms'],78.5);self.assertEqual(r['paired']['A']['p50_ms'],86.5);self.assertEqual(r['paired']['B']['p50_ms'],86);self.assertEqual(r['T1']['B']['p95_ms'],8)
    def test_abba_order(self):
        self.conf['arms'][0]['variant']='B';self.assertRaises(ValueError,abba.analyze,self.conf,self.example)
    def test_abba_bad_row_and_pair(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.tsv';lines=(self.example/'ctrl1.tsv').read_text().splitlines();p.write_text('\n'.join(lines[:-1])+'\n');self.assertRaises(ValueError,abba.parse_steps,p,self.conf)
            row=lines[-1].split('\t');row[-1]='0';lines[-1]='\t'.join(row);p.write_text('\n'.join(lines)+'\n');self.assertRaises(ValueError,abba.parse_steps,p,self.conf)
    def test_abba_traversal_duplicate(self):
        self.conf['arms'][0]['path']='../manifest.json';self.assertRaises(ValueError,abba.analyze,self.conf,self.example)
        self.conf['arms'][0]['path']='cand1.tsv';self.assertRaises(ValueError,abba.analyze,self.conf,self.example)
    def test_identity_match_mismatch_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'a';p.write_bytes(b'a');m=root/'manifest';h=hashlib.sha256(b'a').hexdigest();m.write_text(h+'  a\n');self.assertEqual(identity.verify(m,root)['status'],'PASS');p.write_bytes(b'b');self.assertEqual(identity.verify(m,root)['status'],'FAIL');p.unlink();self.assertEqual(identity.verify(m,root)['status'],'BLOCKED')
    def test_identity_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'src').mkdir();(root/'src/a').write_bytes(b'x');(root/'build').mkdir();(root/'build/disassembly.txt').write_bytes(b'x');h=hashlib.sha256(b'x').hexdigest();m=root/'build/build-identity.txt';m.write_text(f'dsp_flags -O2\n{h}  /old/src/a\n{h}  disassembly.txt\n{h}  /sdk/absent\n');r=identity.verify(m,root,'build-identity',['/old/']);self.assertEqual(r['counts'],{'match':2,'mismatch':0,'missing':0,'unmapped':1});self.assertEqual(r['status'],'BLOCKED')
    def test_identity_reject_traversal_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m=root/'m';h='0'*64;m.write_text(h+'  ../x\n');self.assertRaises(ValueError,identity.verify,m,root);m.write_text((h+'  a\n')*2);self.assertRaises(ValueError,identity.verify,m,root)
    def test_knowledge_integrity(self):
        recipes=list((ROOT/'knowledge/kernel-recipes').glob('*.md'));fail=list((ROOT/'knowledge/failure-cases').glob('*.md'));self.assertEqual(len(recipes),17);self.assertEqual(len(fail),24);index=(ROOT/'knowledge/INDEX.md').read_text()
        for p in recipes+fail:self.assertIn(p.name,index)
        self.assertTrue((ROOT/'knowledge/kernel-recipes/reproducible-t512-stack.md').is_file())
        rows=[json.loads(x) for x in (ROOT/'evidence/experiment-ledger.jsonl').read_text().splitlines()];self.assertEqual(len(rows),len({x['id'] for x in rows}));self.assertEqual(len(rows),49)
        for x in rows:self.assertTrue((ROOT/x['source']).is_file());self.assertIn(x['decision'],('RETAIN','REJECT','DEFER','EXPLORE'))
        state=json.loads((ROOT/'project-state/baseline.json').read_text());self.assertEqual(state['production'],'BLOCKED');self.assertTrue(all(x['ledger'] in {r['id'] for r in rows} for x in state['performance']))
        self.assertTrue((ROOT/'evidence/lessons-learned.md').is_file());self.assertTrue((ROOT/'evidence/anti-patterns-checklist.md').is_file())
    def test_eval_routes(self):
        dirs={p.name for p in (ROOT/'skills').iterdir() if p.is_dir()}; rows=json.loads((ROOT/'evals/scenarios.json').read_text());self.assertEqual(len(rows),len({r['id'] for r in rows}));self.assertEqual(len(rows),32)
        for r in rows:self.assertTrue(r['expected_primary'] is None or r['expected_primary'] in dirs);self.assertTrue(r['required_behavior']);self.assertTrue(r['reject_if'])
    def test_verify_frozen_snapshot_tool(self):
        spec=importlib.util.spec_from_file_location('verify_frozen_snapshot',ROOT/'skills/npu-verification-engineer/scripts/verify_frozen_snapshot.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'src').mkdir(); (root/'src/a.c').write_text('int x=1;\n')
            frozen=root/'frozen.sha256'; r=mod.freeze_snapshot(root,['src'],frozen); self.assertEqual(r['files'],1)
            h=mod.sha256_file(root/'src/a.c')
            ident=root/'build-identity.txt'; ident.write_text(f'{h}  {(root/"src/a.c").as_posix()}\n')
            tsan=root/'tsan.sha256'; tsan.write_text(f'{h}  src/a.c\n')
            self.assertEqual(mod.verify_provenance(root,frozen,[ident],[tsan])['status'],'PASS')
            (root/'src/a.c').write_text('int x=2;\n')
            self.assertEqual(mod.verify_provenance(root,frozen,[ident],[tsan])['status'],'FAIL')
    def test_analyze_sustained_monotonic_tool(self):
        spec=importlib.util.spec_from_file_location('analyze_sustained_monotonic',ROOT/'skills/npu-performance-engineer/scripts/analyze_sustained_monotonic.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'rpc.tsv').write_text('cycle\tkind\tL\tT\tstart_ns\tend_ns\twall_ms\tok\n0\tT512\t0\t512\t1000000000\t1060000000\t60.0\t1\n1\tT512\t0\t512\t1060000000\t1120000000\t60.0\t1\n2\tT512\t0\t512\t2000000000\t2062000000\t62.0\t1\n')
            (p/'th.tsv').write_text('sample_seq\tmono_ns\tmono_s\tnsp_max_mc\tnsp_mean_mc\tddr_mc\tskin_mc\tsocd_mc\tbatt_ua\tbatt_uv\tbatt_st\tread_errors\tmissed_deadlines\n0\t1000000000\t1.0\t35000\t34500\t34000\t32000\t69\t0\t4200000\tCharging\t0\t0\n1\t2000000000\t2.0\t36000\t35500\t34500\t32100\t69\t0\t4200000\tCharging\t0\t0\n2\t3000000000\t3.0\t36500\t36000\t34600\t32200\t69\t0\t4200000\tCharging\t0\t0\n')
            (p/'meta.json').write_text(json.dumps({'clock_domain':'CLOCK_MONOTONIC','nsp_zone_count':4}))
            res=mod.analyze(p/'rpc.tsv',p/'th.tsv',p/'meta.json','T512')
            self.assertEqual(res['thermal']['effective_hz'],1.0); self.assertEqual(res['thermal']['same_clock_overlap_pct'],100.0); self.assertEqual(res['rpc']['measured_all_ms']['p50'],61.0)
if __name__=='__main__':unittest.main()
