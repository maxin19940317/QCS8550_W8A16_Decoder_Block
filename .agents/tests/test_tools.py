import importlib.util
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; S=ROOT/'skills'

def load(skill, script):
    spec=importlib.util.spec_from_file_location(script,S/skill/'scripts'/f'{script}.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

trace=load('npu-quantization-and-qnn','trace_summary')
plan=load('npu-kernel-engineer','plan_vtcm')
compare=load('npu-quantization-and-qnn','compare_codes')
asm_audit=load('npu-kernel-engineer','audit_hotloop_asm')

class Tools(unittest.TestCase):
    def test_skill_manifests(self):
        v04 = ['npu-code-reviewer', 'npu-kernel-engineer', 'npu-performance-engineer',
               'npu-quantization-and-qnn', 'npu-runtime-engineer', 'npu-verification-engineer',
               'sm8550-npu-development']
        actual = sorted(p.name for p in S.iterdir() if p.is_dir())
        self.assertEqual(actual, v04)
        for name in v04:
            d = S / name
            self.assertTrue(d.is_dir())
            t=(d/'SKILL.md').read_text(encoding='utf-8'); self.assertTrue(t.startswith('---\n'))
            front=t.split('---\n',2)[1]; self.assertIn('name: '+d.name+'\n',front); self.assertTrue(re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',d.name)); self.assertTrue(json.loads(re.search(r'^description: (.*)$',front,re.M)[1]))
        self.assertTrue((S/'sm8550-npu-development/references/coding-standard.md').is_file())
    def test_profile_independent(self):
        p=S/'sm8550-npu-development/scripts/profile_tsv.py'; cmd=[sys.executable,str(p),str(ROOT/'examples/profile.tsv'),'--frequency-hz','1000','--rep-min','1','--kv-length','0']
        out=subprocess.check_output(cmd,text=True); self.assertNotIn('FULL_CALL\t',out); self.assertIn('PROJECT\t1000.000000\t1500.000000',out)
        out=subprocess.check_output(cmd+['--total-column','ELAPSED'],text=True); self.assertIn('FULL_CALL\t2000.000000\t2500.000000',out)
        out=subprocess.check_output(cmd+['--exclusive','PROJECT,STAGE_OTHER'],text=True); self.assertIn('FULL_CALL\t2000.000000\t2500.000000',out)
        bad=subprocess.run([sys.executable,str(p),str(ROOT/'examples/profile.tsv'),'--frequency-hz','1000','--layer','0'],text=True,capture_output=True)
        self.assertNotEqual(bad.returncode,0)
    def test_docs_cli_and_references_no_drift(self):
        refs = S / 'sm8550-npu-development/references'
        for name in ('coding-standard.md', 'kernel-playbook.md', 'numerical-contracts.md',
                     'profiling.md', 'acceptance.md', 't512-case-study.md'):
            self.assertTrue((refs / name).is_file(), f'missing reference {name}')
        self.assertNotIn('Library 0.1.0', (refs / 'coding-standard.md').read_text(encoding='utf-8'))
        for md in list(S.rglob('*.md')) + list((ROOT / 'docs').rglob('*.md')) + list((ROOT / 'knowledge').rglob('*.md')):
            txt = md.read_text(encoding='utf-8')
            self.assertIsNone(
                re.search(r'profile_tsv\.py[^\n]*--layer\b', txt),
                f'stale --layer flag in {md.relative_to(ROOT)}',
            )
    def test_compare(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a'; b=Path(d)/'b'; a.write_bytes(struct.pack('<3H',0,100,65535)); b.write_bytes(struct.pack('<3H',0,99,0))
            r=compare.compare(a,b,'u16','little'); self.assertEqual(r['mismatches'],2); self.assertEqual(r['max_abs_code_error'],65535); self.assertEqual(r['first_mismatch']['index'],1)
            self.assertTrue(compare.compare(a,a,'u16','little')['identical']); b.write_bytes(b'1'); self.assertRaises(ValueError,compare.compare,a,b,'u16','little')
    def test_trace_mirror(self):
        a={'ph':'X','pid':2,'tid':256,'ts':0,'dur':10,'name':'HMX','args':{'opid':'a','flags':{'flags':['hmx']}}}; b={'ph':'X','pid':3,'tid':512,'ts':5,'dur':10,'name':'HVX','args':{'opid':'b','flags':{'flags':['hvx']}}}; outer={'ph':'X','pid':0,'ts':0,'dur':15,'name':'Inference','args':''}
        ev=[a,b,dict(a,pid=0),dict(b,pid=0),outer]; r,_=trace.analyze({'traceEvents':ev}); self.assertTrue(r['exact_mirror_excluding_pid']); self.assertEqual(r['selected_count'],2); self.assertEqual(r['selected_union_raw'],15); self.assertEqual(r['flag_overlap_raw']['hmx & hvx'],5); self.assertEqual(len(r['outer_complete_events']),1)
        self.assertRaises(ValueError,trace.analyze,{'traceEvents':ev+[dict(a,pid=0)]})
    def test_trace_generic(self):
        r,_=trace.analyze({'traceEvents':[{'ph':'X','ts':3,'dur':2}]}); self.assertEqual(r['selected_count'],1); self.assertEqual(r['selected_union_raw'],2)
    def test_plan_reuse(self):
        r=plan.run(json.loads((ROOT/'examples/vtcm.json').read_text())); self.assertEqual(r['footprint'],768); self.assertEqual(r['peak_live_lower_bound'],768); self.assertTrue(r['optimality_proven']); self.assertEqual(plan.run(r,True)['footprint'],768)
    def test_plan_closed_and_fixed(self):
        bs=[dict(name='a',size=1,start=0,end=1,alignment=1,offset=0),dict(name='b',size=1,start=1,end=2,alignment=1,offset=0)]
        self.assertRaises(ValueError,plan.run,{'buffers':bs},True)
        bs[1]['start']=2; self.assertEqual(plan.run({'capacity':1,'buffers':bs},True)['footprint'],1)
        bs[1]['offset']=1; self.assertRaises(ValueError,plan.run,{'capacity':1,'buffers':bs},True)
    def test_plan_alignment(self):
        bs=[dict(name='fixed',size=17,start=0,end=1,alignment=1,offset=0),dict(name='tile',size=32,start=0,end=1,alignment=128)]
        r=plan.run({'buffers':bs}); self.assertEqual(r['footprint'],160); self.assertFalse(r['optimality_proven']); self.assertRaises(ValueError,plan.run,{'capacity':128,'buffers':bs})
    def test_audit_hotloop_asm(self):
        sample = (
            "00001000 <hot_kernel>:\n"
            "    1000:\t00 40 00 60\t60004000 { \tloop0(0x1004,r4) }\n"
            "    1004:\t01 c0 3d 28\t283dc001 { \tvmem(r29+#0x0) = v1\n"
            "    1008:\t02 c0 1d 28\t281dc002   \tv3:2 = vadd(v1:0.w,v5:4.w); \tr2 = add(r2,#1) }\n"
            "    100c:\t00 c0 00 5a\t5a00c000 { \tcall 0x2000 <__hexagon_divdf3@plt>\n"
            "    1010:\t03 c0 1d 28\t281dc003   \tv6 = vmem(r29+#0x0) }  :endloop0\n"
        )
        r = asm_audit.audit_disassembly(sample, func_patterns=['hot_kernel'])
        self.assertEqual(r['matched_functions'], 1)
        fn = r['functions'][0]
        self.assertEqual(fn['packets'], 3)
        self.assertEqual(fn['instructions'], 6)
        self.assertEqual(fn['hvx_vec_regs_used'], 7)  # v0..v6
        self.assertEqual(fn['hvx_stack_spills'], 2)
        self.assertEqual(fn['unique_calls'], ['__hexagon_divdf3@plt'])
        self.assertEqual(len(fn['hw_loops']), 1)
        lp = fn['hw_loops'][0]
        self.assertEqual(lp['loop'], 'loop0')
        self.assertEqual(lp['hvx_stack_spills'], 2)
        self.assertEqual(lp['call_count'], 1)

if __name__=='__main__': unittest.main()
