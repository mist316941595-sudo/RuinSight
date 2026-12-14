import sys,unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import e5_play as p
import e5_plan as plan
import e5_report as stats
from e5_memory import Memory
from lab import read,write,sha

class E5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if plan.PIN.is_file():
            cls.d = plan.dex()
            cls.jobs = plan.schedule()
        else:
            from fixtures import example_dex, example_schedule
            cls.d = example_dex()
            cls.jobs = example_schedule()

    def test_schedule(self):
        self.assertEqual(len(self.jobs),120)
        self.assertEqual(len({t['id'] for j in self.jobs for t in j['teams']}),40)
        for k in range(20):
            jobs=[v for v in self.jobs if v['group']==k]
            self.assertEqual(len({(j['seat'],j['foe']) for j in jobs}),6)
            self.assertEqual(len({str([j['spec']['packs'],j['spec']['seed']]) for j in jobs}),1)
        if plan.PIN.is_file():
            self.assertEqual(self.jobs, plan.schedule())
        else:
            from fixtures import example_schedule
            self.assertEqual(self.jobs, example_schedule())

    def test_gate(self):
        self.assertEqual(p.gates(5,['lock'],7,set()),['risk'])
        self.assertEqual(p.gates(1.5,[],7,set()),['gap'])
        self.assertFalse(p.gates(5,[],23,set()))
        self.assertEqual(p.gates(5,[],24,{'risk'}),['gap'])
        self.assertFalse(p.gates(.1,['lock'],25,{'risk','gap'}))

    def test_vote(self):
        q=['x','y','z']
        scores={'x':[1,0,0,0],'y':[0,1,0,1],'z':[1,0,1,0]}
        self.assertEqual(p.select('x',q,['x','y'],scores),'x')
        self.assertEqual(p.select('x',q,['x','z'],scores),'z')
        scores['z']=[1,0,0,0]
        self.assertEqual(p.select('x',q,['x','z'],scores),'x')
        m=p.options([dict(triggers=['risk'],at=2,anchor='x',picks=dict(plain='x',target='z'))])
        self.assertEqual(m,dict(ref=None,A=None,B=None,C=None,D=(2,'z')))

    def test_memory(self):
        m=Memory(0,self.d)
        m.feed(['|switch|p1a: X|Great Tusk|100/100','|switch|p2a: Y|Dragonite|100/100','|turn|1',
                '|move|p1a: X|Earthquake|p2a: Y','|-immune|p2a: Y','|turn|2'])
        req=dict(side=dict(pokemon=[dict(item='',condition='100/100',details='Great Tusk')]),active=[dict(moves=[dict(id='earthquake'),dict(id='iceSpinner'),dict(id='rapidspin')])])
        v=m.decide(req,['move 1','move 3','move 2'],'move 1')
        self.assertIn('failed_before',v['flags'])
        self.assertEqual(v['target'],['move 1','move 2'])
        m.feed(['|move|p1a: X|Earthquake|p2a: Y','|-immune|p2a: Y','|turn|3'])
        self.assertEqual(m.repeats,1)
        m.feed(['|-terastallize|p2a: Y|Normal','|turn|4'])
        self.assertFalse(m.fail[m.key('earthquake')])
        m.feed(['|move|p1a: X|Ice Spinner|p2a: Y','|-miss|p1a: X|p2a: Y','|turn|5'])
        self.assertFalse(m.fail[m.key('icespinner')])
        self.assertFalse(Memory(0,self.d).ever)

    def test_predict_switch(self):
        m=Memory(0,self.d)
        m.feed(['|poke|p2|Dragonite|','|switch|p1a: A|Great Tusk|100/100','|switch|p2a: B|Ting-Lu|100/100','|turn|1',
                '|switch|p2a: C|Dragonite|100/100','|move|p1a: A|Earthquake|p2a: C','|-immune|p2a: C',
                '|turn|2','|switch|p2a: B|Ting-Lu|100/100','|turn|3'])
        req=dict(side=dict(pokemon=[dict(item='',condition='60/100',details='Great Tusk')]),active=[dict(moves=[dict(id='earthquake'),dict(id='icespinner')])])
        v=m.decide(req,['move 1','move 2'],'move 1')
        self.assertIn('read_switch',v['flags'])
        self.assertAlmostEqual(v['read_prob'],.3333)

    def test_simultaneous(self):
        def fake(x,y):
            return dict(orders=['a','b'],rows=[dict(batch=0,seat=k,command=c,legal=['a','b'],detail={}) for k,c in enumerate([x,y])])
        p.compare(fake('a','a'),fake('b','a'),0,(0,'b'))
        with self.assertRaises(AssertionError):p.compare(fake('a','a'),fake('b','b'),0,(0,'b'))

    def test_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            with patch.object(plan.sr,'RUN',base),patch.object(plan.sr,'PAUSE',base/'PAUSE'),patch.object(plan,'PIN',base/'pin.json'),patch.object(plan.sr,'verify',return_value=({'dev':[{'id':str(i)} for i in range(128)]},'s')):
                self.assertFalse(plan.ready())
                write(base/'status.json',dict(stopped=True,phase='已完成',roots=452,cases=128))
                write(base/'pin.json',dict(parent='s'))
                write(base/'frozen.json',{})
                files={}
                for i in range(128):
                    f=plan.sr.dst('dev',str(i));write(f,dict(i=i));files[str(i)]=sha(f)
                write(base/'result.json',dict(study='s',files=files,frozen=sha(base/'frozen.json')))
                write(base/'complete.json',dict(result=sha(base/'result.json')))
                with plan.sr.lock('manager') as free:
                    self.assertTrue(free)
                    self.assertFalse(plan.ready())
                self.assertTrue(plan.ready())
                plan.sr.PAUSE.touch()
                self.assertFalse(plan.ready())
                plan.sr.PAUSE.unlink()
                write(plan.sr.dst('dev','0'),{'x':1})
                with self.assertRaises(AssertionError):plan.ready()

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            write(base/'source/result.json',{})
            h=sha(base/'source/result.json')
            with patch.object(stats,'BASE',base),patch.object(stats,'RUN',base),patch.object(plan,'RUN',base),patch.object(stats.sr,'RUN',base/'source'),patch.object(stats,'verify',return_value=(dict(jobs=self.jobs),'pin')):
                for j in self.jobs:
                    g=dict(rows=[dict(seat=j['seat'],batch=0,legal=['a'],command='a',detail=dict(repeats=0))],
                           replay=dict(score=1,commands=1,terminal='official_win'),outcome=dict(score=1,fallbacks=0,terminal_reason='official_win'))
                    write(plan.dst('games',j['id']),dict(job=j,parent=h,pin='pin',games=dict(ref=g),reviews=[],errors={},routes=dict.fromkeys(plan.ARMS,'ref'),wall=20))
                stats.finish()
                self.assertEqual(read(base/'result.json')['results']['all']['D-A']['point'],0)
                self.assertEqual(read(base/'complete.json')['result'],sha(base/'result.json'))
if __name__=='__main__':unittest.main(verbosity=2)
