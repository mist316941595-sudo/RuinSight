"""Engineering-only fixture, excluded from every development and evaluation count."""
from screen import *
if __name__=='__main__':
    with ExitStack() as stack:
        print('model',now(),flush=True)
        p=init(stack)
        print('r164 start',now(),flush=True)
        first=fixture(p)
        print('r164',first,now(),flush=True)
        root=read(PHASE1/'roots/r164.json.gz')
        opt=read(PHASE1/'sources/r164.json.gz')['options'][root['index']]
        blob=dict(opt,id='fixture',group=-1,inclusion=1)
        target=folder('prefix','fixture')
        write(target,blob)
        result=build(p,dict(id='fixture',sha=sha(target)))
        assert result.get('nomination') and not result.get('fallback'),result.get('detail')
        print('screen',result['choices'],result['k'],result['seconds'],flush=True)
        write(RUN/'fixture.json',dict(first=first,screen=result))
