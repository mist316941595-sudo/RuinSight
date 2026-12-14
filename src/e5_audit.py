"""Descriptive review only. No training or player code imports this file."""
import json
import re
from collections import Counter
from lab import BASE,write,save_text
from command_menu import menu


def read_sample(path):
    """One local JSON object per game, with seat, id, log, commands and requests."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                row["requests"] = {v["rqid"]: v for v in row["requests"] if not v.get("wait")}
                yield row


def classify(lines,me,foe):
    for l in lines:
        b=l.split('|')+['']*6
        et,side,val=b[1:4]
        if et in ['move','switch','drag','cant','upkeep','turn','faint'] or l=='|':
            break
        if et=='-miss':return 'miss'
        if et=='-activate' and side.startswith(foe) and val in ['move: Protect','Protect','move: Spiky Shield','move: Baneful Bunker','move: Burning Bulwark']:return 'guard'
        if et=='-immune' and side.startswith(foe):return 'immune'
        if et=='-fail' and side.startswith((foe,me)):return 'fail'
        if et in ['-damage','-heal','-boost','-status','-sidestart','-sideend']:return 'effect'
    return 'other'

def scan(r):
    g=r
    req=r["requests"]
    me='p'+str(1+r['seat'])
    foe='p'+str(2-r['seat'])
    active={me:'',foe:''}
    cs={c['turn']:c for c in g['commands'] if c['command'].startswith('move ')}
    log=g['log']
    seen={}
    turn=0
    prev=None
    attempts=set()
    for i,line in enumerate(log):
        b=line.split('|')+['']*6
        e,who,name=b[1:4]
        if e=='turn':turn=int(who)
        if e in ('switch','drag','replace'):active[who[:2]]=name.split(',')[0]
        if e=='-terastallize':active[who[:2]]+='@'+name
        if e!='move' or not who.startswith(me) or turn in attempts or turn not in cs:continue
        c=cs[turn]
        x=req[c['rqid']]
        ms=x.get('active',[{}])[0].get('moves',[])
        j=int(c['command'].split()[1])-1
        norm=lambda st:re.sub('[^a-z0-9]','',st.lower())
        if j>=len(ms) or norm(name)!=norm(ms[j]['move']):continue
        attempts.add(turn)
        legal=menu(x)
        nm=len({m.split()[1] for m in legal if m.startswith('move ')})
        sw=any(m.startswith('switch ') for m in legal)
        key=active[me],name,active[foe]
        flag=classify(log[i+1:i+19],me,foe)
        bad=flag in ('immune','fail')
        before=seen.get(key)
        same=prev==(turn-1,key[:2])
        yield dict(game=r['id'],t=turn,who=active[me],move=name,target=active[foe],reason=flag,
                   more_moves=nm>1,switch=sw,repeat=same,previous=before,
                   repeat_bad=bad and before is not None,choice=x['side']['pokemon'][0].get('item','').startswith('choice'))
        if bad:seen[key]=turn
        elif flag=='effect':seen.pop(key,None)
        prev=(turn,key[:2])

def main():
    rs=[r for r in read_sample(BASE / "local" / "audit.jsonl") if r["requests"]]
    allrows=[v for r in rs for v in scan(r)]
    fail=[v for v in allrows if v['reason'] in ('immune','fail')]
    repeat=[v for v in fail if v['repeat_bad']]
    c=Counter(v['reason'] for v in allrows)
    def n(v):return len(set(i['game'] for i in v))
    lines=['# 同局重复事件复核','',f'固定回看 {len(rs)} 局，有 {len(allrows)} 次实际使出且与请求匹配的技能。连续两个回合由同一出战方用同一技能共 {sum(v["repeat"] for v in allrows)} 次。这里包含有效输出、回复、消耗和其他战术重复。','',
           f'在下一次出招或换人前，首个明确效果为对方免疫 {c["immune"]} 次、技能失败 {c["fail"]} 次。另记未命中 {c["miss"]} 次、被保护挡下 {c["guard"]} 次。没有把未命中和保护算作确定无效。',
           '',f'同一局内，我方同种精灵使用同一招，遇到同种在场对手，已出现免疫或失败，期间没有记录到明确生效，再次免疫或失败共 {len(repeat)} 次，涉及 {n(repeat)} 局。按公开太晶状态分开。含条件招式和换入拦截，不能全部视为失误。','',
           '| 当时可选动作 | 重复失败 | 涉及局数 |','|---|---:|---:|']
    for title,pred in [('另有可用招式',lambda v:v['more_moves']),('仅一招可用，仍可换人',lambda v:not v['more_moves'] and v['switch']),('仅一招且无换人',lambda v:not v['more_moves'] and not v['switch'])]:
        sub=[v for v in repeat if pred(v)]
        lines.append(f'| {title} | {len(sub)} | {n(sub)} |')
    lines+=['','不计无法对齐请求、没有成功出手、后续追加招式等。首个效果是近似分类，不能据此断言胜负因果。','',
           '| 局序 | 回合 | 上次失败 | 使用者 | 技能 | 实际在场对手 | 事件 | 有其他招式 | 可换人 |','|---|---|---|---|---|---|---|---|---|']
    for v in repeat:
        lines.append('| '+' | '.join(str(v[k]) for k in ('game','t','previous','who','move','target','reason','more_moves','switch'))+' |')
    write(BASE/'runs/E5-20261213/audit-only.json.gz',allrows)
    save_text(BASE/'E5-同局重复复核.md','\n'.join(lines)+'\n')
    print('\n'.join(lines[:12]))
    print(Counter(v['move'] for v in repeat))
if __name__=='__main__':main()
