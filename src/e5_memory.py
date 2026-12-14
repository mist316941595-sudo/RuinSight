"""Single-game, single-seat strategic signals. No identity, hidden pack, score or learned online fit."""
import re
from collections import Counter,defaultdict

CLEAR={'rapidspin','mortalspin','defog','tidyup','courtchange'}
HAZ={'spikes':3,'toxicspikes':2,'stealthrock':1,'stickyweb':1}
STOP={'haze','clearsmog','encore','thunderwave','willowisp','taunt','trick','switcheroo','glare','yawn'}
PHASE={'whirlwind','roar','dragonTail'.lower(),'circlethrow'}
PIVOT={'uturn','voltswitch','flipturn','partingshot','chillyreception','teleport'}
HEAL=set('recover slackoff softboiled rest roost shoreup moonlight morningsun synthesis milkdrink strengthsap wish healorder'.split())
SETUP=set('swordsdance agility calmmind irondefense curse dragondance quiverdance bellydrum nastyplot shellsmash victorydance tidyuP bulkuP trailblaze growth'.lower().split())
PRED={'suckerpunch','thunderclap','upperhand'}
CHOICE={'choicescarf','choiceband','choicespecs'}
def norm(s):
    return re.sub('[^a-z0-9]','',str(s).lower())
def species(s):
    return norm(s.split(',')[0].replace('-*',''))
def hp(m):
    p=m['condition'].split()[0].split('/')
    return 0. if len(p)<2 else float(p[0])/float(p[1])

class Memory:
    def __init__(self,seat,dex):
        self.dex=dex
        self.side=('p'+str(seat+1),'p'+str(2-seat))
        self.turn=0
        self.active=['','']
        self.lineup=set()
        self.tera=[{},{}]
        self.left=[6,6]
        self.haz=[Counter(),Counter()]
        self.boost=Counter()
        self.fail=Counter()
        self.ever=Counter()
        self.responses=defaultdict(Counter)
        self.saw=defaultdict(set)
        self.previous=None
        self.attempt=None
        self.seen_turn=-1
        self.last_move=''
        self.repeats=0
        self.invalid=0
        self.history=[]

    def types(self,k,side=1):
        return [self.tera[side][k]] if k in self.tera[side] else self.dex['species'].get(k,[])
    def mult(self,t,types):
        m=1.
        for d in types:m*=self.dex['chart'].get(d,{}).get(t,1.)
        return m
    def feed(self,lines):
        for line in lines:
            b=line.split('|')+['']*6
            event,who,x,y=b[1:5]
            k=next((i for i,s in enumerate(self.side) if who.startswith(s)),None)
            if self.attempt:
                if event in ('move','turn','switch','drag','cant','faint','upkeep',''):
                    self.attempt=None
                elif (event=='-immune' and k==1) or (event=='-fail' and k is not None):
                    key=self.attempt
                    self.repeats+=int(bool(self.fail[key]))
                    self.invalid+=1
                    self.fail[key]+=1
                    self.ever[key[:2]]+=1
                    self.attempt=None
                elif event in ('-damage','-heal','-boost','-status','-sidestart','-sideend'):
                    self.fail.pop(self.attempt,None)
                    self.attempt=None
                elif event in ('-miss','-activate'):
                    self.attempt=None
            if event=='turn':
                self.turn=int(who)
                self.previous=tuple(self.active)
            if event=='-swapsideconditions':self.haz.reverse()
            if event=='-clearallboost':self.boost.clear()
            if k is None:continue
            if event=='poke' and k==1:self.lineup.add(species(x))
            if event in ('switch','drag','replace'):
                self.active[k]=species(x)
                if k==1:
                    self.boost.clear()
                    self.last_move=''
            if event=='faint':
                self.left[k]-=1
                if k==1:self.lineup.discard(self.active[1])
            if event=='-terastallize':self.tera[k][self.active[k]]=x
            if k==1 and event in ('-boost','-unboost') and x in ('spe','atk','spa','def'):
                self.boost[x]=max(-6,min(6,self.boost[x]+int(y)*(1 if event=='-boost' else -1)))
            if k==1 and event=='-clearboost':self.boost.clear()
            if event in ('-sidestart','-sideend'):
                h=norm(x.split(':')[-1])
                if h in HAZ:self.haz[k][h]=min(HAZ[h],self.haz[k][h]+1) if event=='-sidestart' else 0
            if event=='move':
                u=norm(x)
                if k==1:
                    self.saw[self.active[1]].add(u)
                    self.last_move=u
                elif self.turn!=self.seen_turn:
                    self.seen_turn=self.turn
                    self.attempt=self.key(u)
                    self.history.append((self.turn,tuple(self.active),u))
                    if self.previous and self.previous[0]==self.active[0]:
                        self.responses[self.previous][self.active[1]]+=1

    def key(self,u):
        a,b=self.active
        return a,u,b,self.tera[0].get(a),self.tera[1].get(b)

    def decide(self,req,ranked,anchor):
        """Return risk labels, a mechanism-based alternate, and a small audit trail."""
        a,b=self.active
        own=req['side']['pokemon']
        ms=req['active'][0]['moves']
        def move(c):
            return norm(ms[int(c.split()[1])-1]['id']) if c.startswith('move ') else ''
        u=move(anchor)
        defs=self.types(b)
        known=self.responses[(a,b)]
        alt=next(((v,n) for v,n in known.most_common() if v!=b and v in self.lineup),('',0))
        prob=alt[1]/(sum(known.values())+2)
        threat=alt[0] if prob>=.3 else ''
        data=self.dex['moves']
        def md(z):return data.get(z,('','Status',0,0))
        def immune(z,types):
            t,kind,_,_=md(z)
            return (kind!='Status' and z not in {'thousandarrows','struggle','terablast'} and self.mult(t,types)==0) or (z=='toxic' and any(d in types for d in ('Steel','Poison'))) or (z=='thunderwave' and any(d in types for d in ('Ground','Electric')))
        hazards=sum(self.haz[0].values())
        def attrition(mon):
            if mon.get('item')=='heavydutyboots' or mon.get('ability')=='magicguard':return 0.
            types=self.types(species(mon['details']),0)
            h=self.haz[0]
            flying='Flying' in types or mon.get('ability')=='levitate' or mon.get('item')=='airballoon'
            return h['stealthrock']*self.mult('Rock',types)/8+(0 if flying else (0,1/8,1/6,1/4)[h['spikes']])
        def full(z):return z in HAZ and self.haz[1][z]>=HAZ[z]
        flags=[]
        if u and self.fail[self.key(u)]:flags.append('failed_before')
        if full(u) or immune(u,defs):flags.append('no_effect')
        if threat and u and (self.fail[(a,u,threat,self.tera[0].get(a),self.tera[1].get(threat))] or immune(u,self.types(threat))):flags.append('read_switch')
        if u in CLEAR and hazards and (self.ever[(a,u)] or (u=='rapidspin' and any('Ghost' in self.types(k) for k in self.lineup)) or (u=='mortalspin' and any('Steel' in self.types(k) for k in self.lineup))):flags.append('denial')
        if own[0].get('item') in CHOICE and (u in HEAL|SETUP|set(HAZ) or self.fail[self.key(u)]):flags.append('lock')
        if self.left[1]<=2 and self.left[0]>self.left[1]:flags.append('closeout')
        if max(self.boost.values(),default=0)>=2 or (min(self.left)<=3 and sum(max(0,n) for n in self.boost.values())>0):flags.append('boost')
        if self.last_move in PRED or (u in PRED and self.fail[self.key(u)]):flags.append('priority')
        if anchor.startswith('switch '):
            m=own[int(anchor.split()[1])-1]
            if hazards and hp(m)<=attrition(m)*2:flags.append('entry')
        if hazards and hp(own[0])<=attrition(own[0])*2 and sum(hp(m)>0 and set(m.get('moves',()))&CLEAR!=set() for m in own)==1 and set(own[0].get('moves',()))&CLEAR:flags.append('last_remover')
        if len(self.history)>=3 and len(set((pair,mv) for _,pair,mv in self.history[-3:]))==1 and self.history[-1][1]==(a,b) and self.history[-1][2]==u:flags.append('loop')
        def rate(c):
            z=move(c)
            if not z:
                m=own[int(c.split()[1])-1]
                left=hp(m)-attrition(m)
                if left<=0:return -18.
                opts=set(m.get('moves',()))
                ability=m.get('ability','')
                useful=bool(opts & (STOP|(PHASE if self.left[1]>1 else set()))) or ability=='unaware'
                return (2.5 if 'lock' in flags or 'last_remover' in flags else 0.)+left+(3 if useful and 'boost' in flags else 0)-(1 if 'boost' in flags else 0)
            if immune(z,defs) or full(z):return -12.
            if z==u:return -10.
            t,cat,power,priority=md(z)
            base=-min(3,self.fail[self.key(z)])*2.
            if cat!='Status':
                hit=self.mult(t,defs)*(1-prob if threat else 1)
                if threat:hit+=prob*self.mult(t,self.types(threat))
                base+=min(4,hit)*min(1.2,max(50,power)/85)
                if 'boost' in flags or 'closeout' in flags:base+=1.5*(priority>0)
            if 'boost' in flags or 'closeout' in flags:
                if z in STOP or (z in PHASE and self.left[1]>1):base+=4.
            if 'priority' in flags and cat=='Status' and z in STOP|HEAL|SETUP|{'substitute'}:base+=3.
            if z=='knockoff' or z in PIVOT:base+=2.5 if {'denial','read_switch','loop','failed_before'}&set(flags) else .6
            if 'entry' in flags and z in CLEAR:base+=2.
            if 'lock' in flags and cat=='Status':base-=2.
            if 'terastallize' in c:base-=.45
            return base
        # Candidate generation also runs on quiet gap turns. The gate is never an input.
        plain=ranked[:2]
        keep=anchor if anchor in plain else plain[0]
        candidates=[c for c in ranked if c not in (anchor,keep)]
        cost=.11 if flags else .32
        best=max(candidates,key=lambda c:rate(c)-cost*ranked.index(c))
        target=[keep,best]
        assert len(set(target))==2
        return dict(flags=flags,plain=plain,target=target,read_prob=round(prob,4),observations=sum(known.values()),
                    earlier_fail=self.fail[self.key(u)],other_moves=len({move(c) for c in ranked if move(c)}),can_switch=any(c.startswith('switch ') for c in ranked))
