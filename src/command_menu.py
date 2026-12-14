"""Generation 9 singles commands from the current private request."""

def menu(req):
    legal=[]
    a=(req.get('active') or [None])[0]
    if a and not req.get('forceSwitch'):
        for i,m in enumerate(a.get('moves',[]),1):
            if m.get('disabled') or (m.get('pp')==0 and m.get('id') not in ('struggle','recharge')):
                continue
            legal.append(f'move {i}')
            if a.get('canTerastallize'):
                legal.append(f'move {i} terastallize')
    if req.get('forceSwitch') or (a and not a.get('trapped') and not a.get('maybeTrapped')):
        team=req['side']['pokemon']
        revive=any(p.get('reviving') for p in team)
        legal.extend(f'switch {i}' for i,p in enumerate(team,1)
                     if not p.get('active') and p['condition'].endswith(' fnt')==revive)
    return legal
