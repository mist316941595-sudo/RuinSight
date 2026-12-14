'use strict';
// Replay the source solely inside the referee and emit one player's already-observed prefix.
const {Battle,Teams}=require(process.env.SHOWDOWN_SIM);
const path=require('node:path'),assert=require('node:assert/strict'),fs=require('node:fs'),zlib=require('node:zlib');
const {Game,commands,view}=require(path.join(process.env.EXPERT_LAB,'battle.cjs'));
const {playerLines}=require(path.join(process.env.EXPERT_LAB,'counterfactual/conditioned_expert.cjs'));
const {ContinuationGuard}=require(path.join(process.env.EXPERT_LAB,'counterfactual/continuation_guard.cjs'));
function extract(file){
 const {spec,orders,rows,outcome,replay}=JSON.parse(zlib.gunzipSync(fs.readFileSync(file)));
 const s=spec.seat, b=new Battle({formatid:'gen9ou',seed:spec.seed,p1:{name:'A',team:spec.packs[0]},p2:{name:'B',team:spec.packs[1]}});
 const g=Object.assign(Object.create(Game.prototype),{b,views:[view(),view()],offset:0,fallbacks:0});
 const guard=new ContinuationGuard();
 try {
  g.preview=b.sides.map(side=>structuredClone(side.activeRequest));
  b.makeChoices(...orders);g.sync();
  let offset=0,pos=0,batch=0,reason=null;const history=[],eligible=[];
  while(pos<rows.length){
   assert.equal(reason,null);
   const moves={};
   for(const i of [0,1]){
    const r=b.sides[i].activeRequest;
    if(!r||r.wait)continue;
    const a=rows[pos++];assert.equal(a.seat,i);assert.equal(a.batch,batch);
    assert.deepEqual(a.legal,commands(r));assert(a.legal.includes(a.command));
    moves[i]=a.command;
    if(i===s){
     const packet={req:structuredClone(r),lines:playerLines(g,offset,s).map(l=>l.startsWith('|t:|')?'|t:|0':l),legal:a.legal};
     if(!history.length)Object.assign(packet,{preview:g.preview[s],own:Teams.unpack(spec.packs[s])});
     offset=b.log.length;
     const other=b.sides[1-s].activeRequest;
     if(other?.active && !other.wait && r.active && !r.forceSwitch && a.legal.length>=3 && b.turn>=2 &&
        packet.lines.includes('|turn|'+b.turn))
        eligible.push({index:history.length,turn:b.turn,batch});
     history.push({packet,played:a.command});
    }
   }
   const turn=b.turn,off=b.log.length;
   g.step(moves);reason=guard.after(g,turn,off,moves);batch++;
  }
  assert.equal(reason,outcome.terminal_reason);assert.equal(g.score(s),outcome.score);assert.equal(g.fallbacks,0);
  assert.equal(replay.score,outcome.score);assert.equal(replay.commands,rows.length);
  return {history,eligible,seat:s};
 }finally{g.close()}
}
require('node:readline').createInterface({input:process.stdin,terminal:false}).on('line',line=>{
 try{const m=JSON.parse(line);process.stdout.write(JSON.stringify({ok:extract(m.file)})+'\n')}
 catch(e){process.stdout.write(JSON.stringify({error:String(e.stack||e)})+'\n')}
});
