'use strict';
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const {Battle, Teams} = require(process.env.SHOWDOWN_SIM);
const {extractChannelMessages} = require(path.join(process.env.SHOWDOWN_SIM,'battle'));
const {hash} = require(path.join(process.env.EXPERT_LAB,'../hybrid-preview/showdown.cjs'));
const {spec, seat} = JSON.parse(fs.readFileSync(0,'utf8'));
assert([0,1].includes(seat));
const b = new Battle({formatid:'gen9ou',seed:'sodium,'+hash(spec.seed).slice(0,32),
  p1:{name:'A',team:spec.packs[0]},p2:{name:'B',team:spec.packs[1]}});
try {
  const req = b.sides[seat].activeRequest;
  const lines = extractChannelMessages(b.log.join('\n'),[seat+1])[seat+1];
  assert(req.teamPreview && req.side.id === 'p'+(seat+1));
  assert(!lines.some(line=>line.startsWith('|switch|')||line.startsWith('|turn|')||line==='|start'));
  assert.equal(lines.filter(line=>line.startsWith('|poke|')).length,12);
  process.stdout.write(JSON.stringify({seat,req,lines,own:Teams.unpack(spec.packs[seat])}));
} finally { b.destroy(); }
