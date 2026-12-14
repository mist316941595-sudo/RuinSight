'use strict';
// Fresh training split. Only the local Gen9 OU validator sees raw team text.
const fs = require('node:fs');
const path = require('node:path');
const sim = path.resolve(__dirname, '..', '..', '研究交付','RuinSight-1.0.0-win-x64','showdown','dist','sim');
const {Teams, Dex} = require(sim);
const {TeamValidator} = require(path.join(sim, 'team-validator.js'));
const validator = TeamValidator.get('gen9ou');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const family = name => {
  const sp = Dex.species.get(name);
  if (!sp.exists) throw Error('Unknown species ' + name);
  return Dex.species.get(sp.baseSpecies).id;
};
const cores = row => row.map((_, i) => row.filter((_, j) => i !== j).join('|'));
const protectedCores = new Set(data.reserved.flatMap(names => cores(names.map(family).sort())));
const oldTeams = new Set(data.exclude);
const oldCores = new Set(data.exclude.flatMap(key => cores(key.split('|').map(family).sort())));
const recovery = new Set('recover roost softboiled slackoff synthesis moonlight shoreup wish rest morningsun healorder milkdrink junglehealing'.split(' '));
const setup = new Set('swordsdance dragondance nastyplot calmmind quiverdance agility shellsmash bulkup bellydrum curse irondefense trailblaze shiftgear'.split(' '));
function style(sets) {
  const ids = sets.map(s => s.moves.map(m => Dex.moves.get(m).id));
  const defensive = sets.filter((s,i) => ids[i].some(m => recovery.has(m)) ||
    ['regenerator','poisonheal'].includes(Dex.abilities.get(s.ability).id)).length;
  if (defensive >= 5) return 'stall';
  if (defensive >= 3) return 'balance';
  const moves = ids.flat();
  if (moves.includes('stickyweb') || moves.includes('auroraveil') ||
      moves.filter(m => setup.has(m)).length >= 4) return 'offense';
  return 'bulky_offense';
}
const stats = {schema:0, old:0, shared:0, invalid:0, duplicate:0, accepted:0};
const seen = new Set();
const out = [];
for (const entry of data.entries) {
  const sets = Teams.import(entry.text);
  if (sets?.length !== 6 || sets.some(s => s.moves.length !== 4 || !Dex.species.get(s.species).exists)) {
    stats.schema++; continue;
  }
  const roster = sets.map(s => Dex.species.get(s.species).id).sort();
  const key = roster.join('|');
  if (oldTeams.has(key)) {stats.old++; continue;}
  const base = roster.map(family).sort();
  if (cores(base).some(c => protectedCores.has(c))) {stats.shared++; continue;}
  if (seen.has(key)) {stats.duplicate++; continue;}
  if (validator.validateTeam(sets)) {stats.invalid++; continue;}
  if (sets.map(s=>family(s.species)).sort().join('|') !== base.join('|')) {
    stats.invalid++; continue;
  }
  for (const s of sets) s.name = s.species;
  seen.add(key);
  out.push({id:entry.id, roster, base, style:style(sets), pack:Teams.pack(sets),
    nearCatalog: cores(base).some(c => oldCores.has(c))});
  stats.accepted++;
}
process.stdout.write(JSON.stringify({stats, protectedCores:[...protectedCores].sort(), teams:out}));
