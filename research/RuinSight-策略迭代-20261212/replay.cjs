// Run the archived command stream through the bundled Showdown engine.
const fs = require("node:fs");
const { Battle } = require(process.argv[2]);
const games = JSON.parse(fs.readFileSync(0, "utf8"));

function replay({ spec, orders, outcome, rows }) {
  const b = new Battle({
    formatid: "gen9ou",
    seed: spec.seed,
    p1: { name: "A", team: spec.packs[0] },
    p2: { name: "B", team: spec.packs[1] },
  });
  const out = [];
  try {
    b.makeChoices(...orders);
    b.sendUpdates();
    let i = 0;
    while (i < rows.length) {
      const batch = rows[i].batch;
      while (i < rows.length && rows[i].batch === batch) {
        const r = rows[i++];
        const side = b.sides[r.seat];
        if (r.seat === spec.seat) {
          // Positions are mutable after a switch. This archive has unique member names.
          const names = new Set(side.pokemon.map(x => x.name));
          if (names.size !== side.pokemon.length) throw Error("Ambiguous team member names");
          const active = side.active[0];
          const target = r.command.startsWith("switch ")
            ? side.pokemon[Number(r.command.split(" ")[1]) - 1]
            : null;
          out.push({
            turn: b.turn, batch, active: active.name, hp: active.hp,
            forced: !!side.activeRequest.forceSwitch,
            target: target?.name ?? null,
            sidehp: Object.fromEntries(side.pokemon.map(x => [x.name, x.hp])),
            weather: b.field.weather, duration: b.field.weatherState.duration ?? null,
          });
        }
        if (!side.choose(r.command)) throw Error("Rejected " + r.command + " on turn " + b.turn);
      }
      b.commitChoices();
      b.sendUpdates();
    }
    if (!b.ended || b.turn !== outcome.turns || b.winner !== outcome.winner) {
      throw Error("Terminal mismatch in " + spec.id);
    }
    return out;
  } finally {
    b.destroy();
  }
}

process.stdout.write(JSON.stringify(games.map(replay)));
