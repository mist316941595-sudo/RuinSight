"""Play registered 6v6 games with the bundled simultaneous referee and save checked receipts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from time import monotonic, perf_counter, sleep
import traceback


HERE = Path(__file__).resolve().parent
RELEASE = Path(os.environ.get("RUINSIGHT_RELEASE", HERE.parents[1] / "local" / "release")).resolve()
RESEARCH = HERE.parent / "turn-lab"
CACHE = Path(os.environ.get("RUINSIGHT_CACHE", HERE.parents[1] / "local" / "cache" / "gen9ou-lab")).resolve()
HIST = CACHE / 'turn/framework-ab-20261201/foul-external-v1'
METAMON = CACHE / 'metamon-source'
FOUL_COMMIT = 'ff226370f731908a8eecd4da941a261971bea449'
FOUL_ENGINE = 'c78ffe18f9da89f6a838e89c4dcb5f36e5e8cd387fa487927545e9f3e4e32752'
KADABRA_WEIGHTS = '5f266999409eb4c8cb9bf18a8bbd873585a3dca0b275e95017ab63d7fb92eab2'
ROTOM_WEIGHTS = 'acb2a87d409422e86cc93e2552b2d20dc888a2eac35fc9ee54d166d6ace80b1d'
ARMS = ('ruinsight', 'kakuna', 'foul')
RIVALS = ('kadabra4', 'laplace', 'rotomai')
RUINSIGHT_TRANSPORT = 'room-feed-preview-v1'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode() + b'\n'
    if path.suffix == '.gz':
        raw = gzip.compress(raw, mtime=0, compresslevel=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.part')
    tmp.write_bytes(raw)
    tmp.replace(path)


def configure(out, device):
    native = RELEASE / 'native'
    lab = RELEASE / 'releases/dd8112f30580b7c6bb/gen9ou-research/turn-lab'
    temp = out / 'temp'
    temp.mkdir(parents=True, exist_ok=True)
    paths = [RELEASE / p for p in ('app', 'tools/site', 'candidate', 'support', 'pinned')]
    paths += [lab / 'counterfactual', lab / 'gpu-pilot', lab, native / 'foul-play', METAMON,
              native / 'win_amd64', RESEARCH, RESEARCH / 'counterfactual', HERE]
    env = dict(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', PYTHONUTF8='1',
               EXPERT_LAB=str(lab), SHOWDOWN_SIM=str(RELEASE / 'showdown/dist/sim'),
               FOUL_SOURCE=str(native / 'foul-play'), GEN9_LOCAL_FOUL_PACKAGES=str(native / 'win_amd64'),
               GEN9_PACKAGED_NATIVE=str(native / 'win_amd64'), TURN_CACHE=str(temp),
               TEMP=str(temp), TMP=str(temp), METAMON_CACHE_DIR=str(CACHE / "metamon"),
               HF_HOME=str(out / 'hf-cache'), TORCH_HOME=str(out / 'torch-cache'),
               WANDB_MODE='disabled', TORCH_COMPILE_DISABLE='1', MKL_THREADING_LAYER='SEQUENTIAL',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               CF4_ASSETS='weights/actor', CF4_RUNTIME='weights/runtime', CF4_LEAF='weights/leaves',
               PAIR_HEAD='weights/foundation-v2/calibrated/reference.pt',
               RIVAL_DONORS=str(RELEASE / 'data/public-donors.json'), PAIR_DEVICE=device)
    return dict(os.environ, **env)


def seed_for(spec, seat):
    payload = json.dumps([spec['id'], spec['seed'], seat], separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


class Frozen:
    def __init__(self, stack, role, preview):
        from player import NodePipe
        from score import Players

        self.role = role
        self.preview = preview
        params = read(RELEASE / 'pinned/registration.json')
        if role == 'ruinsight':
            from unittest.mock import patch
            import live_neural_arena
            from one_native_seat import OneNativeSeat

            with patch.object(live_neural_arena, 'NativeSeats', OneNativeSeat):
                self.players = Players(stack, params)
        else:
            self.players = Players(stack, params)
        self.menu = NodePipe(RELEASE / 'app/menu.cjs')
        stack.callback(self.menu.close)

    def begin(self, spec, seat, preview):
        from player import Room
        from room_feed import RoomFeed

        self.seat, self.room, self.request = seat, None, 1
        seed = seed_for(spec, seat)
        if self.role == 'ruinsight':
            self.players.native.activate(seat)
            self.room = Room(self.players, self.preview, self.menu,
                             f'battle-gen9ou-holdout-{spec["id"]}', seat, spec['packs'][seat], seed)
            self.feed = RoomFeed(self.room)
            self.intro = preview['lines']
            order = self.frame(preview['req'], self.intro)['command']
        else:
            # The same upstream checkpoint and greedy action rule as the frozen league.
            self.players.reset(1-seat, 'released_kakuna', int(seed[:7], 16))
            order = self.preview.order(preview['req'], preview['lines'], seat)
        return order

    def frame(self, req, lines):
        request = '|request|' + json.dumps(dict(req, rqid=self.request))
        self.feed.ingest('\n'.join(['>' + self.room.room, *lines, request]))
        answer = self.feed.decide()
        if answer.get('status') != 'choice' or not answer.get('send'):
            raise ValueError(answer)
        return answer

    def turn(self, p):
        if self.room:
            self.request += 1
            lines = p['lines']
            if self.request == 2:
                assert lines[:len(self.intro)] == self.intro
                lines = lines[len(self.intro):]
            ans = self.frame(p['req'], lines)
            if ans['reason'].startswith('public_tracker_'):
                raise RuntimeError(f'RuinSight public-state tracking failed at request {self.request}: {ans["reason"]}')
            fields = ('reason', 'anchor', 'cross_checked', 'nominated', 'confirmed', 'expanded')
            return ans['command'], {key: ans[key] for key in fields}
        packet = {k: p[k] for k in ('lines', 'req', 'legal', 'own', 'preview') if k in p}
        row, command, info = self.players.choose(self.seat, packet)
        self.players.commit(self.seat, row, command, False)
        return command, info

    def end(self, finished):
        if self.room and finished:
            self.room.accept()
        self.players.flush()


class Foul:
    def __init__(self):
        from framework_foul_benchmark import External, STATS

        source = HIST / ('foul-play-' + FOUL_COMMIT)
        engine = HIST / 'engine046'
        for rel, pin in read(HIST / 'suite-v2/upstream-source.json').items():
            assert sha(source / rel) == pin, rel
        assert sha(source / 'data/smogon_stats_cache/gen9ou-0.json') == STATS
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (engine, source))),
                   FOUL_HISTORIC=str(source), FOUL_HISTORIC_ENGINE=str(engine),
                   HOLDOUT_FOUL_ADAPTER=str(RESEARCH / 'counterfactual'))
        self.external = External.__new__(External)
        self.external.traffic = Counter()
        self.external.child = subprocess.Popen([sys.executable, '-u', '-B', str(HERE / 'foul_seat.py')],
                                                cwd=source, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            ready = self.external.ready = json.loads(self.external.child.stdout.readline())
            assert (ready['ready'], ready['engine'], ready['search_ms'], ready['processes']) == (True, FOUL_ENGINE, 500, 4)
        except Exception:
            self.external.close()
            raise

    def begin(self, spec, seat, preview):
        self.external.seat = seat
        ans = self.external.ask(dict(op='preview', player=preview, seed=seed_for(spec, seat)))
        return 'team ' + ans['command'].split('|')[0].split()[1]

    def turn(self, p):
        cmd, info = self.external.turn(p)
        answer = info['response']
        return cmd, dict(worlds=answer['worlds'], visits=sum(answer['visits']))

    def end(self, finished):
        pass


class Kadabra:
    def __init__(self, device, preview):
        import copy
        import gin
        import gymnasium as gym
        import numpy as np
        import torch
        from amago import cli_utils
        from amago.agent import MultiTaskAgent
        from amago.nets.traj_encoders import TformerTrajEncoder
        from kakuna import WindowAttention
        from kakuna_observation import PacketObserver
        from metamon.rl.metamon_to_amago import MetamonPerceiverTstepEncoder
        from metamon.rl.pretrained import get_pretrained_model

        self.preview = preview
        self.torch, self.np, self.device = torch, np, device
        self.observer = PacketObserver()
        self.spec = self.observer.spec = get_pretrained_model('Kadabra4')
        ckpt = HERE / 'external/kadabra4-policy_epoch_50.pt'
        assert self.spec.default_checkpoint == 50 and sha(ckpt) == KADABRA_WEIGHTS
        gin.clear_config()
        cli_utils.use_config(self.spec.base_config, [self.spec.model_gin_config_path,
                                                   self.spec.train_gin_config_path], finalize=False)
        gin.bind_parameter('TformerTrajEncoder.attention_type', WindowAttention)
        obs = copy.deepcopy(self.spec.observation_space.gym_space)
        obs['illegal_actions'] = gym.spaces.Box(0, 1, (13,), dtype=bool)
        torch.set_num_threads(1)
        self.net = MultiTaskAgent(obs_space=obs, rl2_space=gym.spaces.Box(-np.inf, np.inf, (14,), dtype=np.float32),
                                  action_space=self.spec.action_space.gym_space, max_seq_len=128,
                                  tstep_encoder_type=MetamonPerceiverTstepEncoder,
                                  traj_encoder_type=TformerTrajEncoder)
        self.net.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
        self.net.on_checkpoint_loaded(is_resume=False)
        self.net.eval().to(device)
        self.layers = [m for m in self.net.modules() if isinstance(m, WindowAttention)]
        assert len(self.layers) == 8
        for layer in self.layers:
            layer.window = 96

    def begin(self, spec, seat, preview):
        self.seat, self.game = seat, spec['id']
        self.observer.slots.clear()
        self.random = random.Random(seed_for(spec, seat))
        return self.preview.order(preview['req'], preview['lines'], seat)

    def turn(self, packet):
        from orders import canonical

        np, torch = self.np, self.torch
        obs, rl2, legal = self.observer.observe(dict(packet, slot=0, game=self.game))
        slot = self.observer.slots[0]
        if slot['fallback']:
            raise ValueError('Kadabra4 has no legal model action for this player view')
        with torch.inference_mode():
            obs = {key: torch.as_tensor(np.asarray(value), device=self.device)[None, None]
                   for key, value in obs.items()}
            rl2 = torch.as_tensor(rl2, device=self.device)[None, None]
            ids = torch.zeros(1, dtype=torch.long, device=self.device)
            steps = torch.tensor([slot['step']], device=self.device)
            tokens = self.net.tstep_encoder(obs, rl2)
            try:
                for layer in self.layers:
                    layer.online = (ids, steps, 1)
                states, _ = self.net.traj_encoder(tokens, steps[:, None, None])
            finally:
                for layer in self.layers:
                    layer.online = None
            dist = self.net.actor(states, straight_from_obs={'illegal_actions': obs['illegal_actions']})
            probs = dist.probs[0, 0, -1].float().cpu().tolist()
        choices = sorted(legal)
        choice, = self.random.choices(choices, weights=[probs[i] for i in choices])
        slot.update(action=choice, step=slot['step']+1)
        return canonical(legal[choice], packet['req']), dict(slot=choice, probability=probs[choice])

    def end(self, finished):
        pass


class ExternalPolicy:
    def __init__(self, stack, rival):
        from score_io import Process

        external = HERE / 'external'
        paths = [external / p for p in ('laplace-engine', 'laplace-transitive', 'laplace-deps', 'laplace/src')]
        paths += [RESEARCH, HERE]
        if rival == 'rotomai':
            repo = external / 'rotomai'
            weights = repo / 'checkpoints/ppo_v26b_s0/iter_320.pt'
            assert sha(weights) == ROTOM_WEIGHTS
            paths.insert(0, repo)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
        if rival == 'rotomai':
            env['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
            env['HOLDOUT_ROTOM_WEIGHTS'] = str(weights)
        cmd = [sys.executable, '-B', '-u', str(HERE / 'laplace_seat.py'), rival]
        self.process = stack.enter_context(Process(cmd, env=env, cwd=external / 'laplace'))
        self.ready = self.process.ask('info')

    def begin(self, spec, seat, preview):
        return self.process.ask('preview', player=preview, own_pack=spec['packs'][seat], seed=seed_for(spec, seat))

    def turn(self, packet):
        from orders import canonical

        answer = self.process.ask('turn', player={k: packet[k] for k in ('lines', 'req', 'seat')})
        choice = answer.pop('command')
        if choice == 'default' and len(packet['legal']) == 1:
            return packet['legal'][0], answer
        return canonical(choice, packet['req']), answer

    def end(self, finished):
        self.process.ask('end')


def timed_turn(participant, packet):
    started = perf_counter()
    command, detail = participant.turn(packet)
    return command, detail, perf_counter() - started


def match(players, spec, progress_every=0, overlap_rival=False):
    from player import NodePipe
    from run import verify_game

    judge = NodePipe(RELEASE / 'judge.cjs')
    active = []
    rows, seconds = [], Counter()
    search = Counter()
    finished = False
    started = perf_counter()
    rival_seat = 1 - spec['seat']
    rival_pool = ThreadPoolExecutor(max_workers=1) if overlap_rival else None
    try:
        response = judge.ask(spec)
        orders = []
        for i, preview in enumerate(response['previews']):
            active.append(players[i])
            order = players[i].begin(spec, i, preview)
            if not re.fullmatch(r'team [1-6]{6}', order) or len(set(order[5:])) != 6:
                raise ValueError(f'Invalid preview from seat {i}: {order}')
            orders.append(order)
        judge.send({'orders': orders})
        while True:
            batch = judge.receive()
            if 'outcome' in batch:
                result = batch['outcome']
                break
            packets = batch['packets']
            actions = {}
            concurrent = rival_pool is not None and len(packets) == 2
            if concurrent:
                # The two players each receive their own packet. Both choices are
                # collected before any command is submitted to the referee.
                rival_packet = next(p for p in packets if p['seat'] == rival_seat)
                rival_choice = rival_pool.submit(timed_turn, players[rival_seat], rival_packet)
            choices = {p['seat']: timed_turn(players[p['seat']], p) for p in packets
                       if not concurrent or p['seat'] != rival_seat}
            if concurrent:
                choices[rival_seat] = rival_choice.result()
            for p in packets:
                seat = p['seat']
                command, detail, duration = choices[seat]
                seconds[seat] += duration
                if command not in p['legal']:
                    raise ValueError(f'Seat {seat}: illegal {command} in {p["legal"]}')
                actions[str(seat)] = command
                rows.append(dict(batch=batch['batch'], seat=seat, command=command, legal=p['legal'],
                                 detail=detail, elapsed_s=round(duration, 5)))
                if 'cross_checked' in detail:
                    search.update(choices=1, checked=int(detail['cross_checked']),
                                  nominated=int(detail['nominated']), confirmed=int(detail['confirmed']),
                                  changed=int(command != detail['anchor']))
            judge.send(dict(batch=batch['batch'], actions=actions))
            if progress_every and (batch['batch'] + 1) % progress_every == 0:
                print(f'{spec["id"]} batch={batch["batch"]+1} search={dict(search)} seconds={perf_counter()-started:.1f}', flush=True)
        checked = verify_game(dict(spec=spec, orders=orders), rows, result)
        if search and not search['checked']:
            raise RuntimeError('RuinSight completed the game without exercising the frozen search.')
        finished = True
        return dict(outcome=result, replay=checked, orders=orders, rows=rows, search=dict(search),
                    seconds=round(perf_counter()-started, 3), choice_seconds=dict(seconds),
                    overlap_rival=overlap_rival)
    finally:
        if rival_pool is not None:
            rival_pool.shutdown(wait=True)
        judge.close()
        for participant in active:
            participant.end(finished)


def register_pilot():
    bank = read(HERE / 'team-bank.json')['teams']
    sample = [next(row for row in bank if row['style'] == style)
              for style in ('offense', 'bulky_offense', 'balance', 'stall')]
    rows = []
    for i, (first, second, seat) in enumerate(((0, 1, 0), (2, 3, 1), (0, 3, 0))):
        teams = [sample[first], sample[second]]
        rows.append(dict(id=f'p{i}', pair=i, packs=[r['pack'] for r in teams], seat=seat,
                         teams=[r['id'] for r in teams], styles=[r['style'] for r in teams],
                         seed=[1427, 8539, 29638, 56241+i]))
    return {'design': 'Transport pilot. Excluded from scored generalization.', 'cases': rows}


def run(args):
    from player import Preview

    args.out.mkdir(exist_ok=True, parents=True)
    sys.stdout = sys.stderr
    registered = register_pilot() if args.pilot else read(args.registration)
    jobs = registered['cases']
    if args.pilot:
        jobs = jobs[ARMS.index(args.arm):ARMS.index(args.arm)+1]
    else:
        jobs = [j for j in jobs if j['group'] % args.shards == args.shard]
        if args.first_group is not None:
            jobs = [j for j in jobs if args.first_group <= j['group'] < args.last_group]
        if args.case_id:
            jobs = [j for j in jobs if j['id'] in args.case_id]
            if len(jobs) != len(set(args.case_id)):
                raise ValueError('A requested registered case was outside the selected shard.')
        if args.arm == 'ruinsight':
            jobs.sort(key=lambda case: case['seat'])
    run_directory = args.out / f'{args.arm}-vs-{args.rival}'
    run_directory.mkdir(exist_ok=True, parents=True)
    enrollment = None if args.pilot else sha(args.registration)
    parent = registered.get('parent_registration')
    transport = RUINSIGHT_TRANSPORT if args.arm == 'ruinsight' else None
    with ExitStack() as stack:
        preview = Preview() if args.arm != 'foul' or args.rival == 'kadabra4' else None
        arm = Foul() if args.arm == 'foul' else Frozen(stack, args.arm, preview)
        if args.arm == 'foul':
            stack.callback(arm.external.close)
        rival = Kadabra(args.rival_device, preview) if args.rival == 'kadabra4' else ExternalPolicy(stack, args.rival)
        print(f'{args.arm} vs {args.rival}: {len(jobs)} games on shard {args.shard}/{args.shards}', flush=True)
        consecutive_errors = 0
        runtime_certificate = None
        for spec in jobs:
            if args.stop_file and args.stop_file.exists():
                print('Worker released at a game boundary.', flush=True)
                break
            stamp = run_directory / (spec['id'] + '.json.gz')
            if stamp.exists():
                prior = json.loads(gzip.decompress(stamp.read_bytes()))
                if transport and prior.get('transport') != transport:
                    raise ValueError(f'{stamp} belongs to an older RuinSight transport; use a new output directory.')
                inherited = parent and prior['registration'] == parent and spec['group'] < 32
                assert (prior['registration'] == enrollment or inherited) and prior['spec'] == spec
                if not args.retry_technical or 'error' not in prior or prior.get('retry_of'):
                    continue
                first = run_directory / 'first-attempt' / stamp.name
                write(first, prior)
                retry_of = sha(first)
            else:
                retry_of = None
            if transport and not args.pilot and runtime_certificate is None:
                from audit_observation_copy import certify_for_run

                runtime_certificate = certify_for_run(arm, args.out, enrollment)
                if runtime_certificate:
                    print(f'Frozen search runtime certified: {runtime_certificate}', flush=True)
            seats = (arm, rival) if spec['seat'] == 0 else (rival, arm)
            try:
                if runtime_certificate:
                    from search_speed import install

                    with ExitStack() as runtime:
                        speed = install(runtime)
                        result = match(seats, spec, args.progress_every, args.overlap_rival)
                    result['execution'] = dict(certificate=runtime_certificate, **speed)
                else:
                    result = match(seats, spec, args.progress_every, args.overlap_rival)
            except Exception as error:
                result = dict(error=repr(error), traceback=traceback.format_exc(),
                              outcome=dict(score=None, terminal_reason='technical_unresolved'))
            if retry_of:
                result['retry_of'] = retry_of
            write(stamp, dict(spec=spec, arm=args.arm, rival=args.rival, registration=enrollment,
                              transport=transport, **result))
            print(spec['id'], result['outcome'], result.get('seconds'), result.get('error', ''), flush=True)
            consecutive_errors = consecutive_errors + 1 if 'error' in result else 0
            if consecutive_errors >= 3:
                raise RuntimeError('Three consecutive technical failures stopped this shard.')


def wait_for_local_slot(args, activation):
    limit = activation.get('local_worker_limit')
    if not limit or not args.stop_file:
        return True
    import psutil

    status = args.out.parent / 'queue-status.json'
    lane = f'{args.rival}-{args.shard}'
    process = psutil.Process()
    lineage = {process.pid, *(p.pid for p in process.parents())}
    started, last_notice = monotonic(), None
    while not args.stop_file.exists():
        try:
            members = read(status)['active']
        except (FileNotFoundError, PermissionError):
            members = {}
        if members.get(lane) in lineage:
            ordered = []
            for member, pid in members.items():
                try:
                    ordered.append((psutil.Process(pid).create_time(), pid, member))
                except psutil.NoSuchProcess:
                    continue
            if lane in {item[2] for item in sorted(ordered)[:limit]}:
                return True
            now = monotonic()
            if last_notice is None or now - last_notice >= 60:
                print(f'{lane} is waiting for one of {limit} local memory slots.', flush=True)
                last_notice = now
        elif monotonic() - started >= 30:
            return True
        sleep(3)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--rival', required=True, choices=RIVALS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--rival-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--registration', type=Path, default=HERE / 'registration-256.json')
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--first-group', type=int)
    parser.add_argument('--last-group', type=int)
    parser.add_argument('--case-id', action='append')
    parser.add_argument('--progress-every', type=int, default=0)
    parser.add_argument('--overlap-rival', action='store_true')
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--retry-technical', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error('Require 0 <= shard < shards')
    if (args.first_group is None) != (args.last_group is None):
        parser.error('Group range requires both endpoints.')
    if args.overlap_rival and (args.arm, args.rival) != ('ruinsight', 'laplace'):
        parser.error('The separate Laplace process is required for overlapping seat work.')
    child = os.environ.get('HOLDOUT_ARENA_CHILD')
    activation_file = args.out.parent / '性能核验/启用快路径.json'
    activation = read(activation_file) if not child and activation_file.exists() else {}
    if args.stop_file and args.stop_file.exists():
        if (args.stop_file.read_text(encoding='utf-8') == 'Switch to checked equivalent runtime at the next completed game.'
                and any(args.stop_file.resolve() == Path(lane['marker']) for lane in activation.get('drain', []))):
            # A legacy supervisor may reuse the old stop-file name after collecting that worker's exit.
            args.stop_file.unlink()
        else:
            print('Worker released before loading a match.', flush=True)
            return 0
    if not child:
        if not wait_for_local_slot(args, activation):
            print('Worker released before loading a match.', flush=True)
            return 0
        lane = f'{args.arm}-vs-{args.rival}-{args.shard}'
        env = configure(args.out.resolve() / 'runtime' / lane, args.device)
        env['HOLDOUT_ARENA_CHILD'] = '1'
        return subprocess.run([sys.executable, '-B', '-X', 'utf8', '-u', __file__, *sys.argv[1:]],
                              cwd=RELEASE, env=env).returncode
    run(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
