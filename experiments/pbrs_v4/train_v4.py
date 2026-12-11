import argparse, hashlib, json, os, pickle, random, subprocess, sys, time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as wait_futures
from pathlib import Path
import numpy as np
import torch
from oc2rl.bridge import load_games
from teacher_policy.model import joint
from teacher_policy.ppo import advantages, save, restore
from world_model.model import WorldModel
from policy import Policy

ROOT = Path(__file__).resolve().parent
DEFAULT_GAMES = ROOT.parent.parent / 'rl' / 'games.toml'


def fingerprint(m):
    h = hashlib.sha256()
    for v in m.state_dict().values():
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def batch_tensor(obs_list):
    return {k: torch.as_tensor(np.stack([o[k] for o in obs_list]), device='cuda') for k in obs_list[0]}


def log(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, allow_nan=False) + '\n')


def resolve_games(args):
    if args.games is not None:
        return load_games(args.games)
    if args.port is not None:
        return [('127.0.0.1', args.port)]
    if DEFAULT_GAMES.exists():
        return load_games(DEFAULT_GAMES)
    return [('127.0.0.1', 15777)]


class GameWorker:
    def __init__(self, python_exe, host, port):
        self.host, self.port = host, port
        self.label = f'{host}:{port}'
        self.proc = subprocess.Popen(
            [python_exe, '-u', str(ROOT / 'game_worker.py'), str(host), str(port)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self._pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.state = None
        self.begin = 0.0
        self.traj = []

    def send(self, cmd, arg=None):
        def _rpc():
            pickle.dump((cmd, arg), self.proc.stdin, protocol=4)
            self.proc.stdin.flush()
            return pickle.load(self.proc.stdout)

        self.future = self._pool.submit(_rpc)

    def recv(self):
        res = self.future.result()
        self.future = None
        return res

    def close(self):
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=5)
        finally:
            self._pool.shutdown(wait=False)


def update(p, opt, trajectories):
    all_obs, all_acts, all_old, all_z, all_adv, all_ret = [], [], [], [], [], []
    for traj in trajectories:
        obs_list, acts, lps, values, nexts, rewards, terms, truncs, z = zip(*traj)
        adv, ret = advantages(
            torch.tensor(rewards, device='cuda', dtype=torch.float32),
            torch.tensor(values, device='cuda', dtype=torch.float32),
            torch.tensor(nexts, device='cuda', dtype=torch.float32),
            torch.tensor(terms, device='cuda', dtype=torch.bool),
            torch.tensor(truncs, device='cuda', dtype=torch.bool),
        )
        all_obs.extend(obs_list)
        all_acts.append(np.stack(acts))
        all_old.append(np.asarray(lps, dtype=np.float32))
        all_z.append(np.asarray(z, dtype=np.float32))
        all_adv.append(adv)
        all_ret.append(ret)

    obs = batch_tensor(all_obs)
    acts = torch.as_tensor(np.concatenate(all_acts, axis=0), device='cuda', dtype=torch.long)
    old = torch.as_tensor(np.concatenate(all_old, axis=0), device='cuda', dtype=torch.float32)
    z = torch.as_tensor(np.concatenate(all_z, axis=0), device='cuda', dtype=torch.float32)
    adv = torch.cat(all_adv)
    ret = torch.cat(all_ret)
    metrics = []
    for _ in range(10):
        for idx in torch.randperm(len(adv), device=adv.device).split(256):
            b = {k: v[idx] for k, v in obs.items()}
            logits, v, q = p(b, z[idx])
            _, lp, ent = joint(logits, b['chef_mask'], acts[idx])
            lr = lp - old[idx]
            ratio = lr.exp()
            a = adv[idx]
            a = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)
            policy = -torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a).mean()
            vf = (v - ret[idx]).square().mean()
            aux = (q - ret[idx]).square().mean()
            loss = policy + .5 * vf + .1 * aux - .01 * ent.mean()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p.parameters(), .5, error_if_nonfinite=True)
            opt.step()
            metrics.append([float(t.detach()) for t in (policy, vf, aux, ent.mean(), (ratio - 1 - lr).mean(), ((ratio - 1).abs() > .2).float().mean())])
    assert len(metrics) == 10 * ((len(adv) + 255) // 256)
    return dict(zip(('actor', 'critic', 'aux', 'entropy', 'kl', 'clip_fraction'), np.mean(metrics, 0)))


def run(args):
    games = resolve_games(args)
    target_episodes = args.episodes_per_round or max(2, len(games))
    d = args.output
    if not args.check_only:
        d.mkdir(exist_ok=args.resume, parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    ck = args.wm_checkpoint
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    assert sha == 'c89ccab55c253e3763e1e0528778b77dc6c798ed1168aa1fc0f19d18419f58ad'
    w = WorldModel()
    data = torch.load(ck, map_location='cpu', weights_only=False)
    assert data['epoch'] == 17 and data['scales']
    w.load_state_dict(data['model'])
    del data
    w.eval().requires_grad_(False)
    w.cuda()
    p = Policy(w).cuda()
    opt = p.optimizer()
    frozen = fingerprint(w)
    assert not {v.data_ptr() for v in w.parameters()} & {v.data_ptr() for v in p.parameters()}
    cfg = dict(source_sha=sha, aux_coef=.1, seed=42, reward='V4', anchor_step=234180)
    start = 0
    if args.resume or args.from_round20:
        source = d / 'latest.pt' if args.resume else ROOT / 'round_20.pt'
        last = restore(source, p, opt)
        assert last['config'] == cfg
        start = last['updates']
        if args.from_round20:
            assert start == 20 and last['step'] == 286220 and opt.state
        if args.check_only:
            print('Verified checkpoint:', source, 'round', start, 'step', last['step'])
            print('Resolved games:', [f'{h}:{pt}' for h, pt in games], 'episodes_per_round:', target_episodes)
            return
        if last['step'] >= args.target_steps:
            raise ValueError('target already reached')
    else:
        initial = torch.load(args.v3_checkpoint, map_location='cpu', weights_only=False)
        assert (initial['updates'], initial['step']) == (10, 234180)
        p.load_state_dict(initial['model'], strict=True)
        assert not opt.state

    print('Using games:', [f'{h}:{pt}' for h, pt in games], 'episodes_per_round:', target_episodes, flush=True)
    workers = [GameWorker(args.game_python, host, port) for host, port in games]
    try:
        step = last['step'] if args.resume or args.from_round20 else 234180
        rnd = start
        while step < args.target_steps:
            rnd += 1
            episode_count = 0
            committed = step
            simulated = 0.
            counts = Counter()
            completed_trajs = []
            stats = []
            tt = time.perf_counter()
            ms = 0.
            modules = [p.state, p.actor, p.critic, p.q]
            before = list(map(fingerprint, modules))

            started = workers[:min(len(workers), target_episodes)]
            for wk in started:
                wk.traj = []
                wk.send('reset')
            active = []
            for wk in started:
                wk.state = wk.recv()
                wk.begin = wk.state['time']
                active.append(wk)
            resetting = []
            last_x = None

            while episode_count < target_episodes:
                if resetting:
                    if not active:
                        wait_futures([wk.future for wk in resetting], return_when=FIRST_COMPLETED)
                    still_resetting = []
                    for wk in resetting:
                        if wk.future.done():
                            wk.state = wk.recv()
                            wk.begin = wk.state['time']
                            wk.traj = []
                            active.append(wk)
                        else:
                            still_resetting.append(wk)
                    resetting = still_resetting

                x_batch = batch_tensor([wk.state['obs'] for wk in active])
                last_x = {k: v[:1] for k, v in x_batch.items()}
                prev_batch = torch.as_tensor(np.stack([wk.state['prev'] for wk in active]), device='cuda', dtype=torch.long)
                with torch.no_grad():
                    logits, v_batch = p(x_batch)
                    a_batch, lp_batch, _ = joint(logits, x_batch['chef_mask'])
                    cmd_batch = a_batch[:, :2]
                    tick = time.perf_counter()
                    out_batch = w.predict(x_batch, action=cmd_batch, prev_action=prev_batch)
                    ms += time.perf_counter() - tick

                cmd_np = cmd_batch.cpu().numpy()
                a_np = a_batch.cpu().numpy()
                lp_np = lp_batch.cpu().numpy()
                v_np = v_batch.cpu().numpy()
                out_np = {k: t.cpu().numpy() for k, t in out_batch.items()}

                for i, wk in enumerate(active):
                    wk.send('step', (cmd_np[i], {k: v[i] for k, v in out_np.items()}))
                next_states = [wk.recv() for wk in active]

                with torch.no_grad():
                    _, nv_batch = p(batch_tensor([n['obs'] for n in next_states]))
                nv_np = nv_batch.cpu().numpy()

                still_active = []
                finished = []
                for i, (wk, n) in enumerate(zip(active, next_states)):
                    if n.get('audit'):
                        with (d / 'plate_events.jsonl').open('a') as af:
                            for record in n['audit']:
                                af.write(json.dumps(record) + '\n')
                    for event, detail in n['events']:
                        counts[event] += 1
                        if event == 'take_pot' and detail in ('Completed', 'OverDoing'):
                            counts['safe_lift'] += 1
                        if event == 'cooking_state' and detail[1] == 'Ruined':
                            counts['burnt'] += 1
                        if event == 'assembly_prefix' and len(detail[0]) == 1:
                            counts['two_food_plate'] += 1
                    pr = n['forecast']
                    real = n['real']
                    z = [pr['delta_task'], pr['delta_nav']]
                    wk.traj.append((wk.state['obs'], a_np[i], float(lp_np[i]), float(v_np[i]), float(nv_np[i]), n['reward'], n['term'], n['trunc'], z))
                    stats.append([n['native'], 5 * real['f_task'], 5 * real['f_nav'], *z, abs(z[0] - real['delta_task']), abs(z[1] - real['delta_nav'])])
                    step += 1
                    simulated += n['time'] - wk.state['time']
                    if n['deliveries'] > wk.state['deliveries'] and not (d / 'first_delivery.pt').exists():
                        save(d / 'first_delivery.pt', p, opt, cfg, committed, rnd - 1)
                        log(d / 'deliveries.jsonl', dict(first_step=step, new_steps=step - 234180, game=wk.label))
                    wk.state = n
                    if n['term'] or n['trunc']:
                        log(d / 'episodes.jsonl', dict(
                            step=step,
                            game=wk.label,
                            score=n['score'],
                            deliveries=n['deliveries'],
                            per_minute=60 * n['deliveries'] / max(1e-6, n['time'] - wk.begin),
                            terminated=n['term'],
                            truncated=n['trunc'],
                        ))
                        completed_trajs.append(wk.traj)
                        wk.traj = []
                        episode_count += int(n['term'])
                        finished.append(wk)
                    else:
                        still_active.append(wk)
                    if step == committed + 1 or step % 128 == 0:
                        print('sample', step, flush=True)

                for wk in finished:
                    if episode_count + len(still_active) + len(resetting) < target_episodes:
                        wk.send('reset')
                        resetting.append(wk)
                active = still_active

            rollout_steps = sum(len(t) for t in completed_trajs)
            speed = simulated / (time.perf_counter() - tt)
            row = update(p, opt, completed_trajs)
            assert fingerprint(w) == frozen and all(fingerprint(m) != h for m, h in zip(modules, before))
            save(d / 'latest.pt', p, opt, cfg, step, rnd)
            if rnd % 10 == 0:
                save(d / f'round_{rnd}.pt', p, opt, cfg, step, rnd)
            if rnd == 1 and last_x is not None:
                check = Policy(w).cuda()
                check.load_state_dict(torch.load(d / 'latest.pt', map_location='cpu', weights_only=False)['model'])
                with torch.no_grad():
                    assert torch.equal(check(last_x)[0], p(last_x)[0])
            row.update(events=dict(counts))
            row.update(
                round=rnd,
                step=step,
                num_envs=len(games),
                fps=rollout_steps / (time.perf_counter() - tt),
                wm_ms=1000 * ms / rollout_steps,
                rollout_steps=rollout_steps,
                natural_episodes=episode_count,
                sampling_sim_per_wall=speed,
            )
            row.update(zip(('native', 'task_reward', 'nav_reward', 'pred_task', 'pred_nav', 'task_error', 'nav_error'), np.mean(stats, 0)))
            log(d / 'rounds.jsonl', row)
            print(row, flush=True)
            records = [json.loads(line) for line in (d / 'rounds.jsonl').read_text().splitlines()]
            table = '<tr>' + ''.join('<th>' + k + '</th>' for k in row) + '</tr>' + ''.join(
                '<tr>' + ''.join(
                    '<td>' + (json.dumps(v, sort_keys=True) if isinstance(v, dict) else format(v, '.5g')) + '</td>'
                    for v in [r.get(k, float('nan')) for k in row]
                ) + '</tr>'
                for r in records
            )
            (d / 'report.html').write_text('<meta charset=utf-8><style>body{background:#faf9f6;color:#354443;font:14px system-ui}td,th{padding:5px}</style><h1>WM-guided PPO V4</h1><table>' + table + '</table>')
    finally:
        for wk in workers:
            wk.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wm-checkpoint', type=Path, default=ROOT / 'epoch_17.pt')
    parser.add_argument('--v3-checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--resume', action='store_true')
    group.add_argument('--from-round20', action='store_true')
    parser.add_argument('--target-steps', type=int, default=286220)
    parser.add_argument('--games', type=Path, default=None, help='games.toml path (default: ../../rl/games.toml if present)')
    parser.add_argument('--port', type=int, default=None, help='single local Bridge port override')
    parser.add_argument('--episodes-per-round', type=int, default=None, help='natural episodes per PPO update (default: max(2, num_games))')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--game-python', default=sys.executable)
    run(parser.parse_args())
