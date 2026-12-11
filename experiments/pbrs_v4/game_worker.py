"""Gym/PBRS worker for the existing Python 3.11 game environment."""
import pickle
import sys
import numpy as np
from oc2rl.env import OC2Env
from wm_pbrs_one_step.adapter import progress, legacy_inputs
from potential_shaping_v4.reward import evaluate, boundary


def potential(obs):
    result=evaluate(legacy_inputs(obs))
    nav=result['navigation_potential']
    value=np.array([result['phi']-nav,nav])
    if not np.isfinite(value).all():raise ValueError('invalid forecast')
    return value

def main():
    from uuid import uuid4
    from pathlib import Path
    import json
    from plate_audit import plate_events
    if len(sys.argv) == 3 and sys.argv[1].isdigit():
        host, port, audit_dir = '127.0.0.1', int(sys.argv[1]), Path(sys.argv[2])
    elif len(sys.argv) >= 3:
        host, port = sys.argv[1], int(sys.argv[2])
        audit_dir = Path(sys.argv[3]) if len(sys.argv) >= 4 else None
    else:
        host, port, audit_dir = '127.0.0.1', int(sys.argv[1]), None
    env = OC2Env(host=host, port=port, levels=[2], frames_per_step=6)
    try:
        while True:
            try:
                command, arg = pickle.load(sys.stdin.buffer)
            except EOFError:
                return
            if command == 'close':
                return
            if command == 'reset':
                episode=uuid4().hex; step=0
                obs, info = env.reset(options={'level': 2})
            elif command == 'step':
                act, predicted = arg
                forecast = progress(phi, potential(predicted), boundary='unknown')
                obs, native, term, trunc, info = env.step(act.flatten())
            else:
                raise ValueError(command)
            snap = env.last_snapshot
            assert snap and not snap['errors'] and not info['warnings']
            assert env.observation_space.contains(obs) and obs['chef_mask'].tolist()==[1,1,0,0]
            assert snap['level']['gameMode']=='Survival' and snap['level']['levelId']==2
            buttons = np.array([[c['rlInput'][k] for k in ('direction','j','k','l')] for c in snap['chefs']], dtype=np.int64)
            next_phi = potential(obs)
            state = evaluate(legacy_inputs(obs))
            result = dict(obs=obs, prev=buttons, score=snap['score']['total'], deliveries=snap['score']['deliveries'], time=info['time'])
            if command == 'step':
                assert info['frame']==frame+6 and np.array_equal(buttons,act)
                assert native==result['score']-score and term== (not snap['flow']['inRound'])
                from wm_pbrs_one_step.coverage12.events import scan
                step+=1
                audit=plate_events(previous_snap,snap,step,episode)
                result['audit']=audit
                if audit and audit_dir is not None:
                    with (audit_dir / "plate_events.jsonl").open("a") as file:
                        for record in audit:file.write(json.dumps(record)+"\n")
                events=scan(previous_snap,snap,act,previous_buttons)
                result['events']=[(e[0],e[3]) for e in events if e[0] in ('board_fish_replaced_chopped','plate_add_SushiFish','dish_complete','assembly_prefix','rice_insert','rice_cooked','take_pot','rice_plate','cooking_state','delivery')]
                real = progress(phi,next_phi,boundary='terminated' if term else 'truncated' if trunc else 'continuing')
                result.update(native=native, reward=native+real['shaping'], forecast=forecast, real=real, term=term, trunc=trunc)
                original=boundary(previous,state,native,alpha=5,gamma=.99,terminated=term,truncated=trunc)
                assert abs(result['reward']-original['training_reward'])<1e-6
            previous_snap,previous_buttons=snap,buttons
            frame, score, phi, previous = info['frame'],result['score'],next_phi,state
            pickle.dump(result,sys.stdout.buffer,protocol=4)
            sys.stdout.buffer.flush()
    finally:
        env.close()


if __name__=='__main__':
    main()
