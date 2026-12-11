"""Native before/after evidence for the two rice tasks."""
from collections import Counter
from math import atan2, degrees, hypot

RAW = 'SushiRice'
COOKED = 'Pot[Cooked](SushiRice)'
TASKS = ('insert', 'plate')


def xy(v):
    return v[0], v[2]


def ref(obj):
    return (obj or {}).get('entityId')


def held(s, chef):
    matches = [i for i in s['items'] if i.get('heldBy') == chef]
    if len(matches) > 1:
        raise ValueError('duplicate hand owner')
    return matches[0] if matches else {}


def sector(x, z):
    return int((degrees(atan2(x, z)) + 22.5) % 360 // 45) + 1 if hypot(x, z) > 0.01 else 0


def signature(item):
    return (ref(item), item.get('ingredient'), tuple(item.get('contents', [])), ref(item.get('onStation')))


def classify(before, after, chef, pot_id, task, action):
    pots = [next((i for i in s['items'] if ref(i) == pot_id), {}) for s in (before, after)]
    p, q = pots
    station = ref(p.get('onStation'))
    st = next((x for x in before['stations']['list'] if ref(x) == station), {})
    nxt = next((x for x in after['stations']['list'] if ref(x) == station), {})
    if not p or not q or st.get('kind') != 'Hob' or ref(st.get('item')) != pot_id or not nxt:
        return 'insufficient'
    if ref(nxt.get('item')) != pot_id or ref(q.get('onStation')) != station:
        return 'other_effect'
    h, n = (held(s, chef) for s in (before, after))
    origin = p['contents']
    target = ref(before['chefs'][chef].get('jTarget')) in (pot_id, station)
    # A second actor interacting with this pot makes attribution ambiguous.
    peer = 1-chef
    if action[peer][1] and ref(before['chefs'][peer].get('jTarget')) in (pot_id, station):
        return 'insufficient'
    if task == 'insert':
        eligible = h.get('ingredient') == RAW and not origin
        effect = not n and q['contents'] == [RAW] and ref(h) not in {ref(i) for i in after['items']}
    elif task == 'plate':
        eligible = h.get('isPlate') and origin == [RAW] and p['cooking']['state'] in ('Completed','OverDoing') and COOKED not in h['contents']
        effect = (ref(h) == ref(n) and bool(n) and not q['contents']
                  and Counter(n.get('contents', [])) == Counter(h.get('contents', [])) + Counter([COOKED]))
    else:
        raise ValueError(task)
    if not eligible:
        return 'insufficient'
    if effect:
        return 'positive' if target and action[chef][1] else 'insufficient'
    if (signature(h) == signature(n) and origin == q['contents']
            and p['cooking']['state'] == q['cooking']['state']):
        return 'no_effect'
    return 'other_effect'


def features(s, chef, pot, action, prev):
    c, peer = s['chefs'][chef], s['chefs'][1-chef]
    x,z = xy(c['pos']); px,pz = xy(pot['pos']); dx,dz = x-px,z-pz
    h = held(s,chef)
    distance = hypot(dx,dz)
    return dict(chef=chef, station=ref(pot.get('onStation')), pot=ref(pot),
                hand=ref(h), hand_type=h.get('object'), hand_contents=h.get('contents'),
                pot_contents=pot['contents'], cook_state=pot['cooking']['state'],
                pos=[x,z], facing=c['facing'], approach=sector(dx,dz), heading=sector(*c['facing']),
                distance=distance, distance_bin=round(distance/0.25), velocity=c['velocity'],
                motion='moving' if hypot(*xy(c['velocity']))>.1 else 'still',
                current=action[chef], previous=prev[chef], j_target=c['jTarget'], k_target=c['kTarget'],
                partner_pos=xy(peer['pos']), partner_action=action[1-chef],
                partner_distance=hypot(x-peer['pos'][0],z-peer['pos'][2]))
