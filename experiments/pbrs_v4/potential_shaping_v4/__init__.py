from .reward import CFG, Episode, boundary, evaluate

def potential(obs,cfg=CFG):
    return evaluate(obs,cfg)["phi"]

def transition(before,after,native_delta,**options):
    log=boundary(evaluate(before),evaluate(after),native_delta,**options)
    return log["training_reward"],log["potential_shaping_reward"]
