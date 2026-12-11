"""Observed final food multisets. A recipe never specifies an assembly order."""
RECIPES = {"1-2":{"Sushi_Fish":(2,4,6)},
           "1-3":{"Sushi_PlainPrawn":(8,), "Sushi_Cucumber":(2,4,10)},
           "2-1":{"ChickenNuggetsAndChips_ChipsOnly":(13,),
                  "ChickenNuggetsAndChips_ChickenOnly":(16,),
                  "ChickenNuggetsAndChips_All":(13,16)}}
SIGNATURES = {s for level in RECIPES.values() for s in level.values()}
PATHS = {2:(2,),4:(3,4),6:(5,6),8:(7,8),10:(9,10),13:(11,12,13),16:(14,15,16)}
TARGET = {obj:target for target,path in PATHS.items() for obj in path}

def menu(obs):
    orders = [tuple(sorted(int(x) for x in row[:6] if x)) for row,valid in
              zip(obs["orders"],obs["order_mask"],strict=True) if valid]
    if any(order not in SIGNATURES for order in orders):
        raise ValueError(f"Unverified order signature: {orders}")
    return orders
