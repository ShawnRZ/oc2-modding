using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using UnityEngine;

namespace TeacherV2Manual
{
    // F9 kitchen snapshot for RL (schema 11). Host-side data; on-demand only (object searches and
    // raycasts run on the main thread).
    //
    //   layout  - static per level: grid terrain, station types and footprints, walls
    //   state   - per step: round, score, orders, chefs, station state, items
    //   objects - raw debug view of every object involved (components, bounds, game data)
    //
    // "id" everywhere is the game's network entity id (the same object keeps it while it exists);
    // objects not registered for network sync get the negated Unity instance id instead.
    // "cell" is the grid cell [x, z], "pos" the world position [x, z].
    // A food is {"ing", "uid", "steps"} (steps: "chop" and cooking step names such as "Pot",
    // "FryingPan", "DeepFatFryer"), or {"parts": [...], "steps"} for a combined food; the same shape
    // is used for loose ingredients, container contents and order needs.
    internal static class KitchenSnapshot
    {
        private const int SchemaVersion = 12;

        private static readonly System.Reflection.FieldInfo StationCooking =
            HarmonyLib.AccessTools.Field(typeof(ServerCookingStation), "m_isCooking");
        private static readonly System.Reflection.FieldInfo ActiveOrders =
            HarmonyLib.AccessTools.Field(typeof(ServerOrderControllerBase), "m_activeOrders");
        private static readonly System.Reflection.FieldInfo TimeLimit =
            HarmonyLib.AccessTools.Field(typeof(ServerRoundTimer), "m_timeLimit");
        private static readonly System.Reflection.FieldInfo AimingThrow =
            HarmonyLib.AccessTools.Field(typeof(ClientPlayerControlsImpl_Default), "m_aimingThrow");
        private static readonly System.Reflection.FieldInfo CookableSteps =
            HarmonyLib.AccessTools.Field(typeof(CookableProperties), "AllowedCookingSteps");
        private static readonly System.Reflection.FieldInfo WashPlateCount =
            HarmonyLib.AccessTools.Field(typeof(ServerWashingStation), "m_plateCount");
        private static readonly System.Reflection.FieldInfo WashTimer =
            HarmonyLib.AccessTools.Field(typeof(ServerWashingStation), "m_cleaningTimer");
        private static readonly System.Reflection.FieldInfo FireStrength =
            HarmonyLib.AccessTools.Field(typeof(ServerFlammable), "m_fireStrength");
        private static readonly System.Reflection.FieldInfo CanCatchFire =
            HarmonyLib.AccessTools.Field(typeof(ServerFlammable), "m_canCatchFire");

        // Fire on / strength of a flammable: strength is the game's continuous fire value (falls while
        // being extinguished); written only when above zero.
        private static void AddFire(Dictionary<string, object> row, ServerFlammable flammable)
        {
            if (flammable == null) return;
            if (flammable.OnFire()) row["fire"] = true;
            float strength = FireStrength == null ? 0f : (float)FireStrength.GetValue(flammable);
            if (strength > 0.001f) row["fire_strength"] = R(strength);
        }

        // ------------------------------------------------------------------ ids, cells, positions

        private static readonly Dictionary<int, long> idCache = new Dictionary<int, long>();

        private static long Id(GameObject obj)
        {
            int iid = obj.GetInstanceID();
            if (idCache.TryGetValue(iid, out var id)) return id;
            Team17.Online.Multiplayer.Messaging.EntitySerialisationEntry entry = null;
            try { entry = Team17.Online.Multiplayer.Messaging.EntitySerialisationRegistry.GetEntry(obj); }
            catch (Exception ex) { Recorder.Log.LogWarning($"[RL snapshot] entity lookup failed for {obj.name}: {ex.Message}"); }
            id = entry != null ? entry.m_Header.m_uEntityID : -(long)Math.Abs((long)iid);
            idCache[iid] = id;
            return id;
        }

        private static long? IdOrNull(GameObject obj) => obj == null ? (long?)null : Id(obj);

        private static float R(float v, int digits = 2) => (float)Math.Round(v, digits);
        private static float[] XZ(Vector3 v, int digits = 2) => new[] { R(v.x, digits), R(v.z, digits) };

        private static List<GridManager> ActiveGrids()
        {
            var grids = new List<GridManager>();
            for (int i = 0; i < GridManager.GetActiveCount(); i++)
            {
                var g = GridManager.GetActive(i);
                if (g != null) grids.Add(g);
            }
            return grids;
        }

        private static bool GridTooLarge(GridManager grid)
        {
            var half = grid.GetGridHalfSize();
            return half.X < 0 || half.Z < 0 || (2L * half.X + 1) * (2L * half.Z + 1) > 65536;
        }

        // Grid owner and [x, z] cell; never guesses when several grids overlap the position.
        private static int[] Cell(GameObject obj, List<GridManager> grids, out int grid)
        {
            var p = obj.transform.position;
            var owner = obj.GetComponentInParent<GridManager>();
            var location = obj.GetComponent<IGridLocation>();
            if (location != null && location.AccessGridManager != null) owner = location.AccessGridManager;
            if (owner == null)
            {
                foreach (var candidate in grids)
                {
                    var i = candidate.GetUnclampedGridLocationFromPos(p);
                    var h = candidate.GetGridHalfSize();
                    if (i.X < -h.X || i.X > h.X || i.Z < -h.Z || i.Z > h.Z) continue;
                    if (owner != null) { owner = null; break; }
                    owner = candidate;
                }
            }
            grid = owner == null ? -1 : grids.IndexOf(owner);
            if (owner == null) return null;
            var index = owner.GetUnclampedGridLocationFromPos(p);
            return new[] { index.X, index.Z };
        }

        // id, cell, (grid), pos
        private static Dictionary<string, object> Placed(GameObject obj, List<GridManager> grids)
        {
            var d = new Dictionary<string, object> { ["id"] = Id(obj) };
            d["cell"] = Cell(obj, grids, out int grid);
            if (grids.Count > 1) d["grid"] = grid < 0 ? (int?)null : grid;
            d["pos"] = XZ(obj.transform.position);
            return d;
        }

        // ------------------------------------------------------------------ food

        // Ingredients produced by chopping, collected each capture from every choppable item in
        // the scene and every crate prefab. Chopping replaces the object with WorkableItem.m_nextPrefab.
        private static readonly HashSet<OrderDefinitionNode> ChopResults = new HashSet<OrderDefinitionNode>();

        private static OrderDefinitionNode Definition(GameObject obj)
        {
            var properties = obj == null ? null : obj.GetComponent<IngredientPropertiesComponent>();
            return properties == null ? null
                : (properties.GetOrderComposition() as IngredientAssembledNode)?.m_ingriedientOrderNode;
        }

        private static OrderDefinitionNode ChopResult(WorkableItem workable) =>
            workable == null ? null : Definition(workable.m_nextPrefab);

        private static Dictionary<string, object> Ingredient(OrderDefinitionNode definition) =>
            new Dictionary<string, object>
            {
                ["ing"] = definition.name,
                ["uid"] = definition.m_uID,
                ["steps"] = ChopResults.Contains(definition) ? new List<string> { "chop" } : new List<string>(),
            };

        // Sorted by their JSON text, so the same set of foods always yields the same list.
        private static List<Dictionary<string, object>> SortedFoods(IEnumerable<Dictionary<string, object>> foods) =>
            foods.Where(f => f != null).OrderBy(f => JsonConvert.SerializeObject(f), StringComparer.Ordinal).ToList();

        // A single-part food takes the extra step itself ("SushiRice" + "Pot"); several parts are kept
        // together as {"parts": [...]} with the step on the whole.
        private static Dictionary<string, object> WithStep(List<Dictionary<string, object>> parts, string step, bool burnt)
        {
            Dictionary<string, object> food;
            if (parts.Count == 1 && parts[0].ContainsKey("ing"))
            {
                food = new Dictionary<string, object>(parts[0]);
                food["steps"] = new List<string>((List<string>)parts[0]["steps"]);
            }
            else food = new Dictionary<string, object> { ["parts"] = parts, ["steps"] = new List<string>() };
            if (step != null) ((List<string>)food["steps"]).Add(step);
            if (burnt) food["burnt"] = true;
            return food;
        }

        private static Dictionary<string, object> Food(AssembledDefinitionNode node)
        {
            if (node == null) return null;
            if (node is CookedCompositeAssembledNode cooked)
            {
                string progress = cooked.m_progress.ToString();
                string step = progress == "Raw" || cooked.m_cookingStep == null ? null : cooked.m_cookingStep.name;
                return WithStep(Foods(cooked.m_composition), step, progress == "Burnt");
            }
            if (node is MixedCompositeAssembledNode mixed)
            {
                var food = WithStep(Foods(mixed.m_composition), null, false);
                food["mix"] = mixed.m_progress.ToString();
                return food;
            }
            if (node is CompositeAssembledNode composite)
                return new Dictionary<string, object> { ["parts"] = Foods(composite.m_composition), ["steps"] = new List<string>() };
            OrderDefinitionNode definition = (node as IngredientAssembledNode)?.m_ingriedientOrderNode;
            if (definition == null) definition = (node as ItemAssembledNode)?.m_itemOrderNode;
            return definition != null ? Ingredient(definition)
                : new Dictionary<string, object> { ["node"] = node.GetType().Name, ["steps"] = new List<string>() };
        }

        private static List<Dictionary<string, object>> Foods(AssembledDefinitionNode[] nodes) =>
            nodes == null ? new List<Dictionary<string, object>>() : SortedFoods(nodes.Select(Food));

        // Order recipe nodes, written in exactly the same shape as Food().
        private static Dictionary<string, object> Need(OrderDefinitionNode node)
        {
            if (node == null) return null;
            if (node is WildcardOrderNode wildcard)
                return new Dictionary<string, object>
                {
                    ["any"] = true,
                    ["steps"] = wildcard.m_cookingStep == null ? new List<string>() : new List<string> { wildcard.m_cookingStep.name },
                };
            if (node is CookedCompositeOrderNode cooked)
            {
                string progress = cooked.m_progress.ToString();
                string step = progress == "Raw" || cooked.m_cookingStep == null ? null : cooked.m_cookingStep.name;
                return WithStep(Needs(cooked.m_composition), step, progress == "Burnt");
            }
            if (node is MixedCompositeOrderNode mixed)
            {
                var food = WithStep(Needs(mixed.m_composition), null, false);
                food["mix"] = mixed.m_progress.ToString();
                return food;
            }
            if (node is CompositeOrderNode composite && composite.m_composition != null && composite.m_composition.Length > 0)
                return new Dictionary<string, object> { ["parts"] = Needs(composite.m_composition), ["steps"] = new List<string>() };
            return Ingredient(node);
        }

        private static List<Dictionary<string, object>> Needs(OrderDefinitionNode[] nodes) =>
            nodes == null ? new List<Dictionary<string, object>>() : SortedFoods(nodes.Select(Need));

        // A loose ingredient object as a food. Unchopped items have no ingredient definition of their
        // own; they are described by what chopping turns them into, with no steps yet.
        private static Dictionary<string, object> IngredientObject(GameObject obj)
        {
            var workable = obj.GetComponent<WorkableItem>();
            if (workable != null && Definition(obj) == null)
            {
                var result = ChopResult(workable);
                if (result != null)
                {
                    var food = Ingredient(result);
                    food["steps"] = new List<string>();
                    return food;
                }
            }
            var properties = obj.GetComponent<IngredientPropertiesComponent>();
            var node = properties == null ? null : properties.GetOrderComposition();
            return node != null ? Food(node) : new Dictionary<string, object> { ["name"] = obj.name, ["steps"] = new List<string>() };
        }

        private static object Asset(ScriptableObject asset, int uid) =>
            asset == null ? null : new Dictionary<string, object> { ["name"] = asset.name, ["uid"] = uid };

        // ------------------------------------------------------------------ classification

        private class Found
        {
            public GameObject obj;
            public bool station, item, ingredient, cookware, plate, plateStack, extinguisher;
            public string type;     // station type, highest priority wins
            public int priority = int.MaxValue;
            public ServerFlammable flammable;
            public bool OnFire => flammable != null && flammable.OnFire();
            public void Station(string t, int p) { station = true; if (p < priority) { type = t; priority = p; } }
        }

        private static Dictionary<int, Found> Classify()
        {
            var found = new Dictionary<int, Found>();
            Found At(GameObject obj)
            {
                if (!found.TryGetValue(obj.GetInstanceID(), out var f)) found.Add(obj.GetInstanceID(), f = new Found { obj = obj });
                return f;
            }
            foreach (var item in GameUtils.GetAllIngredients()) if (item != null) { var f = At(item); f.item = f.ingredient = true; }
            foreach (var c in UnityEngine.Object.FindObjectsOfType<MonoBehaviour>())
            {
                if (c == null) continue;
                var obj = c.gameObject;
                if (c is ServerFlammable flammable) At(obj).flammable = flammable;
                if (c is PlateStation) At(obj).Station("delivery", 0);
                if (c is PlateReturnStation) At(obj).Station("plate_return", 1);
                // The sink's drying rack is also a PlateReturnStation; it receives the washed plates.
                if (c is WashingStation sink && sink.m_dryingStation != null) At(sink.m_dryingStation.gameObject).Station("drying_rack", -1);
                if (c is PickupItemSpawner) At(obj).Station("crate", 2);
                if (c is Workstation) At(obj).Station("chopping", 3);
                if (c is CookingStation) At(obj).Station("heater", 4);
                if (c is MixingStation) At(obj).Station("mixer", 5);
                if (c is WashingStation) At(obj).Station("sink", 6);
                if (c is RubbishBin) At(obj).Station("bin", 7);
                if (c is AttachStation) At(obj).Station("counter", 8);
                if (c is CarryableItem) At(obj).item = true;
                if (c is CookingHandler) { var f = At(obj); f.item = f.cookware = true; }
                if (c is Plate) { var f = At(obj); f.item = f.plate = true; }
                if (c is PlateStackBase) { var f = At(obj); f.item = f.plateStack = true; }
                if (c is FireExtinguishSpray) { var f = At(obj); f.item = f.extinguisher = true; }
            }
            // Food models shown on a plate (e.g. "Plated_Rice") are also tagged Ingredient; the plate's
            // contents already describe them, so keep only loose, pick-up-able ingredients.
            foreach (var key in found.Where(kv =>
                         kv.Value.ingredient && !kv.Value.plate && !kv.Value.station &&
                         (kv.Value.obj.GetComponentInParent<Plate>() != null || kv.Value.obj.GetComponent<CarryableItem>() == null))
                     .Select(kv => kv.Key).ToList())
                found[key].item = found[key].ingredient = false;
            // Plates stacked inside a plate stack are described by the stack's "size"; a plate taken
            // off the stack shows up on its own again.
            foreach (var f in found.Values.Where(f => f.plate && !f.plateStack))
            {
                var parent = f.obj.transform.parent;
                if (parent != null && parent.GetComponentInParent<PlateStackBase>() != null) f.item = false;
            }
            return found;
        }

        // ------------------------------------------------------------------ layout

        // Cells covered by the object: grid cells it occupies plus cells whose centre lies inside the
        // solid colliders of the object and its children (items sitting on it excluded). Catches
        // stations that do not register in the grid, e.g. the two-cell delivery hatch.
        private static List<int[]> Footprint(GameObject obj, GridManager grid, Dictionary<int, List<int[]>> occupied)
        {
            var cells = occupied.TryGetValue(obj.GetInstanceID(), out var occ) ? new List<int[]>(occ) : new List<int[]>();
            Bounds? bounds = null;
            foreach (var col in obj.GetComponentsInChildren<Collider>())
            {
                if (!col.enabled || col.isTrigger) continue;
                var carried = col.GetComponentInParent<CarryableItem>();
                if (carried != null && carried.gameObject != obj) continue;
                if (bounds.HasValue) { var b = bounds.Value; b.Encapsulate(col.bounds); bounds = b; }
                else bounds = col.bounds;
            }
            if (bounds.HasValue && grid != null && !GridTooLarge(grid))
            {
                const float eps = 0.05f;
                var b = bounds.Value;
                var half = grid.GetGridHalfSize();
                for (int z = -half.Z; z <= half.Z; z++)
                    for (int x = -half.X; x <= half.X; x++)
                    {
                        var c = grid.GetPosFromGridLocation(new GridIndex(x, 0, z));
                        if (c.x > b.min.x + eps && c.x < b.max.x - eps && c.z > b.min.z + eps && c.z < b.max.z - eps
                            && !cells.Any(k => k[0] == x && k[1] == z))
                            cells.Add(new[] { x, z });
                    }
            }
            if (cells.Count == 0 && grid != null)
            {
                var own = grid.GetUnclampedGridLocationFromPos(obj.transform.position);
                cells.Add(new[] { own.X, own.Z });
            }
            return cells.OrderBy(k => k[1]).ThenBy(k => k[0]).ToList();
        }

        // Occupant object instance id -> cells, per grid index.
        private static Dictionary<int, List<int[]>>[] Occupants(List<GridManager> grids)
        {
            var result = new Dictionary<int, List<int[]>>[grids.Count];
            for (int g = 0; g < grids.Count; g++)
            {
                result[g] = new Dictionary<int, List<int[]>>();
                if (GridTooLarge(grids[g])) continue;
                var half = grids[g].GetGridHalfSize();
                for (int z = -half.Z; z <= half.Z; z++)
                    for (int x = -half.X; x <= half.X; x++)
                    {
                        var occupant = grids[g].GetGridOccupant(new GridIndex(x, 0, z));
                        if (occupant == null) continue;
                        if (!result[g].TryGetValue(occupant.GetInstanceID(), out var cells))
                            result[g].Add(occupant.GetInstanceID(), cells = new List<int[]>());
                        cells.Add(new[] { x, z });
                    }
            }
            return result;
        }

        // Terrain rows (z ascending): 'X' covered by a station / wall footprint, '.' ground under the
        // cell (floor raycast), '~' no ground, '?' unknown (no ground layer). Note '.' only means
        // "ground below"; walls and areas behind counters can still show as '.'.
        private static object Terrain(GridManager grid, int groundMask, HashSet<long> blocked, int gridIndex)
        {
            var half = grid.GetGridHalfSize();
            int width = 2 * half.X + 1, depth = 2 * half.Z + 1;
            if (GridTooLarge(grid)) return new { id = gridIndex, width, depth, skipped = "invalid or excessive grid dimensions" };
            var rows = new List<string>();
            for (int z = -half.Z; z <= half.Z; z++)
            {
                var row = new char[width];
                for (int x = -half.X; x <= half.X; x++)
                {
                    var center = grid.GetPosFromGridLocation(new GridIndex(x, 0, z));
                    row[x + half.X] = blocked.Contains(CellKey(gridIndex, x, z)) ? 'X'
                        : groundMask == 0 ? '?'
                        : Physics.Raycast(center + Vector3.up * 0.75f, Vector3.down, 1.5f, groundMask,
                            QueryTriggerInteraction.Ignore) ? '.' : '~';
                }
                rows.Add(new string(row));
            }
            var p0 = grid.GetPosFromGridLocation(new GridIndex(0, 0, 0));
            var p1 = grid.GetPosFromGridLocation(new GridIndex(1, 0, 0));
            return new { id = gridIndex, min = new[] { -half.X, -half.Z }, size = new[] { width, depth },
                cell_size = R((p1 - p0).magnitude, 3), rows };
        }

        private static long CellKey(int grid, int x, int z) => ((long)(grid + 1) << 40) ^ ((long)(x & 0xFFFFF) << 20) ^ (z & 0xFFFFF);

        // ------------------------------------------------------------------ state

        private static void ReadRoundScoreOrders(out object round, out object score, out List<object> orders)
        {
            round = null; score = null; orders = null;
            var flow = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            if (flow == null) return;

            // ServerRoundTimer counts elapsed time up; ServerModifiableRoundTimer (a subclass) counts the
            // remaining time down and can gain time (e.g. on delivery); ServerUnlimitedRoundTimer never ends.
            var timer = flow.RoundTimer;
            var config = GameUtils.GetLevelConfig() as KitchenLevelConfigBase;
            var roundData = config == null ? null : config.GetRoundData();
            float? limit = timer is ServerRoundTimer && TimeLimit != null ? (float?)(float)TimeLimit.GetValue(timer)
                : roundData == null ? (float?)null : roundData.m_roundTimer;
            string kind; float? left = null, elapsed = null;
            if (timer is ServerModifiableRoundTimer) { kind = "countdown"; left = timer.TimeElapsed; }
            else if (timer is ServerRoundTimer) { kind = "countup"; elapsed = timer.TimeElapsed; left = limit.HasValue ? Math.Max(0f, limit.Value - elapsed.Value) : (float?)null; }
            else if (timer is ServerUnlimitedRoundTimer) { kind = "unlimited"; elapsed = timer.TimeElapsed; }
            else kind = timer == null ? null : timer.GetType().Name;
            round = new
            {
                timer = kind,
                raw_timer = timer.TimeElapsed,
                next_order_seconds = (float)HarmonyLib.AccessTools.Field(typeof(ServerOrderControllerBase), "m_timerUntilOrder").GetValue(flow.GetMonitorForTeam(TeamID.One).OrdersController),
                left = left.HasValue ? (float?)R(left.Value, 1) : null,
                elapsed = elapsed.HasValue ? (float?)R(elapsed.Value, 1) : null,
                limit,
                paused = timer != null && timer.IsSuppressed,
            };

            var monitor = flow.GetMonitorForTeam(TeamID.One);
            if (monitor == null) return;
            var s = monitor.Score;
            score = new
            {
                total = s.GetTotalScore(), @base = s.TotalBaseScore, tips = s.TotalTipsScore,
                multiplier = s.TotalMultiplier, combo = s.TotalCombo, combo_maintained = s.ComboMaintained,
                deliveries = s.TotalSuccessfulDeliveries, expired_penalty = s.TotalTimeExpireDeductions,
            };

            var active = monitor.OrdersController == null || ActiveOrders == null ? null
                : ActiveOrders.GetValue(monitor.OrdersController) as List<OrderController.ServerOrderData>;
            if (active == null) return;
            orders = new List<object>();
            foreach (var o in active)   // oldest first = left to right on screen
            {
                var entry = o.RecipeListEntry;
                var dish = entry == null ? null : entry.m_order;
                var row = new Dictionary<string, object> { ["id"] = o.ID.m_id, ["recipe"] = dish == null ? null : dish.name };
                var composite = dish as CompositeOrderNode;
                row["needs"] = composite == null ? (dish == null ? new List<Dictionary<string, object>>() : new List<Dictionary<string, object>> { Need(dish) })
                    : Needs(composite.m_composition);
                if (composite != null && composite.m_optional != null && composite.m_optional.Length > 0)
                    row["optional"] = Needs(composite.m_optional);
                row["combo_target"] = monitor.OrdersController.IsComboOrder(o.ID, false);
                row["score"] = entry == null ? (int?)null : entry.m_scoreForMeal;
                row["left"] = R(o.Remaining, 1);
                row["lifetime"] = o.Lifetime;
                orders.Add(row);
            }
        }

        // Id of the nearest known entity at or above the component's object.
        private static long? Resolve(object target, Dictionary<int, GameObject> known)
        {
            var component = target as Component;
            if (component == null) return null;
            for (var t = component.transform; t != null; t = t.parent)
                if (known.ContainsKey(t.gameObject.GetInstanceID())) return Id(t.gameObject);
            return Id(component.gameObject);
        }

        private static Dictionary<string, object> ChefRow(GameObject chef, List<GridManager> grids, Dictionary<int, GameObject> known)
        {
            var row = Placed(chef, grids);
            var provider = chef.GetComponent<PlayerIDProvider>();
            row["player"] = provider == null ? (int?)null : (int)provider.GetID();
            var f = chef.transform.forward;
            var dir = new Vector2(f.x, f.z);
            if (dir.sqrMagnitude > 1e-6f) dir.Normalize();
            row["dir"] = new[] { R(dir.x, 3), R(dir.y, 3) };   // facing as a unit vector [x, z]
            var controls = chef.GetComponent<PlayerControls>();
            var motion = controls == null ? null : controls.Motion;
            row["vel"] = motion == null ? null : XZ(motion.GetVelocity());
            var carrier = chef.GetComponent<ICarrier>();
            var held = carrier == null ? null : carrier.InspectCarriedItem();
            row["held"] = IdOrNull(held);
            if (carrier == null) row["held_known"] = false;

            // What the game would act on right now: J picks up from / places onto, K interacts with.
            var target = new Dictionary<string, object>();
            var io = controls == null ? null : controls.CurrentInteractionObjects;
            if (io != null)
            {
                var pickup = io.m_TheOriginalHandlePickup != null ? Resolve(io.m_TheOriginalHandlePickup.transform, known) : Resolve(io.m_iHandlePickup, known);
                if (pickup.HasValue) target["pickup"] = pickup.Value;
                var place = Resolve(io.m_iHandlePlacement, known);
                if (place.HasValue) target["place"] = place.Value;
                var interact = Resolve(io.m_interactable, known);
                if (interact.HasValue) target["interact"] = interact.Value;
                var catchable = Resolve(io.m_iHandleCatch, known);
                if (catchable.HasValue) target["catch"] = catchable.Value;
            }
            row["target"] = target;
            row["interacting"] = controls != null && controls.GetCurrentlyInteracting() != null;   // e.g. chopping
            var impl = chef.GetComponent<ClientPlayerControlsImpl_Default>();
            row["aiming"] = impl != null && AimingThrow != null && (bool)AimingThrow.GetValue(impl);
            return row;
        }

        private static Dictionary<string, object> ItemRow(Found f, List<GridManager> grids, HashSet<long> heldIds, HashSet<int> stationIids)
        {
            var obj = f.obj;
            var row = Placed(obj, grids);
            row["kind"] = f.cookware ? "cookware" : f.plate ? "plate" : f.plateStack ? "plate_stack"
                : f.extinguisher ? "extinguisher" : f.ingredient ? "ingredient" : "other";

            // Where it is: held by a chef, flying, sitting on a station, or loose on the floor.
            var throwable = obj.GetComponent<ServerThrowableItem>();
            bool onStation = false;
            for (var t = obj.transform.parent; t != null && !onStation; t = t.parent) onStation = stationIids.Contains(t.gameObject.GetInstanceID());
            if (heldIds.Contains(Id(obj))) row["loc"] = "held";
            else if (throwable != null && throwable.IsFlying())
            {
                row["loc"] = "air";
                var body = obj.GetComponentInParent<Rigidbody>();
                var v = body == null ? Vector3.zero : body.velocity;
                row["vel"] = new[] { R(v.x), R(v.y), R(v.z) };
            }
            else row["loc"] = onStation ? "station" : "floor";

            if (f.ingredient)
            {
                row["food"] = IngredientObject(obj);
                var chopping = obj.GetComponent<ServerWorkableItem>();
                if (chopping != null) row["chop"] = R(chopping.GetProgress());
            }
            if (f.cookware)
            {
                var handler = obj.GetComponent<CookingHandler>();
                var server = obj.GetComponent<ServerCookingHandler>();
                row["type"] = handler == null ? null : Asset(handler.m_cookingType, handler.m_cookingType == null ? 0 : handler.m_cookingType.m_uID);
                row["heater"] = handler == null ? null : handler.m_stationType.ToString();
                if (server != null)
                {
                    float time = server.AccessCookingTime;
                    row["progress"] = time > 0f ? R(server.GetCookingProgress() / time) : 0f;   // 1 = cooked
                    row["state"] = server.GetCookedOrderState().ToString();                    // Raw / Cooked / Burnt
                    row["burning"] = server.IsBurning();
                    row["cook_time"] = time;
                    row["cooking_elapsed"] = server.GetCookingProgress();
                }
            }
            if (f.plate)
            {
                var plate = obj.GetComponent<Plate>();
                row["type"] = plate == null ? null : Asset(plate.m_platingStep, plate.m_platingStep == null ? 0 : plate.m_platingStep.m_uID);
            }
            var container = obj.GetComponent<ServerIngredientContainer>();
            if (container != null && (f.cookware || f.plate))
            {
                var contents = Foods(container.GetContents());
                // Cookware holds the raw ingredients; once cooked (or burnt) show the food as it would be
                // served, e.g. SushiRice + "Pot", in the same shape as plate contents and order needs.
                var server = f.cookware ? obj.GetComponent<ServerCookingHandler>() : null;
                var handler = f.cookware ? obj.GetComponent<CookingHandler>() : null;
                string state = server == null ? null : server.GetCookedOrderState().ToString();
                if (contents.Count > 0 && state != null && state != "Raw" && handler != null && handler.m_cookingType != null)
                    contents = new List<Dictionary<string, object>> { WithStep(contents, handler.m_cookingType.name, state == "Burnt") };
                row["contents"] = contents;
            }
            if (f.plateStack)
            {
                var stack = obj.GetComponent<ServerPlateStackBase>();
                row["dirty"] = obj.GetComponent<DirtyPlateStack>() != null;
                row["size"] = stack == null ? (int?)null : stack.GetSize();
                if (obj.GetComponent<DirtyPlateStack>() == null)
                {
                    var serverStack = obj.GetComponent<ServerStack>();
                    var top = serverStack == null ? null : serverStack.InspectTopOfStack();
                    row["top_plate_id"] = IdOrNull(top);
                    row["top_plate_contents"] = null;
                    if (stack == null || serverStack == null)
                        row["top_plate_read_status"] = "missing_stack";
                    else if (top == null && stack.GetSize() == 0)
                    {
                        row["top_plate_contents"] = Foods(new AssembledDefinitionNode[0]);
                        row["top_plate_read_status"] = "empty_stack";
                    }
                    else if (top == null)
                        row["top_plate_read_status"] = "missing_top";
                    else
                    {
                        var contents = GameObjectUtils.RequestInterface<IIngredientContents>(top);
                        var nodes = contents == null ? null : contents.GetContents();
                        if (nodes == null)
                            row["top_plate_read_status"] = "missing_contents";
                        else
                        {
                            row["top_plate_contents"] = Foods(nodes);
                            row["top_plate_read_status"] = "ok";
                        }
                    }
                }
            }
            if (f.extinguisher)
            {
                var spray = obj.GetComponent<ServerSprayingUtensil>();
                if (spray != null) row["spraying"] = spray.IsSpraying();
            }
            if (row["kind"] as string == "other") row["name"] = obj.name;
            AddFire(row, f.flammable);
            return row;
        }

        // ------------------------------------------------------------------ raw debug view

        // Game data identifying what an object is, for the raw view.
        private static Dictionary<string, object> GameData(GameObject obj)
        {
            var g = new Dictionary<string, object>();
            var handler = obj.GetComponent<CookingHandler>();
            if (handler != null)
            {
                var cooking = new Dictionary<string, object>
                {
                    ["step"] = Asset(handler.m_cookingType, handler.m_cookingType == null ? 0 : handler.m_cookingType.m_uID),
                    ["station"] = handler.m_stationType.ToString(),
                    ["time"] = handler.m_cookingtime,
                };
                var server = obj.GetComponent<ServerCookingHandler>();
                if (server != null) { cooking["cooked"] = server.IsCooked(); cooking["burning"] = server.IsBurning(); }
                g["cookware"] = cooking;
            }
            var heater = obj.GetComponent<CookingStation>();
            if (heater != null) g["heater"] = heater.m_stationType.ToString();
            var plate = obj.GetComponent<Plate>();
            if (plate != null) g["plating"] = Asset(plate.m_platingStep, plate.m_platingStep == null ? 0 : plate.m_platingStep.m_uID);
            var definition = Definition(obj);
            if (definition != null) g["ingredient"] = Asset(definition, definition.m_uID);
            else
            {
                var result = ChopResult(obj.GetComponent<WorkableItem>());
                if (result != null) g["ingredient"] = new { name = result.name, uid = result.m_uID, unchopped = true };
            }
            var cookable = obj.GetComponent<CookableProperties>();
            if (cookable != null && CookableSteps != null && CookableSteps.GetValue(cookable) is CookingStepData[] steps)
                g["cookable_steps"] = steps.Where(s => s != null).Select(s => Asset(s, s.m_uID)).ToArray();
            var stack = obj.GetComponent<ServerPlateStackBase>();
            if (stack != null) g["plate_stack"] = new { dirty = obj.GetComponent<DirtyPlateStack>() != null, size = stack.GetSize() };
            return g.Count == 0 ? null : g;
        }

        private static List<object> RawObjects(IEnumerable<GameObject> objects, List<GridManager> grids, Dictionary<int, List<int[]>>[] occupants)
        {
            var raw = new Dictionary<int, GameObject>();
            foreach (var o in objects) raw[o.GetInstanceID()] = o;
            var rows = new List<object>();
            foreach (var obj in raw.Values.OrderBy(o => Id(o)))
            {
                var row = Placed(obj, grids);
                row["iid"] = obj.GetInstanceID();
                row["name"] = obj.name;
                var path = new List<string>();
                for (var t = obj.transform; t != null; t = t.parent) path.Add(t.name);
                path.Reverse();
                row["path"] = string.Join("/", path.ToArray());
                GameObject parent = null;
                for (var t = obj.transform.parent; t != null && parent == null; t = t.parent)
                    if (raw.ContainsKey(t.gameObject.GetInstanceID())) parent = t.gameObject;
                row["parent"] = IdOrNull(parent);
                if (!obj.activeInHierarchy) row["active"] = false;
                row["rot_y"] = R(obj.transform.eulerAngles.y, 1);
                row["components"] = obj.GetComponents<Component>()
                    .Where(c => c != null && !(c is Transform)).Select(c => c.GetType().Name).ToArray();
                var occupied = new List<int[]>();
                for (int g = 0; g < occupants.Length; g++)
                    if (occupants[g].TryGetValue(obj.GetInstanceID(), out var cells))
                        occupied.AddRange(cells.Select(c => grids.Count > 1 ? new[] { g, c[0], c[1] } : c));
                if (occupied.Count > 0) row["occupies"] = occupied;
                var game = GameData(obj);
                if (game != null) row["game"] = game;
                rows.Add(row);
            }
            return rows;
        }

        // ------------------------------------------------------------------ capture

        // One line for all chefs: "#id (x,z) [pos x,pos z]: held item #id"; null when there are no chefs.
        internal static string ChefStatus()
        {
            var chefs = GameObject.FindGameObjectsWithTag("Player");
            if (chefs.Length == 0) return null;
            var grids = ActiveGrids();
            var parts = chefs.Select(chef =>
            {
                var c = Cell(chef, grids, out _);
                var p = chef.transform.position;
                var carrier = chef.GetComponent<ICarrier>();
                var held = carrier == null ? null : carrier.InspectCarriedItem();
                string item = carrier == null ? "(unknown)" : held == null ? "(empty)" : $"{held.name} #{held.GetInstanceID()}";
                return $"#{chef.GetInstanceID()} {(c == null ? "?" : $"({c[0]},{c[1]})")} [{p.x:F2},{p.z:F2}]: {item}";
            });
            return string.Join(" | ", parts.OrderBy(s => s, StringComparer.Ordinal).ToArray());
        }

        internal static string DefaultDirectory => Path.Combine(Application.persistentDataPath, "RL-snapshots");

        // Writes one snapshot into dir (default: RL-snapshots) and returns its path, or null when there
        // is no kitchen. quiet: no in-game log line (used by the recorder, which logs its own summary).
        internal static Newtonsoft.Json.Linq.JObject Capture(ServerCampaignFlowController expectedFlow,string episode,Guid request,bool terminal)
        {
            // "Player"-tagged objects also exist outside kitchens (e.g. on the world map), where game
            // calls such as GetLevelID() throw; the kitchen flow controller is the reliable test.
            var chefs = GameObject.FindGameObjectsWithTag("Player");
            if (chefs.Length == 0 || UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>() == null)
            {

                return null;
            }
            idCache.Clear();
            var grids = ActiveGrids();
            int mask = 0;
            foreach (var chef in chefs)
            {
                var controls = chef.GetComponent<PlayerControls>();
                if (controls != null) mask |= controls.GroundLayer.value;
            }

            ChopResults.Clear();
            void AddChopResult(WorkableItem w) { var d = ChopResult(w); if (d != null) ChopResults.Add(d); }
            foreach (var w in UnityEngine.Object.FindObjectsOfType<WorkableItem>()) AddChopResult(w);
            foreach (var s in UnityEngine.Object.FindObjectsOfType<PickupItemSpawner>())
                if (s.m_itemPrefab != null) AddChopResult(s.m_itemPrefab.GetComponent<WorkableItem>());

            var found = Classify();
            var stations = found.Values.Where(f => f.station).ToList();
            var items = found.Values.Where(f => f.item && !f.station).ToList();
            var occupants = Occupants(grids);

            // ---- layout: stations and walls (grid occupants that are not stations), with footprints
            var stationIids = new HashSet<int>(stations.Select(f => f.obj.GetInstanceID()));
            var blocked = new HashSet<long>();
            var stationLayout = new List<KeyValuePair<int[], Dictionary<string, object>>>();
            var stationById = new Dictionary<long, Found>();
            foreach (var f in stations)
            {
                Cell(f.obj, grids, out int g);
                var cells = Footprint(f.obj, g < 0 ? null : grids[g], g < 0 ? new Dictionary<int, List<int[]>>() : occupants[g]);
                foreach (var c in cells) blocked.Add(CellKey(g, c[0], c[1]));
                var row = new Dictionary<string, object> { ["id"] = Id(f.obj), ["type"] = f.type };
                var heater = f.obj.GetComponent<CookingStation>();
                if (heater != null) row["heater"] = heater.m_stationType.ToString();
                var crate = f.obj.GetComponent<PickupItemSpawner>();
                if (crate != null && crate.m_itemPrefab != null) row["spawns"] = IngredientObject(crate.m_itemPrefab);
                row["flammable"] = f.flammable != null && (CanCatchFire == null || (bool)CanCatchFire.GetValue(f.flammable));
                if (grids.Count > 1) row["grid"] = g < 0 ? (int?)null : g;
                row["cells"] = cells;   // grid-local: fixed even on a moving grid (world pos is in state)
                row["name"] = f.obj.name;
                stationById[Id(f.obj)] = f;
                // Sorted by grid, then z, then x of the footprint; stations outside every grid go last.
                var key = cells.Count == 0 ? new[] { g, int.MaxValue, int.MaxValue } : new[] { g, cells.Min(c => c[1]), cells.Min(c => c[0]) };
                stationLayout.Add(new KeyValuePair<int[], Dictionary<string, object>>(key, row));
            }
            stationLayout.Sort((a, b) => a.Key[0] != b.Key[0] ? a.Key[0].CompareTo(b.Key[0])
                : a.Key[1] != b.Key[1] ? a.Key[1].CompareTo(b.Key[1]) : a.Key[2].CompareTo(b.Key[2]));

            var walls = new List<object>();
            var wallObjects = new List<GameObject>();
            for (int g = 0; g < grids.Count; g++)
                foreach (var kv in occupants[g])
                {
                    if (stationIids.Contains(kv.Key)) continue;
                    var cell = kv.Value;
                    foreach (var c in cell) blocked.Add(CellKey(g, c[0], c[1]));
                    var wall = grids[g].GetGridOccupant(new GridIndex(cell[0][0], 0, cell[0][1]));
                    var row = new Dictionary<string, object> { ["id"] = wall == null ? (long?)null : Id(wall) };
                    if (grids.Count > 1) row["grid"] = g;
                    row["cells"] = cell;
                    row["name"] = wall == null ? null : wall.name;
                    walls.Add(row);
                    if (wall != null) wallObjects.Add(wall);
                }
            var terrain = new List<object>();
            for (int g = 0; g < grids.Count; g++) terrain.Add(Terrain(grids[g], mask, blocked, g));

            // ---- state
            var known = new Dictionary<int, GameObject>();
            foreach (var f in found.Values.Where(f => f.station || f.item)) known[f.obj.GetInstanceID()] = f.obj;
            foreach (var chef in chefs) known[chef.GetInstanceID()] = chef;

            var chefRows = chefs.Select(c => ChefRow(c, grids, known)).OrderBy(r => r["player"] as int? ?? int.MaxValue).Cast<object>().ToList();
            var heldIds = new HashSet<long>(chefRows.Select(r => ((Dictionary<string, object>)r)["held"] as long?).Where(id => id.HasValue).Select(id => id.Value));

            var stationState = new List<object>();
            int fires = 0;
            foreach (var kv in stationLayout)
            {
                var obj = stationById[(long)kv.Value["id"]];
                var row = new Dictionary<string, object> { ["id"] = kv.Value["id"], ["pos"] = XZ(obj.obj.transform.position) };
                var attach = obj.obj.GetComponent<ServerAttachStation>();
                if (attach != null) row["holds"] = IdOrNull(attach.InspectItem());
                AddFire(row, obj.flammable);
                if (obj.OnFire) fires++;
                var cooker = obj.obj.GetComponent<ServerCookingStation>();
                if (cooker != null) row["cooking_speed"] = HarmonyLib.AccessTools.Field(typeof(ServerCookingStation), "m_cookingSpeed").GetValue(cooker);
                if (cooker != null && StationCooking != null) row["heating"] = (bool)StationCooking.GetValue(cooker);
                var washer = obj.obj.GetComponent<ServerWashingStation>();
                if (washer != null)
                {
                    var config = obj.obj.GetComponent<WashingStation>();
                    int? plates = WashPlateCount == null ? (int?)null : (int)WashPlateCount.GetValue(washer);
                    float? timer = WashTimer == null ? (float?)null : (float)WashTimer.GetValue(washer);
                    row["dirty_plates"] = plates;
                    row["wash"] = timer.HasValue && config != null && config.m_cleanPlateTime > 0f ? (float?)R(timer.Value / config.m_cleanPlateTime) : null;
                }
                stationState.Add(row);
            }

            var itemRows = items.Select(f => ItemRow(f, grids, heldIds, stationIids))
                .OrderBy(r => r["kind"] as string, StringComparer.Ordinal).ThenBy(r => (long)r["id"]).Cast<object>().ToList();
            fires += itemRows.Count(r => ((Dictionary<string, object>)r).ContainsKey("fire"));

            var gridState = grids.Select((g, i) => (object)new { id = i, origin = XZ(g.GetPosFromGridLocation(new GridIndex(0, 0, 0))) }).ToList();
            ReadRoundScoreOrders(out var round, out var score, out var orders);

            var rawSet = found.Values.Select(f => f.obj).Concat(wallObjects);
            var objects = RawObjects(rawSet, grids, occupants);

            // ---- write
            string gameState = GameUtils.DebugGetState();
            const string inLevel = "InLevel - ";
            string scene = gameState.StartsWith(inLevel) ? gameState.Substring(inLevel.Length) : gameState;
            string Lines(IEnumerable<object> rows, string pad) => rows == null ? "null" : !rows.Any() ? "[]"
                : "[\n" + string.Join(",\n", rows.Select(r => pad + "  " + JsonConvert.SerializeObject(r)).ToArray()) + "\n" + pad + "]";
            int? levelId = null;
            try { levelId = GameUtils.GetLevelID(); }
            catch (Exception ex) { Recorder.Log.LogWarning($"[RL snapshot] GetLevelID failed: {ex.Message}"); }
            var json = "{\n"
                + $"  \"schema_version\": {SchemaVersion},\n  \"frame\": {Time.frameCount},\n  \"level_id\": {JsonConvert.SerializeObject(levelId)},\n"
                + $"  \"scene\": {JsonConvert.ToString(scene)},\n"
                + "  \"layout\": {\n"
                + $"    \"grids\": {Lines(terrain, "    ")},\n"
                + $"    \"stations\": {Lines(stationLayout.Select(kv => (object)kv.Value), "    ")},\n"
                + $"    \"walls\": {Lines(walls, "    ")}\n"
                + "  },\n"
                + "  \"state\": {\n"
                + $"    \"round\": {JsonConvert.SerializeObject(round)},\n"
                + $"    \"score\": {JsonConvert.SerializeObject(score)},\n"
                + $"    \"orders\": {Lines(orders, "    ")},\n"
                + $"    \"grids\": {JsonConvert.SerializeObject(gridState)},\n"
                + $"    \"chefs\": {Lines(chefRows, "    ")},\n"
                + $"    \"stations\": {Lines(stationState, "    ")},\n"
                + $"    \"items\": {Lines(itemRows, "    ")}\n"
                + "  },\n"
                + $"  \"objects\": {Lines(objects, "  ")}\n}}\n";

            var snapshot = Newtonsoft.Json.Linq.JObject.Parse(json);
            if (orders == null || score == null || round == null || levelId == null) throw new InvalidOperationException("Incomplete native round");
            var flow = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            if (flow != expectedFlow) throw new InvalidOperationException("Round identity changed");
            snapshot["snapshot_id"] = request.ToString("N");
            snapshot["game_instance_id"] = Recorder.Game;
            snapshot["round_instance_id"] = episode;
            snapshot["flow_id"] = flow.GetInstanceID();
            snapshot["terminated"] = terminal;
            if (terminal) snapshot["termination_reason"] = "round_timer_expired";
            var heaters = snapshot["state"]["stations"].Where(st=>st["cooking_speed"]!=null && st["holds"]!=null && st["holds"].Type!=Newtonsoft.Json.Linq.JTokenType.Null).ToDictionary(st=>(long)st["holds"]);
            foreach (var it in snapshot["state"]["items"].Where(it=>(string)it["kind"]=="cookware")){
                Newtonsoft.Json.Linq.JToken holder;
                it["heater_station_id"] = heaters.TryGetValue((long)it["id"],out holder) ? holder["id"].DeepClone() : Newtonsoft.Json.Linq.JValue.CreateNull();
            }
            return snapshot;
        }
    }
}
