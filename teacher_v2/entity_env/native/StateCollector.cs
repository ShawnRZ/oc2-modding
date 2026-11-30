using System;
using System.Collections;
using System.Linq;
using System.Reflection;
using UnityEngine;
using Object = UnityEngine.Object;

internal static class StateCollector {
    internal static ServerCampaignFlowController LocalRound() {
        var flow = Object.FindObjectOfType<ServerCampaignFlowController>();
        var session = GameUtils.GetGameSession();
        if (!flow || !flow.InRound || session == null || (session.GameModeKind != GameModes.Kind.Campaign && session.GameModeKind != GameModes.Kind.Survival))
            throw new InvalidOperationException("Local campaign round required: scene=" +
                UnityEngine.SceneManagement.SceneManager.GetActiveScene().name + ", campaign_flow=" +
                (flow ? flow.GetType().Name : "missing") + ", in_round=" +
                (flow ? flow.InRound.ToString() : "unavailable") + ", session_mode=" +
                (session == null ? "missing" : session.GameModeKind.ToString()) + ", kitchen_flow=" +
                (Object.FindObjectOfType<ServerKitchenFlowControllerBase>() ?
                 Object.FindObjectOfType<ServerKitchenFlowControllerBase>().GetType().Name : "missing"));
        var chefs = Object.FindObjectsOfType<PlayerControls>();
        if (chefs.Length != 2 || chefs.Any(c => !c.PlayerIDProvider || !c.PlayerIDProvider.IsLocallyControlled()))
            throw new InvalidOperationException("Two locally controlled chefs required");
        if(!Supported(UnityEngine.SceneManagement.SceneManager.GetActiveScene().name))throw new InvalidOperationException("Story 2-1 two-player configuration required");
        return flow;
    }

    internal static bool Supported(string scene) {
        return scene=="s_sushi_1_2" || scene=="s_sushi_1_3" || scene=="s_rapids_2_1";
    }
    internal static Newtonsoft.Json.Linq.JObject Read(ServerCampaignFlowController flow,string episode,Guid request,bool terminal) {
        return TeacherV2Manual.KitchenSnapshot.Capture(flow,episode,request,terminal);
    }
}
namespace TeacherV2Manual {
    internal static class Recorder {
        internal static BepInEx.Logging.ManualLogSource Log;
        internal static readonly string Game=Guid.NewGuid().ToString("N");
    }
}
