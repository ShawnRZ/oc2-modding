using System;
using System.Collections;
using System.IO;
using BepInEx;
using Newtonsoft.Json.Linq;
using UnityEngine;

[BepInPlugin("local.oc2.entityv2","OC2 Entity Environment","0.1.4")]
[BepInProcess("Overcooked2.exe")]
public sealed class RLStateMod : BaseUnityPlugin {
    readonly TimeController clock=new TimeController();
    PythonBridge bridge;
    string owner, episode;
    Guid request;
    int sequence;
    bool stepping, capturing, rgb, ended;
    float start, heartbeatChecked, lease;
    ServerCampaignFlowController flow;
    object terminalState,terminalEvents;
    float terminalTime;
    int terminalScore, previousScore;
    bool actionWindow,comboMode;
    bool restarting;
    int oldFlowId;
    float restartDeadline, firstNewTick;
    string restartScene;
    GameModes.Kind restartMode;
    const string RestartBuild="restart-v1";
    void BeginRestart(string nextEpisode, string target, string mode){

        var status=typeof(InGamePauseMenu).Assembly.GetType("ConnectionStatus",true);
        if((bool)status.GetMethod("IsInSession",System.Reflection.BindingFlags.Static|System.Reflection.BindingFlags.Public|System.Reflection.BindingFlags.NonPublic,null,Type.EmptyTypes,null).Invoke(null,null))throw new InvalidOperationException("Local offline Story required");
        var sceneNow=UnityEngine.SceneManagement.SceneManager.GetActiveScene();
        targetIndex=-1;
        if(target!=null || mode!=null){
            var session=GameUtils.GetGameSession();
            if(mode!="survival" || session==null || session.GameModeKind!=GameModes.Kind.Survival)
                throw new InvalidOperationException("A local Survival session is required");
            int index=target=="1-2"?2:target=="1-3"?3:target=="2-1"?7:-1;
            if(index<0)throw new ArgumentException("Invalid target");
            string scene=index==2?"s_sushi_1_2":index==3?"s_sushi_1_3":"s_rapids_2_1";
            targetIndex=index;
            if(sceneNow.name!=scene){
                bool onMap=sceneNow.name==session.TypeSettings.WorldMapScene;
                if(!onMap && !StateCollector.Supported(sceneNow.name))throw new InvalidOperationException("Unsupported source scene: "+sceneNow.name);
                var directory=session.Progress.GetSceneDirectory();
                var entry=directory.Scenes[index];
                var variant=entry.GetSceneVarient(2);
                if(variant==null || variant.SceneName!=scene || variant.PlayerCount!=2 ||
                   !session.Progress.GetProgress(index).Purchased)throw new InvalidOperationException("Unlocked two-player target required");
                var source=onMap?null:UnityEngine.Object.FindObjectOfType<ServerCampaignFlowController>();
                if(!onMap && (!source || (!source.InRound && !source.RoundTimer.TimeExpired())))throw new InvalidOperationException("Invalid source flow");
                if(source && source.InRound)StateCollector.LocalRound();
                oldFlowId=source?source.GetInstanceID():0;
                bool settled=source && !source.InRound;
                clock.Resume();Unbind();episode=nextEpisode;ended=false;
                restartMode=session.GameModeKind;restartScene=scene;firstNewTick=-1;
                restartDeadline=Time.realtimeSinceStartup+90;restarting=true;waitingMap=true;
                if(settled)SettlementRestart.ArmContinue(()=>owner!=null && waitingMap && restarting);
                else if(!onMap){GameUtils.RequireManager<MultiplayerController>().StopSynchronisation();GameUtils.QuitLevel();}
                return;
            }
            if(GameUtils.GetLevelID()!=index)throw new InvalidOperationException("Current scene/level mismatch");
        }
        if(!StateCollector.Supported(sceneNow.name))throw new InvalidOperationException("Unsupported Story scene");
        if(ended && terminalState!=null && flow && !flow.InRound && flow.RoundTimer.TimeExpired()){
            var terminal=(JObject)terminalState;
            if((string)terminal["scene"]!=sceneNow.name ||
               ((JArray)terminal["state"]["chefs"]).Count!=2 || (int)terminal["level_id"]!=GameUtils.GetLevelID())
                throw new InvalidOperationException("Unexpected settlement identity");
            var finished=flow;
            oldFlowId=finished.GetInstanceID();
            restartScene=sceneNow.name;
            restartMode=GameUtils.GetGameSession().GameModeKind;
            restartDeadline=Time.realtimeSinceStartup+90;
            firstNewTick=-1;
            restarting=true;
            SettlementRestart.Arm(()=>{
                if(!finished || flow!=finished || owner==null || !restarting || finished.InRound ||
                   UnityEngine.SceneManagement.SceneManager.GetActiveScene().name!=restartScene)return false;
                Unbind();
                episode=nextEpisode;
                ended=false;
                Logger.LogInfo("Native settlement restart accepted "+request);
                return true;
            });
            return;
        }
        var current=StateCollector.LocalRound();
        foreach(var menu in Resources.FindObjectsOfTypeAll<InGamePauseMenu>())
            Logger.LogInfo("Pause menu inventory: name="+menu.name+" scene="+menu.gameObject.scene.name+" active="+menu.gameObject.activeInHierarchy);
        var loader=typeof(InGamePauseMenu).Assembly.GetType("ServerMessenger",true).GetMethod("LoadLevel",
            System.Reflection.BindingFlags.Static|System.Reflection.BindingFlags.Public|System.Reflection.BindingFlags.NonPublic,
            null,new[]{typeof(string),typeof(GameState),typeof(bool),typeof(GameState)},null);
        if(loader==null)throw new MissingMethodException("ServerMessenger.LoadLevel");
        var multiplayer=GameUtils.RequireManager<MultiplayerController>();
        if(!multiplayer)throw new InvalidOperationException("Missing multiplayer controller");
        clock.Resume();
        Unbind();
        oldFlowId=current.GetInstanceID();
        restartScene=sceneNow.name;
            restartMode=GameUtils.GetGameSession().GameModeKind;
        episode=nextEpisode;
        ended=false;
        firstNewTick=-1;
        restartDeadline=Time.realtimeSinceStartup+90;
        restarting=true;
        Logger.LogInfo("Restart dispatched: "+request+" oldFlow="+oldFlowId);
        multiplayer.StopSynchronisation();
        loader.Invoke(null,new object[]{restartScene,GameState.LoadKitchen,true,GameState.RunKitchen});
    }
    bool waitingMap;
    int targetIndex=-1;
    void CheckRestart(){
        if(Time.realtimeSinceStartup>restartDeadline)throw new TimeoutException("New playable round not verified");
        if(waitingMap){
            var session=GameUtils.GetGameSession();
            if(session==null || UnityEngine.SceneManagement.SceneManager.GetActiveScene().name!=session.TypeSettings.WorldMapScene)return;
            var map=UnityEngine.Object.FindObjectOfType<ServerWorldMapFlowController>();
            var avatars=UnityEngine.Object.FindObjectsOfType<MapAvatarControls>();
            if(!map || avatars.Length==0)return;
            // The map components exist before the native unfold/synchronisation gate opens.
            if((GameState)HarmonyLib.AccessTools.Field(typeof(ServerWorldMapFlowController),"m_State").GetValue(map)!=GameState.InMap)return;
            if(HarmonyLib.AccessTools.Field(typeof(ServerWorldMapFlowController),"m_baseObject").GetValue(map)==null)return;
            if(avatars.Length!=1 || session.GameModeKind!=restartMode)throw new InvalidOperationException("Ambiguous map session");
            foreach(var portal in UnityEngine.Object.FindObjectsOfType<LevelPortalMapNode>()){
                if(portal.LevelIndex!=targetIndex)continue;
                if(portal.GetState()!=WorldMapKitchenLevelIconUI.State.Purchased)throw new InvalidOperationException("Target unavailable");
                waitingMap=false;
                HarmonyLib.AccessTools.Method(typeof(ServerWorldMapFlowController),"OnSelectLevelPortal").Invoke(map,new object[]{avatars[0],portal});
                Logger.LogInfo("Native map selection dispatched "+targetIndex);
                return;
            }
            return;
        }
        var candidate=UnityEngine.Object.FindObjectOfType<ServerCampaignFlowController>();
        if(!candidate || candidate.GetInstanceID()==oldFlowId || !candidate.InRound)return;
        if(UnityEngine.SceneManagement.SceneManager.GetActiveScene().name!=restartScene)
            throw new InvalidOperationException("Unexpected destination");
        var chefs=UnityEngine.Object.FindObjectsOfType<PlayerControls>();
        if(chefs.Length!=2 || candidate.RoundTimer==null)return;
        var current=StateCollector.LocalRound();
        if(targetIndex>=0 && (GameUtils.GetLevelID()!=targetIndex ||
            GameUtils.GetGameSession().LevelSettings.SceneDirectoryVarientEntry.PlayerCount!=2 ||
            current.GetLevelConfig()!=GameUtils.GetGameSession().LevelSettings.SceneDirectoryVarientEntry.LevelConfig))
            throw new InvalidOperationException("Target config mismatch");
        var team=current.GetMonitorForTeam(TeamID.One);
        if(team==null)return;
        if(GameUtils.GetGameSession().GameModeKind!=restartMode)throw new InvalidOperationException("Restart changed mode");
        float tick=current.RoundTimer.TimeElapsed;
        if(restartMode==GameModes.Kind.Survival){
            if(!(current.RoundTimer is ServerModifiableRoundTimer))throw new InvalidOperationException("Expected survival countdown");
            tick=(float)HarmonyLib.AccessTools.Field(typeof(ServerRoundTimer),"m_timeLimit").GetValue(current.RoundTimer)-tick;
        }
        if(tick<0 || tick>5 || team.Score.GetTotalScore()!=0)throw new InvalidOperationException("Invalid opening state");
        if(firstNewTick<0){firstNewTick=tick;return;}
        if(tick<=firstNewTick)return;
        flow=current;
        flow.RoundDeactivatedCallback+=OnRoundEnd;
        clock.Pause();
        SurvivalClock.Bind(flow.RoundTimer);start=SimulationClock();
        restarting=false;
        Logger.LogInfo("Restart verified: "+request+" newFlow="+current.GetInstanceID()+" elapsed="+tick);
        Capture();
    }
    float SimulationClock(){return flow.RoundTimer is ServerModifiableRoundTimer ? SurvivalClock.Elapsed : flow.RoundTimer.TimeElapsed;}
    void Awake(){RewardEventCollector.Install();SurvivalClock.Install();TeacherV2Manual.Recorder.Log=Logger;SettlementRestart.Install();bridge=new PythonBridge();File.WriteAllText(Path.Combine(bridge.Dir,bridge.Session+".restart-v1"),RestartBuild);Logger.LogInfo("Entity V2 bridge ready "+bridge.Session);}
    NativeAction[] controls=new NativeAction[2];
    void Unbind(){RewardEventCollector.Reset(null,null);SurvivalClock.Bind(null);foreach(var c in controls)if(c!=null)c.Restore();Array.Clear(controls,0,2);if(flow)flow.RoundDeactivatedCallback-=OnRoundEnd;flow=null;episode=null;terminalState=null;}
    void Release(){SettlementRestart.Clear();waitingMap=false;restarting=false;stepping=false;capturing=false;clock.Resume();Unbind();owner=null;}
    void OnDestroy(){Release();}
    void OnRoundEnd(){
        if(ended || !flow || !flow.RoundTimer.TimeExpired())return;
        try{
            terminalEvents=RewardEventCollector.Seal();terminalTime=SimulationClock();
            terminalScore=flow.GetMonitorForTeam(TeamID.One).Score.GetTotalScore();
            terminalState=JObject.FromObject(StateCollector.Read(flow,episode,request,true));
            ended=true;
        }catch(Exception e){Logger.LogError(e);terminalState=null;ended=true;}
    }
    void LateUpdate(){
        try {
            if(owner!=null && Time.realtimeSinceStartup-heartbeatChecked>.5f){
                heartbeatChecked=Time.realtimeSinceStartup;
                string beat=Path.Combine(bridge.Dir,bridge.Session+"-"+owner+".beat");
                if(File.Exists(beat) && (DateTime.UtcNow-File.GetLastWriteTimeUtc(beat)).TotalSeconds<4)lease=heartbeatChecked+10;
                if(heartbeatChecked>lease){Release();return;}
            }
            if(restarting){CheckRestart();return;}
            if(capturing)return;
            if(stepping){
                if(ended){stepping=false;Capture();return;}
                if(!flow || !flow.InRound)throw new InvalidOperationException("Unexpected round exit");
                if(SimulationClock()-start<.2f)return;
                stepping=false;clock.Pause();Capture();return;
            }
            var cmd=bridge.Poll();
            if(cmd==null)return;
            request=new Guid((string)cmd["id"]);
            string client=new Guid((string)cmd["owner"]).ToString("N"),op=(string)cmd["op"];
            if(op=="claim" && owner==null){owner=client;sequence=0;lease=Time.realtimeSinceStartup+10;bridge.Reply(request,new {claimed=true});return;}
            if(client!=owner){bridge.Reply(request,new {error="No matching owner"});return;}
            int seq=(int)cmd["seq"];
            if(seq!=sequence+1){bridge.Reply(request,new {error="Duplicate or skipped sequence"});return;}
            sequence=seq;
            if(op=="close"){Release();bridge.Reply(request,new {released=true});return;}
            if(op=="resume"){clock.Resume();Unbind();bridge.Reply(request,new {paused=false});return;}
            rgb=(bool)cmd["rgb"];comboMode=(string)cmd["action_contract"]=="move9-jkl-v1";
            actionWindow=false;
            if(op=="restart"){BeginRestart(new Guid((string)cmd["episode"]).ToString("N"),(string)cmd["target_level"],(string)cmd["mode"]);return;}
            if(op=="pause"){
                Unbind();flow=StateCollector.LocalRound();flow.RoundDeactivatedCallback+=OnRoundEnd;
                SurvivalClock.Bind(flow.RoundTimer);episode=new Guid((string)cmd["episode"]).ToString("N");ended=false;
                clock.Pause();start=SimulationClock();Capture();return;
            }
            if(!clock.Paused || episode!=(string)cmd["episode"] || ended)throw new InvalidOperationException("Invalid episode boundary");
            if(op!="step")throw new InvalidOperationException("Unexpected operation");
            if(cmd["joint_action"]!=null){
                var pair=(JArray)cmd["joint_action"];
                bool combo=(string)cmd["action_contract"]=="move9-jkl-v1";
                if(combo){
                    if(pair.Count!=4)throw new ArgumentException("Expected four chef rows");
                    for(int row=0;row<4;row++){
                        var buttons=pair[row] as JArray;
                        if(buttons==null || buttons.Count!=4)throw new ArgumentException("Invalid chef row");
                        for(int col=0;col<4;col++)
                            if(buttons[col].Type!=JTokenType.Integer || (int)buttons[col]<0 ||
                               (int)buttons[col]>(row>=2?0:col==0?8:1))throw new ArgumentException("Invalid combo field");
                    }
                }else if(pair.Count!=2)throw new ArgumentException("Expected two actions");
                StateCollector.LocalRound();
                foreach(var chef in UnityEngine.Object.FindObjectsOfType<PlayerControls>()){
                    string id=chef.PlayerIDProvider.GetID().ToString();
                    int i=id=="One"?0:id=="Two"?1:-1;
                    if(i<0)throw new InvalidOperationException("Unexpected player");
                    if(controls[i]==null)controls[i]=new NativeAction(chef,SimulationClock);
                    if(combo)controls[i].ApplyCombo((int)pair[i][0],(int)pair[i][1],(int)pair[i][2],(int)pair[i][3]);
                    else controls[i].Apply((int)pair[i]);
                }
            }
            RewardEventCollector.Open(flow,episode,request);actionWindow=true;start=SimulationClock();clock.Resume();stepping=true;
        } catch(Exception e){Logger.LogError(e);Release();bridge.Reply(request,new {error=e.GetBaseException().ToString()});}
    }
    void Capture(){
        capturing=true;
        if(rgb)StartCoroutine(EndFrame());else Finish();
    }
    IEnumerator EndFrame(){yield return new WaitForEndOfFrame();if(capturing)Finish();}
    void Finish(){
        Texture2D im=null;
        try{
            object state=ended?terminalState:StateCollector.Read(flow,episode,request,false);
            if(state==null)throw new InvalidOperationException("Terminal state unavailable");
            if(rgb){
                im=new Texture2D(Screen.width,Screen.height,TextureFormat.RGB24,false);
                im.ReadPixels(new Rect(0,0,Screen.width,Screen.height),0,0);im.Apply();
                File.WriteAllBytes(bridge.PathFor(request,".png"),im.EncodeToPNG());
            }
            int score=ended?terminalScore:flow.GetMonitorForTeam(TeamID.One).Score.GetTotalScore();
            int reward=actionWindow?checked(score-previousScore):0;
            bridge.Reply(request,new {snapshot_id=request.ToString("N"),episode_id=episode,seq=sequence,
                restart_api=RestartBuild,flow_id=flow?flow.GetInstanceID():0,schema="oc2.raw.v2",action_contract=comboMode?"move9-jkl-v1":"joint-fixed-200ms-v1",native_inputs=comboMode && actionWindow && !ended ? Array.ConvertAll(controls,c=>c.State()) : null,state,frame=Time.frameCount,
                shadow_events=actionWindow?(ended?terminalEvents:RewardEventCollector.Seal()):null,reward,truncated=false,termination_reason=ended?"round_timer_expired":null,requested_game_seconds=actionWindow?.2f:0f,terminated=ended,final_score=ended?(int?)terminalScore:null,paused=clock.Paused,
                actual_game_seconds=(ended?terminalTime:SimulationClock())-start});
            previousScore=score;actionWindow=false;capturing=false;
        }catch(Exception e){Logger.LogError(e);Release();bridge.Reply(request,new {error=e.GetBaseException().ToString()});}
        finally{if(im)Destroy(im);}
    }
}


internal static class SurvivalClock {
    static object timer;
    internal static float Elapsed { get; private set; }
    internal static void Bind(object instance){timer=instance;Elapsed=0;}
    internal static void Install(){
        new HarmonyLib.Harmony("local.oc2.entityv2.timer").Patch(
            HarmonyLib.AccessTools.DeclaredMethod(typeof(ServerModifiableRoundTimer),"Update"),
            prefix:new HarmonyLib.HarmonyMethod(typeof(SurvivalClock),"Before"),
            postfix:new HarmonyLib.HarmonyMethod(typeof(SurvivalClock),"After"));
    }
    static void Before(ServerModifiableRoundTimer __instance,out float __state){__state=__instance.TimeElapsed;}
    static void After(ServerModifiableRoundTimer __instance,float __state){
        if(ReferenceEquals(timer,__instance))Elapsed+=__state-__instance.TimeElapsed;
    }
}
