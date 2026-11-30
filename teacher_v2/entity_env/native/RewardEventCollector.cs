using System;
using System.Collections.Generic;
using System.Reflection;
using HarmonyLib;
using Newtonsoft.Json.Linq;
using UnityEngine;

// Shadow journal only. Never infer provenance from equality of food definitions.
internal static class RewardEventCollector {
    static object flow;
    static string episode,request;
    static long serial,begin;
    static JArray events;
    static string fault;
    static readonly MethodInfo ingredient = AccessTools.Method(typeof(TeacherV2Manual.KitchenSnapshot),"IngredientObject");
    static readonly MethodInfo foods = AccessTools.Method(typeof(TeacherV2Manual.KitchenSnapshot),"Foods");
    static JArray Contents(GameObject obj){
        var c=obj.GetComponent<ServerIngredientContainer>();
        if(c==null) throw new InvalidOperationException("Missing server contents");
        return JArray.FromObject(foods.Invoke(null,new object[]{c.GetContents()}));
    }
    static void Guard(Action action){if(events!=null)try{action();}catch(Exception ex){fault=ex.ToString();}}
    static int Physical(GameObject o){return o.GetInstanceID();}
    static void Emit(string kind,object payload){
        if(events==null)return;
        try{events.Add(JObject.FromObject(new {seq=++serial,kind,frame=Time.frameCount,payload}));}
        catch(Exception e){fault=e.ToString();}
    }
    internal static void Reset(object controller,string ep){
        flow=controller;episode=ep;request=null;events=null;serial=0;fault=null;
    }
    internal static void Open(object controller,string ep,Guid req){
        if(!ReferenceEquals(flow,controller)||episode!=ep)Reset(controller,ep);
        begin=serial;request=req.ToString("N");events=new JArray();fault=null;
    }
    internal static object Seal(){
        if(events==null)return null;
        var batch=new {episode,request,start=begin+1,end=serial,events,error=fault};
        events=null;return batch;
    }
    static void Hook(Harmony h,MethodBase m,string pre,string post){
        if(m==null)throw new MissingMethodException("Missing shadow event method: "+pre+"/"+post);
        h.Patch(m,pre==null?null:new HarmonyMethod(typeof(RewardEventCollector),pre),
                  post==null?null:new HarmonyMethod(typeof(RewardEventCollector),post));
    }
    internal static void Install(){
        var h=new Harmony("local.oc2.v2.shadow.events");
        var campaign=typeof(ServerCampaignFlowController);
        Hook(h,AccessTools.Method(campaign,"OnSuccessfulDelivery"),null,"Delivered");
        Hook(h,AccessTools.Method(campaign,"OnFailedDelivery"),null,"Wrong");
        Hook(h,AccessTools.Method(campaign,"OnOrderAdded"),null,"Added");
        Hook(h,AccessTools.Method(campaign,"OnOrderExpired"),null,"Expired");
        Hook(h,AccessTools.Method(typeof(ServerPlayerAttachmentCarrier),"CarryItem",new[]{typeof(GameObject)}),null,"Carry");
        Hook(h,AccessTools.Method(typeof(ServerWorkableItem),"DoWork",new[]{typeof(ServerAttachStation),typeof(GameObject),typeof(int)}),"WorkBegin","WorkEnd");
        Hook(h,AccessTools.Method(typeof(ServerCookingHandler),"Cook",new[]{typeof(float)}),"CookBegin","CookEnd");
        Hook(h,AccessTools.Method(typeof(ServerIngredientContainer),"AddIngredient"),"PlaceBegin","PlaceEnd");
        Hook(h,AccessTools.Method(typeof(ServerIngredientContainer),"CopyContents",new[]{typeof(AssembledDefinitionNode[])}),"PlaceBegin","PlaceEnd");
    }
    static void Delivered(ServerCampaignFlowController __instance,OrderController.OrderID __0,RecipeList.Entry __1,bool __3){
        if(ReferenceEquals(flow,__instance))Emit("delivery",new {order=__0.m_id,recipe=__1.m_order.name,combo=__3});
    }
    static void Wrong(ServerCampaignFlowController __instance){if(ReferenceEquals(flow,__instance))Emit("wrong_delivery",new {});}
    static void Added(ServerCampaignFlowController __instance,OrderController.OrderID __1){if(ReferenceEquals(flow,__instance))Emit("order_added",new {order=__1.m_id});}
    static void Expired(ServerCampaignFlowController __instance,OrderController.OrderID __1){if(ReferenceEquals(flow,__instance))Emit("expired",new {order=__1.m_id});}
    static void Carry(ServerPlayerAttachmentCarrier __instance,GameObject __0){
        Guard(delegate{
            if(!__0 || __instance.InspectCarriedItem()!=__0 ||
              (!__0.GetComponent<WorkableItem>() && !__0.GetComponent<IngredientPropertiesComponent>()))return;
            var f=JObject.FromObject(ingredient.Invoke(null,new object[]{__0}));
            if(f["uid"]!=null && ((JArray)f["steps"]).Count==0)
                Emit("pickup",new {physical=Physical(__0),food=f});
        });
    }
    static void WorkBegin(ServerAttachStation __0,out GameObject __state){
        __state=events==null?null:__0.InspectItem();
    }
    static void WorkEnd(ServerAttachStation __0,GameObject __state){
        Guard(delegate{
            var item=__0.InspectItem();
            if(ReferenceEquals(__state,null)||!item||ReferenceEquals(item,__state))return;
            var f=JObject.FromObject(ingredient.Invoke(null,new object[]{item}));
            Emit("chop",new {physical=Physical(item),foods=new[]{f}});
        });
    }
    static void CookBegin(ServerCookingHandler __instance,out string __state){
        __state=events==null?null:__instance.GetCookedOrderState().ToString();
    }
    static void CookEnd(ServerCookingHandler __instance,string __state){
        Guard(delegate{
            if(__state!="Raw"||__instance.GetCookedOrderState().ToString()!="Cooked")return;
            string process=__instance.AccessCookingType.name;
            if(process!="Pot" && process!="DeepFatFryer")throw new InvalidOperationException("Unknown cooking step "+process);
            var contents=Contents(__instance.gameObject);
            foreach(JObject f in contents)((JArray)f["steps"]).Add(process);
            Emit(process=="Pot"?"cook":"fry",new {physical=Physical(__instance.gameObject),foods=contents});
        });
    }
    static void PlaceBegin(ServerIngredientContainer __instance,out JArray __state){
        __state=null;
        if(events!=null && __instance.GetComponent<Plate>())try{__state=Contents(__instance.gameObject);}catch(Exception e){fault=e.ToString();}
    }
    static void PlaceEnd(ServerIngredientContainer __instance,JArray __state){
        if(__state==null)return;
        Guard(delegate{
            var after=Contents(__instance.gameObject);
            if(!JToken.DeepEquals(after,__state))Emit("plate",new {physical=Physical(__instance.gameObject),before=__state,after});
        });
    }
}