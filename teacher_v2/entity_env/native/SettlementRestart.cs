using System;
using System.Linq;
using System.Collections.Generic;
using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;

// Add a local session request at the native coroutine's existing restart decision.
// The caller still passes the native duration, animation, skip and restart guards.
internal static class SettlementRestart {
    static Func<bool> consume,continueRequest;
    internal static void ArmContinue(Func<bool> check){continueRequest=check;}
    internal static void Arm(Func<bool> check){consume=check;}
    internal static void Clear(){consume=null;continueRequest=null;}
    internal static void Install(){
        foreach(var type in new[]{typeof(ScoreScreenOutroFlowroutine),typeof(SurvivalModeOutroFlowroutine)}){
        var iterator=type.GetNestedTypes(BindingFlags.NonPublic)
            .Single(t=>t.Name.StartsWith("<Run>") && t.GetMethod("MoveNext")!=null);
        new Harmony("local.oc2.entityv2.settlement").Patch(iterator.GetMethod("MoveNext"),
            transpiler:new HarmonyMethod(typeof(SettlementRestart),"Patch"));
        }
    }
    static IEnumerable<CodeInstruction> Patch(IEnumerable<CodeInstruction> instructions){
        var code=instructions.ToList();
        int count=0, selectCount=0;
        for(int i=1;i<code.Count;i++){
            var field=code[i-1].operand as FieldInfo;
            var method=code[i].operand as MethodInfo;
            if(field!=null && field.DeclaringType==typeof(SurvivalModeOutroFlowroutine) && field.Name=="m_selectButton" &&
               method==typeof(ILogicalButton).GetMethod("JustPressed") &&
               code.Skip(Math.Max(0,i-7)).Take(Math.Min(7,i)).Any(c=>c.operand as MethodInfo==typeof(SurvivalModeRatingUIController).GetMethod("AllowedToSkip"))){
                code[i].opcode=OpCodes.Call;
                code[i].operand=typeof(SettlementRestart).GetMethod("Continue",BindingFlags.Static|BindingFlags.NonPublic);
                selectCount++;
            }
            if(field==null || (field.DeclaringType!=typeof(ScoreScreenOutroFlowroutine) && field.DeclaringType!=typeof(SurvivalModeOutroFlowroutine)) ||
               field.Name!="m_restartButton" || method!=typeof(ILogicalButton).GetMethod("JustPressed"))continue;
                        if(!code.Skip(Math.Max(0,i-6)).Take(Math.Min(6,i)).Any(c=>{
                var check=c.operand as MethodInfo;
                return check!=null && (check.DeclaringType==typeof(StarRatingUIController) || check.DeclaringType==typeof(SurvivalModeRatingUIController)) && check.Name=="AllowedToRestart";
            }))continue;
            code[i].opcode=OpCodes.Call;
            code[i].operand=typeof(SettlementRestart).GetMethod("Requested",BindingFlags.Static|BindingFlags.NonPublic);
            count++;
        }
        if(code.Any(c=>(c.operand as FieldInfo)?.DeclaringType==typeof(SurvivalModeOutroFlowroutine)) && selectCount!=1)throw new InvalidOperationException("Missing survival continue gate");
        if(count!=1)throw new InvalidOperationException("Unexpected settlement decision count: "+count);
        return code;
    }
    static bool Continue(ILogicalButton button){bool physical=button.JustPressed();if(continueRequest==null || !continueRequest())return physical;continueRequest=null;return true;}
    static bool Requested(ILogicalButton button){
        bool physical=button.JustPressed();
        if(consume==null || !consume())return physical;
        Clear();
        return true;
    }
}
