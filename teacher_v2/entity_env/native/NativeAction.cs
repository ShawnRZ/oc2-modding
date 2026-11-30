using System;
using UnityEngine;

// Only the two local chefs' per-round controls are replaced.
internal sealed class NativeAction {
    abstract class Element { public ILogicalElement original; public void GetLogicTreeData(out AcyclicGraph<ILogicalElement,LogicalLinkInfo> graph,out AcyclicGraph<ILogicalElement,LogicalLinkInfo>.Node node){original.GetLogicTreeData(out graph,out node);} }
    sealed class Axis : Element, ILogicalValue {
        public float value;
        public float GetValue(){return value;}
    }
    sealed class Button : Element, ILogicalButton {
        bool held, pressClaim, releaseClaim;
        int pressed=-1,released=-1;
        float since;
        internal Func<float> now;
        public void Set(bool value){
            if(held==value)return;
            held=value;
            if(value){pressed=Time.frameCount+1;pressClaim=false;since=now();}
            else {released=Time.frameCount+1;releaseClaim=false;}
        }
        public bool IsDown(){return held;}
        public float GetHeldTimeLength(){return held?now()-since:0;}
        public bool JustPressed(){return pressed==Time.frameCount;}
        public bool JustReleased(){return released==Time.frameCount;}
        public bool HasUnclaimedPressEvent(){return JustPressed()&&!pressClaim;}
        public bool HasUnclaimedReleaseEvent(){return JustReleased()&&!releaseClaim;}
        public void ClaimPressEvent(){pressClaim=true;}
        public void ClaimReleaseEvent(){releaseClaim=true;}
    }
    readonly Axis horizontal=new Axis(),vertical=new Axis();
    readonly Button pickup=new Button(),use=new Button(),dash=new Button();
    readonly PlayerControls.ControlSchemeData scheme;
    readonly ILogicalValue oldX,oldY;
    readonly ILogicalButton oldPickup,oldUse,oldDash;
    public NativeAction(PlayerControls chef,Func<float> simulationTime){
        pickup.now=use.now=dash.now=simulationTime;
        scheme=chef.ControlScheme;
        oldX=scheme.m_moveX;oldY=scheme.m_moveY;oldPickup=scheme.m_pickupButton;
        oldUse=scheme.m_worksurfaceUseButton;oldDash=scheme.m_dashButton;
        horizontal.original=oldX;vertical.original=oldY;pickup.original=oldPickup;use.original=oldUse;dash.original=oldDash;
        scheme.m_moveX=horizontal;scheme.m_moveY=vertical;scheme.m_pickupButton=pickup;
        scheme.m_worksurfaceUseButton=use;scheme.m_dashButton=dash;
    }
    public void Apply(int a){
        if(a<0||a>7)throw new ArgumentOutOfRangeException("action");
        horizontal.value=a==3?-1:a==4?1:0;
        vertical.value=a==1?-1:a==2?1:0;
        pickup.Set(a==6);use.Set(a==5);dash.Set(a==7);
    }
    public void ApplyCombo(int move,int j,int k,int l){
        if(move<0 || move>8 || (j&~1)!=0 || (k&~1)!=0 || (l&~1)!=0)
            throw new ArgumentException("Invalid movement or button");
        horizontal.value=move>=2 && move<=4?1:move>=6 && move<=8?-1:0;
        vertical.value=move==8 || move==1 || move==2?-1:move>=4 && move<=6?1:0;
        pickup.Set(j==1);use.Set(k==1);dash.Set(l==1);
    }
    public object State(){
        return new {x=horizontal.value,y=vertical.value,j=pickup.IsDown(),k=use.IsDown(),l=dash.IsDown(),
            held_k_seconds=use.GetHeldTimeLength()};
    }
    public void Restore(){
        scheme.m_moveX=oldX;scheme.m_moveY=oldY;scheme.m_pickupButton=oldPickup;
        scheme.m_worksurfaceUseButton=oldUse;scheme.m_dashButton=oldDash;
    }
}
