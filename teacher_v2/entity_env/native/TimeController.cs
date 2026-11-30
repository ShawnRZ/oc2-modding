using System;
using UnityEngine;
internal sealed class TimeController {
    TimeManager owner;
    public bool Paused {get {return owner!=null;}}
    public void Pause(){
        if(Paused)return;
        owner=UnityEngine.Object.FindObjectOfType<TimeManager>();
        if(!owner)throw new InvalidOperationException("Missing TimeManager");
        owner.SetPaused(TimeManager.PauseLayer.Main,true,this);
    }
    public void Resume(){
        if(owner)owner.SetPaused(TimeManager.PauseLayer.Main,false,this);
        owner=null;
    }
}
