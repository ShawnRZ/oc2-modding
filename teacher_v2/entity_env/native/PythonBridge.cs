using System;
using System.IO;
using System.Text;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
internal sealed class PythonBridge {
    public readonly string Dir=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"OC2EntityV2");
    public readonly string Session=Guid.NewGuid().ToString("N");
    public PythonBridge(){Directory.CreateDirectory(Dir);File.WriteAllText(Path.Combine(Dir,"session"),Session);}
    public JObject Poll(){
        string file=Path.Combine(Dir,Session+".req");
        if(!File.Exists(file))return null;
        try {return JObject.Parse(File.ReadAllText(file));} finally {File.Delete(file);}
    }
    public string PathFor(Guid id,string ext){return Path.Combine(Dir,Session+"-"+id.ToString("N")+ext);}
    public void Reply(Guid id,object data){
        string p=PathFor(id,".json");
        File.WriteAllText(p+".tmp",JsonConvert.SerializeObject(data),new UTF8Encoding(false));File.Move(p+".tmp",p);
    }
}
