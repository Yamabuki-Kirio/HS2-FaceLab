using BepInEx;
using KKAPI.Maker;
using AIChara;
using UnityEngine;
using System;
using System.IO;
using System.Text;
using System.Globalization;
using System.Reflection;

[BepInPlugin("local.hs2.facelab","HS2 FaceLab","0.6.0")]
[BepInProcess("HoneySelect2.exe")]
public sealed partial class FaceLab : BaseUnityPlugin {
    string root,previous;
    float next,beat;
    static readonly CultureInfo Inv=CultureInfo.InvariantCulture;
    string P(string name){return Path.Combine(root,name);}
    void Start() {
        root=Path.GetFullPath(Path.Combine(Paths.GameRootPath,@"..\HS2-FaceLab\workspace"));
        Directory.CreateDirectory(root);
        InitOverlayGlossFix();
        Logger.LogInfo("FaceLab ready");
    }
    void Write(string name,string data){
        string path=P(name);
        File.WriteAllText(path+".tmp",data);
        if(File.Exists(path))File.Delete(path);
        File.Move(path+".tmp",path);
    }
    string Values(ChaControl c){
        int n=c.fileFace.shapeValueFace.Length;
        string[] values=new string[n];
        for(int i=0;i<n;i++)values[i]=c.GetShapeFaceValue(i).ToString("R",Inv);
        return string.Join(",",values);
    }
    void Update() {
        float now=Time.realtimeSinceStartup;
        bool hasReq=!string.IsNullOrEmpty(root) && File.Exists(P("request.txt"));
        if(!hasReq && now<next)return;
        try {
            if(now>=beat){Write("heartbeat.txt","0.6.0");beat=now+1;}
            var c=MakerAPI.InsideAndLoaded?MakerAPI.GetCharacterControl():null;
            var t=c==null?FindObjectOfType<HS2.TitleScene>():null;
            string state=previous ?? "waiting for Maker";
            if(now>=next){
                next=now+.10f;
                state=UnityEngine.SceneManagement.SceneManager.GetActiveScene().name+"\n";
                state+=c!=null?"Maker ready "+c.fileFace.shapeValueFace.Length+"\n"+Values(c):
                    (t!=null && t.enabled?"title ready":"waiting for Maker");
                if(previous!=state){Write("probe.txt",state);previous=state;}
            }
            if(!hasReq)return;
            if((DateTime.UtcNow-File.GetLastWriteTimeUtc(P("request.txt"))).TotalSeconds>15){File.Delete(P("request.txt"));return;}
            string[] args=File.ReadAllText(P("request.txt")).Trim().Split(' ');
            File.Delete(P("request.txt"));
            try{
                string result;
                if(args[0]=="maker" && t!=null && t.enabled){
                    typeof(HS2.TitleScene).GetMethod("OnMakeFemale",BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance).Invoke(t,null);
                    result="entering";
                }else if(c!=null)result=Run(c,args);
                else throw new InvalidOperationException(state);
                Write("reply.txt","ok "+result);
            }catch(Exception e){Write("reply.txt","error "+e);Logger.LogError(e);}
        }catch(Exception e){Logger.LogError(e);next=Time.realtimeSinceStartup+5;}
    }
    Action restore;
    bool customEyesState = false;
    static readonly MethodInfo FbsLateUpdate = typeof(FaceBlendShape).GetMethod("OnLateUpdate", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
    void Unlock(){customEyesState=false;if(restore!=null){var f=restore;restore=null;f();}var c=MakerAPI.InsideAndLoaded?MakerAPI.GetCharacterControl():null;if(c!=null)RestoreClothes(c);}
    void ForceEyesOpen(ChaControl c, bool flush = true){
        c.ChangeEyesPtn(0,false);
        c.ChangeEyesBlinkFlag(false);
        c.ChangeEyesOpenMax(1f);
        if(c.fbsCtrl!=null && c.fbsCtrl.BlinkCtrl!=null){
            c.fbsCtrl.BlinkCtrl.SetForceOpen();
            c.fbsCtrl.BlinkCtrl.SetFixedFlags(1);
            c.fbsCtrl.BlinkCtrl.CalcBlink();
        }
        if(c.eyesCtrl!=null){
            c.eyesCtrl.SetOpenRateForce(1f);
            c.eyesCtrl.CalcBlend(1f);
        }
        if(flush && c.fbsCtrl!=null && FbsLateUpdate!=null){
            FbsLateUpdate.Invoke(c.fbsCtrl, null);
        }
    }
    void LateUpdate(){
        if(restore!=null && !customEyesState){
            var c=MakerAPI.InsideAndLoaded?MakerAPI.GetCharacterControl():null;
            if(c!=null)ForceEyesOpen(c, false);
        }
    }
    string EyesState(ChaControl c,string[] args){
        if(args.Length>1 && args[1]=="reset"){
            customEyesState=false;
            c.ChangeLookEyesTarget(9,null,0f,0f,1f,2f);
            ForceEyesOpen(c);
            return "reset";
        }
        customEyesState=true;
        float openRate=args.Length>1?Mathf.Clamp01(float.Parse(args[1],Inv)):1f;
        float yaw=args.Length>2?float.Parse(args[2],Inv):0f;
        c.ChangeEyesPtn(0,false);
        c.ChangeEyesBlinkFlag(false);
        c.ChangeEyesOpenMax(openRate);
        if(c.fbsCtrl!=null && c.fbsCtrl.BlinkCtrl!=null)c.fbsCtrl.BlinkCtrl.SetFixedFlags(1);
        if(c.eyesCtrl!=null){
            c.eyesCtrl.SetOpenRateForce(openRate);
            c.eyesCtrl.CalcBlend(openRate);
        }
        if(Mathf.Abs(yaw)<1f){
            c.ChangeLookEyesTarget(9,null,0f,0f,1f,2f);
        }else if(yaw>0f){
            c.ChangeLookEyesTarget(3,null,Mathf.Clamp(Mathf.Abs(yaw)/45f,0.1f,1f),90f,1f,2f);
        }else{
            c.ChangeLookEyesTarget(7,null,Mathf.Clamp(Mathf.Abs(yaw)/45f,0.1f,1f),270f,1f,2f);
        }
        return "open="+openRate.ToString("F2",Inv)+" yaw="+yaw.ToString("F1",Inv);
    }
    void OnDestroy(){UnpatchOverlayGlossFix();Unlock();}
    string Run(ChaControl c,string[] args){
        switch(args[0]){
            case "extras":return Extras(c,args);
            case "faceabmx":return FaceAbmx(c,args);
            case "catalog":return Catalog(c,args);
            case "appearread":return AppearRead(c);
            case "appearset":return AppearSet(c,args);
            case "faceuv":return FaceUv(c,args);
            case "faceoverlay":return FaceOverlay(c,args);
            case "overlaytpl":return OverlayDump(c,args);
            case "matinspect":return MatInspect(c);
            case "headscale":return HeadScale(c,args);
            case "faceshift":return FaceShift(c,args);
            case "hairtree":return HairTree(c,args);
            case "bonemod":return BoneMod(c,args);
            case "eyesstate":return EyesState(c,args);
            case "bodyread":return BodyValues(c);
            case "bodyapply":return BodyApply(c,args);
            case "bodyabmx":return BodyAbmx(c,args);
            case "bodyclothes":return BodyClothes(c,args);
            case "bodymeasure":return BodyMeasure(c);
            case "bodycapture":return BodyCapture(c,args);
            case "apply":
                var vs=args[1].Split(',');
                if(vs.Length!=c.fileFace.shapeValueFace.Length)throw new Exception("length");
                float[] data=Array.ConvertAll(vs,x=>float.Parse(x,Inv));
                for(int j=0;j<data.Length;j++)
                    if(!(data[j]>=-1 && data[j]<=2) && data[j]!=c.GetShapeFaceValue(j))throw new ArgumentOutOfRangeException();
                for(int j=0;j<data.Length;j++)
                    if(data[j]!=c.GetShapeFaceValue(j)&&!c.SetShapeFaceValue(j,data[j]))throw new Exception("shape "+j);
                c.UpdateShapeFace();
                return Values(c);
            case "pose":
                var anim=c.animBody;
                if(args[1]=="lock"){
                    customEyesState=false;
                    if(restore==null){
                        float speed=anim.speed, mouth=c.GetMouthOpenMax(),eyes=c.GetEyesOpenMax();
                        int look=c.GetLookEyesPtn(), neck=c.GetLookNeckPtn(), ep=c.GetEyesPtn(), mp=c.GetMouthPtn();
                        bool blink=c.GetEyesBlinkFlag();
                        restore=delegate{
                            if(anim)anim.speed=speed;
                            if(!c)return;
                            c.ChangeLookEyesPtn(look);c.ChangeLookNeckPtn(neck,0);
                            c.ChangeEyesPtn(ep,false);c.ChangeMouthPtn(mp,false);
                            c.ChangeEyesOpenMax(eyes);c.ChangeMouthOpenMax(mouth);c.ChangeEyesBlinkFlag(blink);
                        };
                    }
                    anim.speed=0;
                    anim.Play(anim.GetCurrentAnimatorStateInfo(0).fullPathHash,0,0f);
                    c.ChangeLookEyesPtn(0);c.ChangeLookNeckPtn(0,0);
                    c.ChangeMouthPtn(0,false);c.ChangeMouthOpenMax(0);
                    ForceEyesOpen(c);
                }else Unlock();
                return "speed="+anim.speed;
            case "capture":return Capture(c,args);
            case "load":Unlock();return Card(c,args);case "save":return Card(c,args);
            case "blink":c.ChangeEyesBlinkFlag(args[1]=="1");return c.GetEyesBlinkFlag().ToString();
            case "read":return Values(c);
            case "info":
                var sb=new StringBuilder(); sb.AppendLine("blink="+c.GetEyesBlinkFlag()+" eyes="+c.GetLookEyesPtn()+" neck="+c.GetLookNeckPtn());
                foreach(var cam in Camera.allCameras)
                    sb.AppendLine(cam.name+" "+cam.transform.position.ToString("F4")+" "+cam.transform.forward.ToString("F4")+" fov="+cam.fieldOfView+" mask="+cam.cullingMask);
                foreach(var tr in c.objHeadBone.GetComponentsInChildren<Transform>())
                    if(tr.name.StartsWith("cf_J")||tr==c.objHead.transform)
                        sb.AppendLine(tr.name+" "+tr.position.ToString("F4")+" "+tr.forward.ToString("F4"));
                return sb.ToString();
            case "set":
                int index=int.Parse(args[1],Inv);
                float value=float.Parse(args[2],Inv);
                if(index<0||index>=c.fileFace.shapeValueFace.Length||!(value>=-1&&value<=2))throw new ArgumentOutOfRangeException();
                if(!c.SetShapeFaceValue(index,value))throw new Exception("slider rejected");
                c.UpdateShapeFace();
                return Values(c);
            default:throw new ArgumentException("unknown command");
        }
    }
}



