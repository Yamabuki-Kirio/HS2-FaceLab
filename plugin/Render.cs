using AIChara;
using UnityEngine;
using System;
using System.IO;
using System.Text.RegularExpressions;
public sealed partial class FaceLab {
    string Output(string name){
        if(!Regex.IsMatch(name,@"^[a-zA-Z0-9_-]{1,64}$"))throw new ArgumentException("name");
        return P(name+".png");
    }
    string Capture(ChaControl c,string[] a){
        string path=Output(a[1]);
        var main=Camera.main;
        if(!main)throw new Exception("no main camera");
        var go=new GameObject("FaceLab camera");
        var rt=RenderTexture.GetTemporary(512,512,24);
        var old=RenderTexture.active;
        Texture2D tex=null;
        try{
            var cam=go.AddComponent<Camera>();
            cam.CopyFrom(main);
            cam.enabled=false;
            cam.targetTexture=rt;
            cam.aspect=1;
            cam.rect=new Rect(0,0,1,1);
            cam.fieldOfView=float.Parse(a[5],Inv);
            cam.nearClipPlane=.01f;
            cam.orthographic=false;
            cam.ResetProjectionMatrix();
            cam.clearFlags=CameraClearFlags.SolidColor;
            cam.backgroundColor=new Color(.4f,.4f,.4f);
            var head=c.objHead.transform;
            Vector3 point=head.position+head.rotation*new Vector3(float.Parse(a[2],Inv),float.Parse(a[3],Inv),float.Parse(a[4],Inv));
            float dist=float.Parse(a[6],Inv);
            float yaw=a.Length>7?float.Parse(a[7],Inv):0f;
            float pitch=a.Length>8?float.Parse(a[8],Inv):0f;
            Quaternion orbit=Quaternion.Euler(pitch,yaw,0f);
            go.transform.position=point+head.rotation*(orbit*new Vector3(0,0,dist));
            go.transform.LookAt(point,head.up);
            if(restore!=null && !customEyesState)ForceEyesOpen(c);
            cam.Render();
            RenderTexture.active=rt;
            tex=new Texture2D(512,512,TextureFormat.RGB24,false);
            tex.ReadPixels(new Rect(0,0,512,512),0,0);
            tex.Apply();
            File.WriteAllBytes(path,tex.EncodeToPNG());
            return point.ToString("F4");
        }finally{
            RenderTexture.active=old;
            if(tex)Destroy(tex);
            Destroy(go);
            RenderTexture.ReleaseTemporary(rt);
        }
    }
    string Card(ChaControl c,string[] a){
        string file=Output(a[1]);
        if(a[0]=="load"){
            customEyesState=false;
            var check=new ChaFileControl();
            if(!check.LoadCharaFile(file,1)||check.parameter.sex!=1)throw new Exception("invalid female card");
            c.chaFile.LoadFileLimited(file,1,true,true,true,true,true); // returns false even after success
            for(int i=0;i<59;i++) if(c.fileFace.shapeValueFace[i]!=check.custom.face.shapeValueFace[i])throw new Exception("template mismatch");
            c.ChangeNowCoordinate(false,true);
            if(!c.Reload())throw new Exception("reload failed");
            var maker=FindObjectOfType<CharaCustom.CustomBase>();
            if(maker)maker.updateCustomUI=true;
            return Values(c);
        }
        RestoreClothes(c);
        byte[] original=c.chaFile.pngData;
        try{
            c.chaFile.pngData=File.ReadAllBytes(Output(a[2]));
            using(var stream=new FileStream(file,FileMode.CreateNew,FileAccess.Write)){
                if(!c.chaFile.SaveCharaFile(stream,true))throw new Exception("save failed");
            }
            return Values(c);
        }finally{c.chaFile.pngData=original;}
    }
}



