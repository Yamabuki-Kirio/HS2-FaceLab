using System;
using System.Collections.Generic;
using AIChara;
using KKABMX.Core;
using UnityEngine;

public sealed partial class FaceLab {
    static readonly string[] Bones={"cf_J_ChinTip_s","cf_J_NoseBase_s","cf_J_MouthBase_tr","cf_J_Eye_s_L","cf_J_Eye_s_R","cf_J_FaceLow_s"};
    string Extras(ChaControl c,string[] args){
        var bc=c.GetComponent<BoneController>();
        if(!bc)throw new Exception("ABMX controller unavailable");
        var f=c.fileFace;
        var brow=f.eyebrowLayout;
        var values=new List<float>{brow.x,brow.y,brow.z,brow.w,f.eyebrowTilt};
        var mods=new List<BoneModifier>();
        foreach(string name in Bones){
            var m=bc.GetModifier(name,BoneLocation.BodyTop);
            mods.Add(m);
            values.Add(m==null?1f:m.CoordinateModifiers[0].ScaleModifier.x);
        }
        if(args.Length>1){
            float[] desired=Array.ConvertAll(args[1].Split(','),x=>float.Parse(x,Inv));
            if(desired.Length!=values.Count)throw new ArgumentException("extra length");
            for(int i=0;i<values.Count;i++){
                if(desired[i]==values[i])continue;
                if(i<5?!(desired[i]>=-1 && desired[i]<=2):!(desired[i]>=.6f && desired[i]<=1.4f))
                    throw new ArgumentException("extra range");
            }
            f.eyebrowLayout=new Vector4(desired[0],desired[1],desired[2],desired[3]);
            f.eyebrowTilt=desired[4];
            c.ChangeEyebrowLayout();
            c.ChangeEyebrowTilt();
            for(int i=0;i<Bones.Length;i++){
                if(desired[5+i]==values[5+i])continue;
                var m=mods[i]??bc.GetOrAddModifier(Bones[i],BoneLocation.BodyTop);
                var data=m.CoordinateModifiers[0];
                var scale=data.ScaleModifier;
                scale.x=desired[5+i];
                data.ScaleModifier=scale;
                bc.NeedsFullRefresh=true;
            }
            return Extras(c,new string[]{"extras"});
        }
        return string.Join(",",values.ConvertAll(x=>x.ToString("R",Inv)).ToArray());
    }
}
