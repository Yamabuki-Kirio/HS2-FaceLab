using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using AIChara;
using KKABMX.Core;
using UnityEngine;

public sealed partial class FaceLab {
    static readonly string[] FdeBones = new string[] {
        "cf_J_FaceLow_s", "cf_J_FaceUp_ty", "cf_J_FaceUp_tz",
        "cf_J_Chin_rs", "cf_J_ChinLow", "cf_J_ChinTip_s",
        "cf_J_CheekUp_L", "cf_J_CheekUp_R", "cf_J_CheekLow_L", "cf_J_CheekLow_R",
        "cf_J_Eye_s_L", "cf_J_Eye_s_R",
        "cf_J_Eye01_s_L", "cf_J_Eye01_s_R", "cf_J_Eye02_s_L", "cf_J_Eye02_s_R",
        "cf_J_Eye03_s_L", "cf_J_Eye03_s_R", "cf_J_Eye04_s_L", "cf_J_Eye04_s_R",
        "cf_J_NoseBase_trs", "cf_J_NoseBase_s", "cf_J_Nose_tip", "cf_J_NoseBridge_t",
        "cf_J_MouthBase_tr", "cf_J_MouthMove", "cf_J_Mouth_L", "cf_J_Mouth_R",
        "cf_J_Mouthup", "cf_J_MouthLow",
    };

    static string SafeFile(string name, string ext) {
        if (!Regex.IsMatch(name, @"^[a-zA-Z0-9_-]{1,64}$")) throw new ArgumentException("bad name: " + name);
        return name + ext;
    }

    static string FmtColor(Color c) {
        return string.Format(Inv, "{0:R},{1:R},{2:R},{3:R}", c.r, c.g, c.b, c.a);
    }

    static Color ParseColor(string s) {
        var p = s.Split(',');
        return new Color(float.Parse(p[0], Inv), float.Parse(p[1], Inv), float.Parse(p[2], Inv), p.Length > 3 ? float.Parse(p[3], Inv) : 1f);
    }

    static string FmtVec4(Vector4 v) {
        return string.Format(Inv, "{0:R},{1:R},{2:R},{3:R}", v.x, v.y, v.z, v.w);
    }

    static Vector4 ParseVec4(string s) {
        var p = s.Split(',');
        return new Vector4(float.Parse(p[0], Inv), float.Parse(p[1], Inv), float.Parse(p[2], Inv), float.Parse(p[3], Inv));
    }

    static string FmtVec3(Vector3 v) {
        return string.Format(Inv, "{0:R},{1:R},{2:R}", v.x, v.y, v.z);
    }

    static Vector3 ParseVec3(string s) {
        var p = s.Split(',');
        return new Vector3(float.Parse(p[0], Inv), float.Parse(p[1], Inv), float.Parse(p[2], Inv));
    }

    string HeadScale(ChaControl c, string[] args) {
        var bc = c.GetComponent<BoneController>();
        if (!bc) throw new Exception("ABMX controller unavailable");
        if (args.Length > 1) {
            if (args[1] == "reset") {
                var mr = bc.GetModifier("cf_J_Head", BoneLocation.BodyTop);
                if (mr != null) {
                    mr.CoordinateModifiers[0].ScaleModifier = Vector3.one;
                    bc.NeedsFullRefresh = true;
                }
            } else {
                Vector3 v = ParseVec3(args[1]);
                v.x = Mathf.Clamp(v.x, 0.82f, 1.18f);
                v.y = Mathf.Clamp(v.y, 0.82f, 1.18f);
                v.z = Mathf.Clamp(v.z, 0.82f, 1.18f);
                var m = bc.GetOrAddModifier("cf_J_Head", BoneLocation.BodyTop);
                m.CoordinateModifiers[0].ScaleModifier = v;
                bc.NeedsFullRefresh = true;
            }
        }
        var cur = bc.GetModifier("cf_J_Head", BoneLocation.BodyTop);
        Vector3 s = cur != null ? cur.CoordinateModifiers[0].ScaleModifier : Vector3.one;
        return FmtVec3(s);
    }

    string FaceShift(ChaControl c, string[] args) {
        var bc = c.GetComponent<BoneController>();
        if (!bc) throw new Exception("ABMX controller unavailable");
        if (args.Length > 1) {
            if (args[1] == "reset") {
                var mr = bc.GetModifier("cf_J_FaceBase", BoneLocation.BodyTop);
                if (mr != null) {
                    var p = mr.CoordinateModifiers[0].PositionModifier;
                    mr.CoordinateModifiers[0].PositionModifier = new Vector3(p.x, 0f, p.z);
                    bc.NeedsFullRefresh = true;
                }
            } else {
                float dy = Mathf.Clamp(float.Parse(args[1], Inv), -0.06f, 0.08f);
                var m = bc.GetOrAddModifier("cf_J_FaceBase", BoneLocation.BodyTop);
                var p = m.CoordinateModifiers[0].PositionModifier;
                m.CoordinateModifiers[0].PositionModifier = new Vector3(p.x, dy, p.z);
                bc.NeedsFullRefresh = true;
            }
        }
        var cur = bc.GetModifier("cf_J_FaceBase", BoneLocation.BodyTop);
        float y = cur != null ? cur.CoordinateModifiers[0].PositionModifier.y : 0f;
        return y.ToString("R", Inv);
    }

    static void WalkHairNode(Transform tr, BoneController bc, StringBuilder sb, int depth, ref int count, int maxNodes) {
        if (tr == null || count >= maxNodes) return;
        count++;
        string indent = new string(' ', depth * 2);
        var smr = tr.GetComponent<SkinnedMeshRenderer>();
        var mf = tr.GetComponent<MeshFilter>();
        string tags = "";
        if (smr != null) tags += " [SMR:" + (smr.sharedMesh != null ? smr.sharedMesh.vertexCount.ToString() : "null") + ",read=" + (smr.sharedMesh != null && smr.sharedMesh.isReadable) + "]";
        if (mf != null) tags += " [MF]";
        BoneLocation floc = BoneLocation.Unknown;
        bool inAbmx = false;
        if (bc != null && bc.BoneSearcher != null) {
            try { inAbmx = bc.BoneSearcher.FindBone(tr.name, ref floc) != null; } catch { inAbmx = false; }
        }
        sb.AppendLine(string.Format(
            Inv,
            "{0}- {1} | lpos=({2:F4},{3:F4},{4:F4}) | lrot=({5:F1},{6:F1},{7:F1}) | lscl=({8:F3},{9:F3},{10:F3}) | wpos=({11:F4},{12:F4},{13:F4}) | abmx={14}{15}",
            indent, tr.name,
            tr.localPosition.x, tr.localPosition.y, tr.localPosition.z,
            tr.localEulerAngles.x, tr.localEulerAngles.y, tr.localEulerAngles.z,
            tr.localScale.x, tr.localScale.y, tr.localScale.z,
            tr.position.x, tr.position.y, tr.position.z,
            inAbmx ? "Y" : "N", tags
        ));
        for (int ci = 0; ci < tr.childCount && count < maxNodes; ci++) {
            WalkHairNode(tr.GetChild(ci), bc, sb, depth + 1, ref count, maxNodes);
        }
    }

    string HairTree(ChaControl c, string[] args) {
        var bc = c.GetComponent<BoneController>();
        if (bc != null && bc.BoneSearcher != null) bc.BoneSearcher.ClearCache(false);
        var sb = new StringBuilder();
        string[] partNames = new string[] { "Back", "Front", "Side", "Option" };
        if (c.fileHair != null && c.fileHair.parts != null) {
            sb.Append("HairPartIDs: ");
            for (int i = 0; i < c.fileHair.parts.Length; i++) {
                sb.Append(string.Format(Inv, "[{0}]={1} ", i, c.fileHair.parts[i].id));
            }
            sb.AppendLine();
        }
        if (c.objHair != null && c.objHair.Length > 1 && c.objHair[1] != null) {
            sb.Append("FrontParentChain: ");
            var p = c.objHair[1].transform.parent;
            int hop = 0;
            while (p != null && hop < 12) {
                sb.Append(p.name + " <- ");
                if (p == c.transform || (c.objBodyBone != null && p == c.objBodyBone.transform)) break;
                p = p.parent;
                hop++;
            }
            sb.AppendLine();
        }
        if (c.objHair != null) {
            for (int i = 0; i < Math.Min(3, c.objHair.Length); i++) {
                var go = c.objHair[i];
                sb.AppendLine(string.Format(Inv, "=== objHair[{0}] ({1}) ===", i, i < partNames.Length ? partNames[i] : "?"));
                if (go == null) { sb.AppendLine("  <null>"); continue; }
                int cnt = 0;
                WalkHairNode(go.transform, bc, sb, 1, ref cnt, 160);
                var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
                foreach (var smr in smrs) {
                    var rb = smr.rootBone;
                    sb.AppendLine(string.Format(
                        Inv,
                        "  SMR {0}: rootBone={1} boundsCenter=({2:F4},{3:F4},{4:F4}) boundsSize=({5:F4},{6:F4},{7:F4}) bones={8}",
                        smr.name, rb != null ? rb.name : "null",
                        smr.bounds.center.x, smr.bounds.center.y, smr.bounds.center.z,
                        smr.bounds.size.x, smr.bounds.size.y, smr.bounds.size.z,
                        smr.bones != null ? smr.bones.Length : 0
                    ));
                    if (smr.bones != null) {
                        var mesh = smr.sharedMesh;
                        int nBones = smr.bones.Length;
                        int[] vCounts = new int[nBones];
                        float[] minY = new float[nBones];
                        float[] maxY = new float[nBones];
                        for (int bi = 0; bi < nBones; bi++) { minY[bi] = 999f; maxY[bi] = -999f; }
                        if (mesh != null && mesh.isReadable) {
                            var verts = mesh.vertices;
                            var bws = mesh.boneWeights;
                            if (verts != null && bws != null && verts.Length == bws.Length) {
                                for (int vi = 0; vi < verts.Length; vi++) {
                                    var bw = bws[vi];
                                    float vy = verts[vi].y;
                                    int[] idxs = new int[] { bw.boneIndex0, bw.boneIndex1, bw.boneIndex2, bw.boneIndex3 };
                                    float[] wts = new float[] { bw.weight0, bw.weight1, bw.weight2, bw.weight3 };
                                    for (int k = 0; k < 4; k++) {
                                        if (wts[k] > 0.05f && idxs[k] >= 0 && idxs[k] < nBones) {
                                            int bidx = idxs[k];
                                            vCounts[bidx]++;
                                            if (vy < minY[bidx]) minY[bidx] = vy;
                                            if (vy > maxY[bidx]) maxY[bidx] = vy;
                                        }
                                    }
                                }
                            }
                        }
                        for (int bi = 0; bi < nBones; bi++) {
                            var btr = smr.bones[bi];
                            string bname = btr != null ? btr.name : "null";
                            string bpar = (btr != null && btr.parent != null) ? btr.parent.name : "null";
                            string yinfo = vCounts[bi] > 0 ? string.Format(Inv, " verts={0} y=[{1:F4},{2:F4}]", vCounts[bi], minY[bi], maxY[bi]) : " verts=0";
                            sb.AppendLine(string.Format(Inv, "    bone[{0}]: {1} (parent={2}){3}", bi, bname, bpar, yinfo));
                        }
                    }
                }
            }
        }
        string outPath = P("hairtree.txt");
        File.WriteAllText(outPath, sb.ToString(), Encoding.UTF8);
        return "hairtree.txt";
    }

    string BoneMod(ChaControl c, string[] args) {
        var bc = c.GetComponent<BoneController>();
        if (!bc) throw new Exception("ABMX controller unavailable");
        if (args.Length < 2) throw new ArgumentException("bonemod <list|get|reset|set>");
        string sub = args[1];
        if (sub == "list") {
            var parts = new List<string>();
            foreach (var m in bc.GetAllModifiers(BoneLocation.BodyTop)) {
                if (m == null || m.IsEmpty()) continue;
                var d = m.CoordinateModifiers[0];
                parts.Add(string.Format(
                    Inv,
                    "{0}:pos=({1:R},{2:R},{3:R})|scl=({4:R},{5:R},{6:R})|rot=({7:R},{8:R},{9:R})|len={10:R}|hasTr={11}",
                    m.BoneName,
                    d.PositionModifier.x, d.PositionModifier.y, d.PositionModifier.z,
                    d.ScaleModifier.x, d.ScaleModifier.y, d.ScaleModifier.z,
                    d.RotationModifier.x, d.RotationModifier.y, d.RotationModifier.z,
                    d.LengthModifier, m.BoneTransform != null
                ));
            }
            return string.Join(";", parts.ToArray());
        }
        if (args.Length < 3) throw new ArgumentException("missing boneName");
        string boneName = args[2];
        if (sub == "get") {
            var m = bc.GetModifier(boneName, BoneLocation.BodyTop);
            if (m == null) return "none";
            var d = m.CoordinateModifiers[0];
            return string.Format(
                Inv,
                "{0}:pos=({1:R},{2:R},{3:R})|scl=({4:R},{5:R},{6:R})|rot=({7:R},{8:R},{9:R})|len={10:R}|hasTr={11}",
                boneName,
                d.PositionModifier.x, d.PositionModifier.y, d.PositionModifier.z,
                d.ScaleModifier.x, d.ScaleModifier.y, d.ScaleModifier.z,
                d.RotationModifier.x, d.RotationModifier.y, d.RotationModifier.z,
                d.LengthModifier, m.BoneTransform != null
            );
        }
        if (sub == "reset") {
            var m = bc.GetModifier(boneName, BoneLocation.BodyTop);
            if (m != null) {
                var d = m.CoordinateModifiers[0];
                d.ScaleModifier = Vector3.one;
                d.LengthModifier = 1f;
                d.PositionModifier = Vector3.zero;
                d.RotationModifier = Vector3.zero;
                bc.NeedsFullRefresh = true;
            }
            return "reset " + boneName;
        }
        if (sub == "set") {
            if (args.Length < 6) throw new ArgumentException("bonemod set <bone> <px,py,pz> <sx,sy,sz> <rx,ry,rz> [len]");
            if (bc.BoneSearcher != null) bc.BoneSearcher.ClearCache(false);
            Vector3 pos = ParseVec3(args[3]);
            pos = new Vector3(Mathf.Clamp(pos.x, -0.25f, 0.25f), Mathf.Clamp(pos.y, -0.25f, 0.25f), Mathf.Clamp(pos.z, -0.25f, 0.25f));
            Vector3 scl = ParseVec3(args[4]);
            scl = new Vector3(Mathf.Clamp(scl.x, 0.5f, 1.8f), Mathf.Clamp(scl.y, 0.5f, 1.8f), Mathf.Clamp(scl.z, 0.5f, 1.8f));
            Vector3 rot = ParseVec3(args[5]);
            rot = new Vector3(Mathf.Clamp(rot.x, -45f, 45f), Mathf.Clamp(rot.y, -45f, 45f), Mathf.Clamp(rot.z, -45f, 45f));
            float len = args.Length > 6 ? Mathf.Clamp(float.Parse(args[6], Inv), 0.5f, 1.8f) : 1f;
            var m = bc.GetOrAddModifier(boneName, BoneLocation.BodyTop);
            var d = m.CoordinateModifiers[0];
            d.PositionModifier = pos;
            d.ScaleModifier = scl;
            d.RotationModifier = rot;
            d.LengthModifier = len;
            bc.NeedsFullRefresh = true;
            BoneLocation bloc = BoneLocation.Unknown;
            bool found = bc.BoneSearcher != null && bc.BoneSearcher.FindBone(boneName, ref bloc) != null;
            return string.Format(Inv, "{0}|hasTr={1}|found={2}|pos={3}|scl={4}|rot={5}|len={6:R}", boneName, m.BoneTransform != null, found, FmtVec3(pos), FmtVec3(scl), FmtVec3(rot), len);
        }
        throw new ArgumentException("unknown bonemod subcommand: " + sub);
    }

    string FaceAbmx(ChaControl c, string[] args) {
        var bc = c.GetComponent<BoneController>();
        if (!bc) throw new Exception("ABMX controller unavailable");
        if (args.Length > 1) {
            if (args[1] == "reset") {
                foreach (string name in FdeBones) {
                    var m = bc.GetModifier(name, BoneLocation.BodyTop);
                    if (m == null) continue;
                    var d = m.CoordinateModifiers[0];
                    d.ScaleModifier = Vector3.one;
                    d.LengthModifier = 1f;
                    d.PositionModifier = Vector3.zero;
                    d.RotationModifier = Vector3.zero;
                    bc.NeedsFullRefresh = true;
                }
            } else {
                string path = P(SafeFile(args[1], ".txt"));
                foreach (string raw in File.ReadAllLines(path, Encoding.UTF8)) {
                    string line = raw.Trim();
                    if (line.Length == 0) continue;
                    int sp = line.IndexOf(' ');
                    if (sp <= 0) continue;
                    string bname = line.Substring(0, sp);
                    string[] vs = line.Substring(sp + 1).Split(',');
                    if (vs.Length != 10) throw new ArgumentException("bone vals " + bname);
                    float[] f = Array.ConvertAll(vs, x => float.Parse(x, Inv));
                    bool isDef = f[0] == 1f && f[1] == 1f && f[2] == 1f && f[3] == 1f &&
                                 f[4] == 0f && f[5] == 0f && f[6] == 0f && f[7] == 0f && f[8] == 0f && f[9] == 0f;
                    var m = bc.GetModifier(bname, BoneLocation.BodyTop);
                    if (m == null && isDef) continue;
                    if (m == null) m = bc.GetOrAddModifier(bname, BoneLocation.BodyTop);
                    var d = m.CoordinateModifiers[0];
                    d.ScaleModifier = new Vector3(f[0], f[1], f[2]);
                    d.LengthModifier = f[3];
                    d.PositionModifier = new Vector3(f[4], f[5], f[6]);
                    d.RotationModifier = new Vector3(f[7], f[8], f[9]);
                    bc.NeedsFullRefresh = true;
                }
            }
        }
        var sb = new StringBuilder();
        foreach (string name in FdeBones) {
            var m = bc.GetModifier(name, BoneLocation.BodyTop);
            if (m == null) {
                sb.AppendLine(name + " 1,1,1,1,0,0,0,0,0,0");
            } else {
                var d = m.CoordinateModifiers[0];
                sb.AppendLine(string.Format(
                    Inv,
                    "{0} {1:R},{2:R},{3:R},{4:R},{5:R},{6:R},{7:R},{8:R},{9:R},{10:R}",
                    name,
                    d.ScaleModifier.x, d.ScaleModifier.y, d.ScaleModifier.z,
                    d.LengthModifier,
                    d.PositionModifier.x, d.PositionModifier.y, d.PositionModifier.z,
                    d.RotationModifier.x, d.RotationModifier.y, d.RotationModifier.z
                ));
            }
        }
        Write("faceabmx_out.txt", sb.ToString());
        return "faceabmx_out.txt";
    }

    string Catalog(ChaControl c, string[] args) {
        int catNo = int.Parse(args[1], Inv);
        var dict = c.lstCtrl.GetCategoryInfo((ChaListDefine.CategoryNo)catNo);
        var sb = new StringBuilder();
        if (dict != null) {
            foreach (var kv in dict) {
                sb.AppendLine(kv.Key.ToString(Inv) + "\t" + (kv.Value != null ? kv.Value.Name : ""));
            }
        }
        string fname = "catalog_" + catNo.ToString(Inv) + ".txt";
        Write(fname, sb.ToString());
        return fname;
    }

    string AppearRead(ChaControl c) {
        var f = c.fileFace;
        var b = c.fileBody;
        var m = f.makeup;
        var p0 = f.pupil[0];
        var hp = c.fileHair.parts;
        var sb = new StringBuilder();
        sb.AppendLine("headId=" + f.headId.ToString(Inv));
        sb.AppendLine("skinId=" + f.skinId.ToString(Inv));
        sb.AppendLine("detailId=" + f.detailId.ToString(Inv));
        sb.AppendLine("detailPower=" + f.detailPower.ToString("R", Inv));
        sb.AppendLine("skinColor=" + FmtColor(b.skinColor));
        sb.AppendLine("eyebrowId=" + f.eyebrowId.ToString(Inv));
        sb.AppendLine("eyebrowColor=" + FmtColor(f.eyebrowColor));
        sb.AppendLine("eyebrowLayout=" + FmtVec4(f.eyebrowLayout));
        sb.AppendLine("eyebrowTilt=" + f.eyebrowTilt.ToString("R", Inv));
        sb.AppendLine("eyelashesId=" + f.eyelashesId.ToString(Inv));
        sb.AppendLine("eyelashesColor=" + FmtColor(f.eyelashesColor));
        sb.AppendLine("pupilId=" + p0.pupilId.ToString(Inv));
        sb.AppendLine("pupilColor=" + FmtColor(p0.pupilColor));
        sb.AppendLine("pupilW=" + p0.pupilW.ToString("R", Inv));
        sb.AppendLine("pupilH=" + p0.pupilH.ToString("R", Inv));
        sb.AppendLine("pupilY=" + f.pupilY.ToString("R", Inv));
        sb.AppendLine("pupilEmission=" + p0.pupilEmission.ToString("R", Inv));
        sb.AppendLine("whiteColor=" + FmtColor(p0.whiteColor));
        sb.AppendLine("blackId=" + p0.blackId.ToString(Inv));
        sb.AppendLine("blackColor=" + FmtColor(p0.blackColor));
        sb.AppendLine("blackW=" + p0.blackW.ToString("R", Inv));
        sb.AppendLine("blackH=" + p0.blackH.ToString("R", Inv));
        sb.AppendLine("whiteShadowScale=" + f.whiteShadowScale.ToString("R", Inv));
        sb.AppendLine("hlId=" + f.hlId.ToString(Inv));
        sb.AppendLine("hlColor=" + FmtColor(f.hlColor));
        sb.AppendLine("hlLayout=" + FmtVec4(f.hlLayout));
        sb.AppendLine("hlTilt=" + f.hlTilt.ToString("R", Inv));
        sb.AppendLine("moleId=" + f.moleId.ToString(Inv));
        sb.AppendLine("moleColor=" + FmtColor(f.moleColor));
        sb.AppendLine("moleLayout=" + FmtVec4(f.moleLayout));
        sb.AppendLine("eyeshadowId=" + m.eyeshadowId.ToString(Inv));
        sb.AppendLine("eyeshadowColor=" + FmtColor(m.eyeshadowColor));
        sb.AppendLine("eyeshadowGloss=" + m.eyeshadowGloss.ToString("R", Inv));
        sb.AppendLine("cheekId=" + m.cheekId.ToString(Inv));
        sb.AppendLine("cheekColor=" + FmtColor(m.cheekColor));
        sb.AppendLine("cheekGloss=" + m.cheekGloss.ToString("R", Inv));
        sb.AppendLine("lipId=" + m.lipId.ToString(Inv));
        sb.AppendLine("lipColor=" + FmtColor(m.lipColor));
        sb.AppendLine("lipGloss=" + m.lipGloss.ToString("R", Inv));
        sb.AppendLine("hairBackId=" + hp[0].id.ToString(Inv));
        sb.AppendLine("hairFrontId=" + hp[1].id.ToString(Inv));
        sb.AppendLine("hairSideId=" + hp[2].id.ToString(Inv));
        sb.AppendLine("hairColor=" + FmtColor(hp[0].baseColor));
        sb.AppendLine("hairSmoothness=" + hp[0].smoothness.ToString("R", Inv));
        sb.AppendLine("hairMetallic=" + hp[0].metallic.ToString("R", Inv));
        sb.AppendLine("hairSpecular=" + FmtColor(hp[0].specular));
        ChaFileHair.PartsInfo.BundleInfo bi;
        if (hp.Length > 1 && hp[1].dictBundle != null) {
            sb.AppendLine("hairFrontBundles=" + hp[1].dictBundle.Count.ToString(Inv));
            if (hp[1].dictBundle.TryGetValue(0, out bi)) {
                sb.AppendLine("hairFrontPos=" + FmtVec3(bi.moveRate));
                sb.AppendLine("hairFrontRot=" + FmtVec3(bi.rotRate));
            }
        }
        if (hp.Length > 2 && hp[2].dictBundle != null && hp[2].dictBundle.TryGetValue(0, out bi)) {
            sb.AppendLine("hairSidePos=" + FmtVec3(bi.moveRate));
            sb.AppendLine("hairSideRot=" + FmtVec3(bi.rotRate));
        }
        sb.AppendLine("skinGloss=" + b.skinGlossPower.ToString("R", Inv));
        sb.AppendLine("skinMetallic=" + b.skinMetallicPower.ToString("R", Inv));
        Write("appear_out.txt", sb.ToString());
        return "appear_out.txt";
    }

    string AppearSet(ChaControl c, string[] args) {
        string path = P(SafeFile(args[1], ".txt"));
        var kv = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string raw in File.ReadAllLines(path, Encoding.UTF8)) {
            string line = raw.Trim();
            if (line.Length == 0) continue;
            int eq = line.IndexOf('=');
            if (eq <= 0) continue;
            kv[line.Substring(0, eq).Trim()] = line.Substring(eq + 1).Trim();
        }
        var f = c.fileFace;
        var b = c.fileBody;
        var m = f.makeup;
        bool texBase = false, texShadow = false, texCheek = false, texLip = false, texMole = false;
        bool colBase = false, colShadow = false, colCheek = false, colLip = false, colMole = false;
        bool glossShadow = false, glossCheek = false, glossLip = false;
        bool layMole = false;
        bool bodySkinCol = false;

        string val;
        if (kv.TryGetValue("skinId", out val)) { int v = int.Parse(val, Inv); if (f.skinId != v) { f.skinId = v; texBase = true; } }
        if (kv.TryGetValue("detailId", out val)) { int v = int.Parse(val, Inv); if (f.detailId != v) { f.detailId = v; c.ChangeFaceDetailKind(); } }
        if (kv.TryGetValue("detailPower", out val)) { f.detailPower = float.Parse(val, Inv); c.ChangeFaceDetailPower(); }
        if (kv.TryGetValue("skinColor", out val)) { b.skinColor = ParseColor(val); colBase = true; bodySkinCol = true; }

        if (kv.TryGetValue("eyebrowId", out val)) { int v = int.Parse(val, Inv); if (f.eyebrowId != v) { f.eyebrowId = v; c.ChangeEyebrowKind(); } }
        if (kv.TryGetValue("eyebrowColor", out val)) { f.eyebrowColor = ParseColor(val); c.ChangeEyebrowColor(); }
        if (kv.TryGetValue("eyebrowLayout", out val)) { f.eyebrowLayout = ParseVec4(val); c.ChangeEyebrowLayout(); }
        if (kv.TryGetValue("eyebrowTilt", out val)) { f.eyebrowTilt = float.Parse(val, Inv); c.ChangeEyebrowTilt(); }

        if (kv.TryGetValue("eyelashesId", out val)) { int v = int.Parse(val, Inv); if (f.eyelashesId != v) { f.eyelashesId = v; c.ChangeEyelashesKind(); } }
        if (kv.TryGetValue("eyelashesColor", out val)) { f.eyelashesColor = ParseColor(val); c.ChangeEyelashesColor(); }

        bool eyeKindChg = false, eyeColChg = false, eyeWhChg = false;
        bool blkKindChg = false, blkColChg = false, blkWhChg = false;
        if (kv.TryGetValue("pupilId", out val)) { int v = int.Parse(val, Inv); for (int i = 0; i < 2; i++) f.pupil[i].pupilId = v; eyeKindChg = true; }
        if (kv.TryGetValue("pupilColor", out val)) { Color col = ParseColor(val); for (int i = 0; i < 2; i++) f.pupil[i].pupilColor = col; eyeColChg = true; }
        if (kv.TryGetValue("pupilW", out val)) { float v = float.Parse(val, Inv); for (int i = 0; i < 2; i++) f.pupil[i].pupilW = v; eyeWhChg = true; }
        if (kv.TryGetValue("pupilH", out val)) { float v = float.Parse(val, Inv); for (int i = 0; i < 2; i++) f.pupil[i].pupilH = v; eyeWhChg = true; }
        if (kv.TryGetValue("pupilY", out val)) { f.pupilY = float.Parse(val, Inv); c.ChangeEyesBasePosY(); }
        if (kv.TryGetValue("pupilEmission", out val)) { float v = float.Parse(val, Inv); for (int i = 0; i < 2; i++) { f.pupil[i].pupilEmission = v; c.ChangeEyesEmission(i); } }
        if (kv.TryGetValue("whiteColor", out val)) { Color col = ParseColor(val); for (int i = 0; i < 2; i++) f.pupil[i].whiteColor = col; eyeColChg = true; }
        if (kv.TryGetValue("blackId", out val)) { int v = int.Parse(val, Inv); for (int i = 0; i < 2; i++) f.pupil[i].blackId = v; blkKindChg = true; }
        if (kv.TryGetValue("blackColor", out val)) { Color col = ParseColor(val); for (int i = 0; i < 2; i++) f.pupil[i].blackColor = col; blkColChg = true; }
        if (kv.TryGetValue("blackW", out val)) { float v = float.Parse(val, Inv); for (int i = 0; i < 2; i++) f.pupil[i].blackW = v; blkWhChg = true; }
        if (kv.TryGetValue("blackH", out val)) { float v = float.Parse(val, Inv); for (int i = 0; i < 2; i++) f.pupil[i].blackH = v; blkWhChg = true; }
        for (int i = 0; i < 2; i++) {
            if (eyeKindChg) c.ChangeEyesKind(i);
            if (eyeColChg) c.ChangeEyesColor(i);
            if (eyeWhChg) c.ChangeEyesWH(i);
            if (blkKindChg) c.ChangeBlackEyesKind(i);
            if (blkColChg) c.ChangeBlackEyesColor(i);
            if (blkWhChg) c.ChangeBlackEyesWH(i);
        }
        if (kv.TryGetValue("whiteShadowScale", out val)) { f.whiteShadowScale = float.Parse(val, Inv); c.ChangeEyesShadowRange(); }

        if (kv.TryGetValue("hlId", out val)) { int v = int.Parse(val, Inv); if (f.hlId != v) { f.hlId = v; c.ChangeEyesHighlightKind(); } }
        if (kv.TryGetValue("hlColor", out val)) { f.hlColor = ParseColor(val); c.ChangeEyesHighlightColor(); }
        if (kv.TryGetValue("hlLayout", out val)) { f.hlLayout = ParseVec4(val); c.ChangeEyesHighlighLayout(); }
        if (kv.TryGetValue("hlTilt", out val)) { f.hlTilt = float.Parse(val, Inv); c.ChangeEyesHighlighTilt(); }

        if (kv.TryGetValue("moleId", out val)) { int v = int.Parse(val, Inv); if (f.moleId != v) { f.moleId = v; texMole = true; } }
        if (kv.TryGetValue("moleColor", out val)) { f.moleColor = ParseColor(val); colMole = true; }
        if (kv.TryGetValue("moleLayout", out val)) { f.moleLayout = ParseVec4(val); layMole = true; }

        if (kv.TryGetValue("eyeshadowId", out val)) { int v = int.Parse(val, Inv); if (m.eyeshadowId != v) { m.eyeshadowId = v; texShadow = true; } }
        if (kv.TryGetValue("eyeshadowColor", out val)) { m.eyeshadowColor = ParseColor(val); colShadow = true; }
        if (kv.TryGetValue("eyeshadowGloss", out val)) { m.eyeshadowGloss = float.Parse(val, Inv); glossShadow = true; }

        if (kv.TryGetValue("cheekId", out val)) { int v = int.Parse(val, Inv); if (m.cheekId != v) { m.cheekId = v; texCheek = true; } }
        if (kv.TryGetValue("cheekColor", out val)) { m.cheekColor = ParseColor(val); colCheek = true; }
        if (kv.TryGetValue("cheekGloss", out val)) { m.cheekGloss = float.Parse(val, Inv); glossCheek = true; }

        if (kv.TryGetValue("lipId", out val)) { int v = int.Parse(val, Inv); if (m.lipId != v) { m.lipId = v; texLip = true; } }
        if (kv.TryGetValue("lipColor", out val)) { m.lipColor = ParseColor(val); colLip = true; }
        if (kv.TryGetValue("lipGloss", out val)) { m.lipGloss = float.Parse(val, Inv); glossLip = true; }

        if (texBase || texShadow || texCheek || texLip || texMole)
            c.AddUpdateCMFaceTexFlags(texBase, texShadow, false, false, texCheek, texLip, texMole);
        if (colBase || colShadow || colCheek || colLip || colMole)
            c.AddUpdateCMFaceColorFlags(colBase, colShadow, false, false, colCheek, colLip, colMole);
        if (glossShadow || glossCheek || glossLip)
            c.AddUpdateCMFaceGlossFlags(glossShadow, false, false, glossCheek, glossLip);
        if (layMole)
            c.AddUpdateCMFaceLayoutFlags(false, false, true);
        if (texBase || texShadow || texCheek || texLip || texMole || colBase || colShadow || colCheek || colLip || colMole || glossShadow || glossCheek || glossLip || layMole)
            c.CreateFaceTexture();
        if (bodySkinCol) {
            c.AddUpdateCMBodyColorFlags(true, false, false, false);
            c.CreateBodyTexture();
        }
        if (kv.TryGetValue("skinGloss", out val)) {
            b.skinGlossPower = float.Parse(val, Inv);
            c.ChangeFaceGlossPower();
            c.ChangeBodyGlossPower();
        }
        if (kv.TryGetValue("skinMetallic", out val)) {
            b.skinMetallicPower = float.Parse(val, Inv);
            c.ChangeFaceMetallicPower();
            c.ChangeBodyMetallicPower();
        }

        bool hairChg = false;
        string[] hairKeys = new string[] { "hairBackId", "hairFrontId", "hairSideId" };
        for (int i = 0; i < 3; i++) {
            if (kv.TryGetValue(hairKeys[i], out val)) {
                int v = int.Parse(val, Inv);
                if (c.fileHair.parts[i].id != v) {
                    c.fileHair.parts[i].id = v;
                    hairChg = true;
                }
            }
        }
        if (kv.TryGetValue("hairColor", out val)) {
            Color hc = ParseColor(val);
            for (int i = 0; i < c.fileHair.parts.Length; i++) {
                c.CreateHairColor(i, hc);
            }
            if (!hairChg) {
                for (int i = 0; i < c.fileHair.parts.Length; i++) c.ChangeSettingHairColor(i, true, true, true);
            }
        }
        if (kv.TryGetValue("hairSmoothness", out val)) {
            float sm = Mathf.Clamp01(float.Parse(val, Inv));
            for (int i = 0; i < c.fileHair.parts.Length; i++) {
                c.fileHair.parts[i].smoothness = sm;
                if (!hairChg) c.ChangeSettingHairSmoothness(i);
            }
        }
        if (kv.TryGetValue("hairMetallic", out val)) {
            float mt = Mathf.Clamp01(float.Parse(val, Inv));
            for (int i = 0; i < c.fileHair.parts.Length; i++) {
                c.fileHair.parts[i].metallic = mt;
                if (!hairChg) c.ChangeSettingHairMetallic(i);
            }
        }
        if (kv.TryGetValue("hairSpecular", out val)) {
            Color sp = ParseColor(val);
            for (int i = 0; i < c.fileHair.parts.Length; i++) {
                c.fileHair.parts[i].specular = sp;
                if (!hairChg) c.ChangeSettingHairSpecular(i);
            }
        }
        if (hairChg) {
            c.Reload(true, true, false, true, true);
            for (int i = 0; i < c.fileHair.parts.Length; i++) {
                c.ChangeSettingHairSmoothness(i);
                c.ChangeSettingHairMetallic(i);
                c.ChangeSettingHairSpecular(i);
            }
        }
        if (c.fileHair.parts.Length > 1 && c.fileHair.parts[1].dictBundle != null) {
            var db = c.fileHair.parts[1].dictBundle;
            bool chgPos = false, chgRot = false;
            Vector3 basePos = Vector3.zero;
            bool hasBasePos = false;
            if (kv.TryGetValue("hairFrontPos", out val)) {
                basePos = ParseVec3(val);
                basePos = new Vector3(Mathf.Clamp01(basePos.x), Mathf.Clamp01(basePos.y), Mathf.Clamp01(basePos.z));
                hasBasePos = true;
                var keys = new List<int>(db.Keys);
                foreach (int bid in keys) db[bid].moveRate = basePos;
                chgPos = true;
            }
            if (kv.TryGetValue("hairFrontRot", out val)) {
                Vector3 v = ParseVec3(val);
                v = new Vector3(Mathf.Clamp01(v.x), Mathf.Clamp01(v.y), Mathf.Clamp01(v.z));
                var keys = new List<int>(db.Keys);
                foreach (int bid in keys) db[bid].rotRate = v;
                chgRot = true;
            }
            if (kv.TryGetValue("hairFrontSpread", out val) && db.Count >= 2) {
                float sp = Mathf.Clamp(float.Parse(val, Inv), -0.5f, 0.5f);
                var keys = new List<int>(db.Keys);
                keys.Sort();
                for (int bi_idx = 0; bi_idx < keys.Count; bi_idx++) {
                    int bid = keys[bi_idx];
                    float sgn = (bi_idx % 2 == 0) ? -1f : 1f;
                    Vector3 curP = hasBasePos ? basePos : db[bid].moveRate;
                    curP.x = Mathf.Clamp01(curP.x + sgn * sp);
                    db[bid].moveRate = curP;
                    Vector3 curR = db[bid].rotRate;
                    curR.z = Mathf.Clamp01(curR.z + sgn * sp * 0.5f);
                    db[bid].rotRate = curR;
                }
                chgPos = true;
                chgRot = true;
            }
            if (chgPos) c.ChangeSettingHairCorrectPosAll(1);
            if (chgRot) c.ChangeSettingHairCorrectRotAll(1);
        }
        if (c.fileHair.parts.Length > 2 && c.fileHair.parts[2].dictBundle != null) {
            var db2 = c.fileHair.parts[2].dictBundle;
            bool chgPos2 = false, chgRot2 = false;
            if (kv.TryGetValue("hairSidePos", out val)) {
                Vector3 v = ParseVec3(val);
                v = new Vector3(Mathf.Clamp01(v.x), Mathf.Clamp01(v.y), Mathf.Clamp01(v.z));
                var keys = new List<int>(db2.Keys);
                foreach (int bid in keys) db2[bid].moveRate = v;
                chgPos2 = true;
            }
            if (kv.TryGetValue("hairSideRot", out val)) {
                Vector3 v = ParseVec3(val);
                v = new Vector3(Mathf.Clamp01(v.x), Mathf.Clamp01(v.y), Mathf.Clamp01(v.z));
                var keys = new List<int>(db2.Keys);
                foreach (int bid in keys) db2[bid].rotRate = v;
                chgRot2 = true;
            }
            if (chgPos2) c.ChangeSettingHairCorrectPosAll(2);
            if (chgRot2) c.ChangeSettingHairCorrectRotAll(2);
        }
        if (restore != null) ForceEyesOpen(c);
        return AppearRead(c);
    }
}
