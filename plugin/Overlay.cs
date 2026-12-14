using System;
using System.IO;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using AIChara;
using HarmonyLib;
using KoiSkinOverlayX;
using UnityEngine;

public sealed partial class FaceLab {
    static Harmony overlayHarmony;

    void InitOverlayGlossFix() {
        try {
            var asm = typeof(KoiSkinOverlayController).Assembly;
            var hooks = asm.GetType("KoiSkinOverlayX.Hooks");
            if (hooks == null) return;
            var target = hooks.GetMethod(
                "OverlayBlit",
                BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public,
                null,
                new[] { typeof(Texture), typeof(RenderTexture), typeof(Material), typeof(int), typeof(CustomTextureCreate) },
                null
            );
            var prefix = typeof(FaceLab).GetMethod("PrefixOverlayBlit", BindingFlags.Static | BindingFlags.NonPublic);
            if (target != null && prefix != null) {
                overlayHarmony = new Harmony("local.hs2.facelab.overlay");
                overlayHarmony.Patch(target, prefix: new HarmonyMethod(prefix));
                Logger.LogInfo("FaceLab: KoiSkinOverlayX gloss-map fix active");
            }
        } catch (Exception e) {
            Logger.LogWarning("Overlay gloss fix skipped: " + e.Message);
        }
    }

    void UnpatchOverlayGlossFix() {
        try {
            if (overlayHarmony != null) {
                overlayHarmony.UnpatchSelf();
                overlayHarmony = null;
            }
        } catch { }
    }

    static bool PrefixOverlayBlit(Texture source, RenderTexture dest, Material mat, int pass, CustomTextureCreate instance) {
        if (instance != null && instance.trfParent != null) {
            var ctrl = instance.trfParent.GetComponent<KoiSkinOverlayController>();
            if (ctrl != null && ctrl.ChaControl != null) {
                var ft = ctrl.ChaControl.customTexCtrlFace;
                if (ft != null && ft.createCustomTex != null && ft.createCustomTex.Length > 1 && ReferenceEquals(ft.createCustomTex[1], instance)) {
                    Graphics.Blit(source, dest, mat, pass);
                    return false;
                }
                var bt = ctrl.ChaControl.customTexCtrlBody;
                if (bt != null && bt.createCustomTex != null && bt.createCustomTex.Length > 1 && ReferenceEquals(bt.createCustomTex[1], instance)) {
                    Graphics.Blit(source, dest, mat, pass);
                    return false;
                }
            }
        }
        return true;
    }
    string FaceUv(ChaControl c, string[] a) {
        string outPath = P(SafeFile(a[1], ".fuv"));
        var main = Camera.main;
        if (!main) throw new Exception("no main camera");
        if (!c.cmpFace || c.cmpFace.targetCustom == null || !c.cmpFace.targetCustom.rendHead)
            throw new Exception("rendHead unavailable");
        var smr = c.cmpFace.targetCustom.rendHead as SkinnedMeshRenderer;
        if (!smr) throw new Exception("rendHead is not SkinnedMeshRenderer");

        var go = new GameObject("FaceLab UV camera");
        var baked = new Mesh();
        try {
            var cam = go.AddComponent<Camera>();
            cam.CopyFrom(main);
            cam.enabled = false;
            cam.aspect = 1f;
            cam.rect = new Rect(0, 0, 1, 1);
            cam.fieldOfView = float.Parse(a[5], Inv);
            cam.nearClipPlane = 0.01f;
            cam.orthographic = false;
            cam.ResetProjectionMatrix();
            var head = c.objHead.transform;
            Vector3 point = head.position + head.rotation * new Vector3(float.Parse(a[2], Inv), float.Parse(a[3], Inv), float.Parse(a[4], Inv));
            Vector3 camPos = point + head.rotation * new Vector3(0f, 0f, float.Parse(a[6], Inv));
            go.transform.position = camPos;
            go.transform.LookAt(point, head.up);

            smr.BakeMesh(baked);
            Vector3[] verts = baked.vertices;
            Vector3[] norms = baked.normals;
            Vector2[] uvs = baked.uv;
            int[] tris = baked.triangles;
            Transform st = smr.transform;

            using (var bw = new BinaryWriter(File.Open(outPath, FileMode.Create, FileAccess.Write))) {
                bw.Write(new byte[] { (byte)'F', (byte)'U', (byte)'V', (byte)'1' });
                bw.Write(verts.Length);
                bw.Write(tris.Length / 3);
                for (int i = 0; i < verts.Length; i++) {
                    Vector3 vw = st.TransformPoint(verts[i]);
                    Vector3 nw = (norms != null && i < norms.Length) ? st.TransformDirection(norms[i]).normalized : Vector3.forward;
                    Vector3 vp = cam.WorldToViewportPoint(vw);
                    float sx = vp.x * 512f;
                    float sy = (1f - vp.y) * 512f;
                    float facing = vp.z > 0f ? Vector3.Dot(nw, (camPos - vw).normalized) : -1f;
                    Vector2 uv = (uvs != null && i < uvs.Length) ? uvs[i] : Vector2.zero;
                    bw.Write(uv.x);
                    bw.Write(uv.y);
                    bw.Write(sx);
                    bw.Write(sy);
                    bw.Write(facing);
                }
                for (int i = 0; i < tris.Length; i++) bw.Write(tris[i]);
            }
            return string.Format(Inv, "verts={0} tris={1}", verts.Length, tris.Length / 3);
        } finally {
            Destroy(baked);
            Destroy(go);
        }
    }

    string FaceOverlay(ChaControl c, string[] a) {
        var ctrl = c.GetComponent<KoiSkinOverlayController>();
        if (!ctrl) throw new Exception("KoiSkinOverlayController unavailable");
        if (a.Length >= 2 && a[1] == "clearall") {
            TexType[] allTypes = new[] {
                TexType.FaceOver, TexType.FaceUnder,
                TexType.EyeUnder, TexType.EyeOver,
                TexType.EyeUnderL, TexType.EyeUnderR,
                TexType.EyeOverL, TexType.EyeOverR,
                TexType.EyebrowUnder, TexType.EyelineUnder,
            };
            foreach (TexType t in allTypes) ctrl.SetOverlayTex(null, t);
            return "clearedall";
        }
        TexType tt;
        switch (a[1]) {
            case "over": tt = TexType.FaceOver; break;
            case "under": tt = TexType.FaceUnder; break;
            case "eyeunder": tt = TexType.EyeUnder; break;
            case "eyeover": tt = TexType.EyeOver; break;
            case "eyeunder_l": tt = TexType.EyeUnderL; break;
            case "eyeunder_r": tt = TexType.EyeUnderR; break;
            case "eyeover_l": tt = TexType.EyeOverL; break;
            case "eyeover_r": tt = TexType.EyeOverR; break;
            case "eyebrow": tt = TexType.EyebrowUnder; break;
            case "eyeline": tt = TexType.EyelineUnder; break;
            default: throw new ArgumentException("faceoverlay <channel> <name|clear|clearall>");
        }
        if (a[2] == "clear") {
            ctrl.SetOverlayTex(null, tt);
            return "cleared " + a[1];
        }
        byte[] bytes = File.ReadAllBytes(P(SafeFile(a[2], ".png")));
        ctrl.SetOverlayTex(bytes, tt);
        return "applied " + a[1] + " " + bytes.Length;
    }

    static void DumpTexToPng(Texture src, string outPath) {
        if (src == null) return;
        int w = src.width, h = src.height;
        var rt = RenderTexture.GetTemporary(w, h, 0, RenderTextureFormat.ARGB32);
        var prev = RenderTexture.active;
        Texture2D tex = null;
        try {
            Graphics.Blit(src, rt);
            RenderTexture.active = rt;
            tex = new Texture2D(w, h, TextureFormat.RGBA32, false);
            tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
            tex.Apply();
            File.WriteAllBytes(outPath, tex.EncodeToPNG());
        } finally {
            RenderTexture.active = prev;
            if (tex) Destroy(tex);
            RenderTexture.ReleaseTemporary(rt);
        }
    }

    string OverlayDump(ChaControl c, string[] a) {
        var asm = typeof(KoiSkinOverlayController).Assembly;
        string[] resMap = new[] {
            "KoiSkinOverlayX.Resources.eye.png", "v3_tpl_eye.png",
            "KoiSkinOverlayX.Resources.eyeline.png", "v3_tpl_eyeline.png",
            "KoiSkinOverlayX.Resources.face.png", "v3_tpl_face.png",
        };
        int saved = 0;
        for (int i = 0; i < resMap.Length; i += 2) {
            using (var s = asm.GetManifestResourceStream(resMap[i])) {
                if (s != null) {
                    using (var fs = File.Create(P(resMap[i + 1]))) s.CopyTo(fs);
                    saved++;
                }
            }
        }
        if (c.customTexCtrlFace != null && c.customTexCtrlFace.matDraw != null) {
            Texture eb = c.customTexCtrlFace.matDraw.GetTexture(ChaShader.EyebrowTex);
            if (eb != null) { DumpTexToPng(eb, P("v3_tpl_eyebrow.png")); saved++; }
        }
        if (c.cmpFace != null && c.cmpFace.targetCustom != null && c.cmpFace.targetCustom.rendEyes != null && c.cmpFace.targetCustom.rendEyes.Length > 0 && c.cmpFace.targetCustom.rendEyes[0] != null) {
            Texture ep = c.cmpFace.targetCustom.rendEyes[0].material.GetTexture(ChaShader.PupilTex);
            if (ep != null) { DumpTexToPng(ep, P("v3_tpl_pupil_live.png")); saved++; }
        }
        return "dumped=" + saved;
    }

    static void InspectRenderer(StringBuilder sb, string label, Renderer r) {
        if (r == null) {
            sb.AppendLine(label + "=null");
            return;
        }
        Material[] mats = r.sharedMaterials;
        if (mats == null || mats.Length == 0) {
            sb.AppendLine(label + "=nomats");
            return;
        }
        string[] floatProps = new string[] {
            "_Glossiness", "_Smoothness", "_Metallic", "_BumpScale", "_DetailNormalMapScale",
            "_Subsurface", "_SSS", "_SpecularPower", "_RimPower", "_SkinGloss", "_OcclusionStrength",
            "_Alpha", "_Cutoff", "_Parallax", "_SpecularScale", "_Wetness"
        };
        string[] colorProps = new string[] {
            "_Color", "_SpecColor", "_SpecularColor", "_SubsurfaceColor", "_EmissionColor"
        };
        string[] texProps = new string[] {
            "_MainTex", "_BumpMap", "_DetailNormalMap", "_DetailMask", "_OcclusionMap", "_MetallicGlossMap", "_SpecGlossMap"
        };
        for (int mi = 0; mi < mats.Length; mi++) {
            Material m = mats[mi];
            if (m == null) {
                sb.AppendLine(label + "[" + mi + "]=null");
                continue;
            }
            string sname = m.shader != null ? m.shader.name : "null";
            sb.AppendLine(label + "[" + mi + "] mat=" + m.name + " shader=" + sname + " rq=" + m.renderQueue);
            for (int i = 0; i < floatProps.Length; i++) {
                string pn = floatProps[i];
                if (m.HasProperty(pn)) {
                    sb.AppendLine("  F " + pn + "=" + m.GetFloat(pn).ToString("F4", Inv));
                }
            }
            for (int i = 0; i < colorProps.Length; i++) {
                string pn = colorProps[i];
                if (m.HasProperty(pn)) {
                    Color col = m.GetColor(pn);
                    sb.AppendLine("  C " + pn + "=" + string.Format(Inv, "{0:F3},{1:F3},{2:F3},{3:F3}", col.r, col.g, col.b, col.a));
                }
            }
            for (int i = 0; i < texProps.Length; i++) {
                string pn = texProps[i];
                if (m.HasProperty(pn)) {
                    Texture tx = m.GetTexture(pn);
                    sb.AppendLine("  T " + pn + "=" + (tx != null ? (tx.name + "(" + tx.width + "x" + tx.height + ")") : "null"));
                }
            }
        }
    }

    string MatInspect(ChaControl c) {
        var sb = new StringBuilder();
        if (c.cmpFace != null && c.cmpFace.targetCustom != null) {
            var tc = c.cmpFace.targetCustom;
            InspectRenderer(sb, "rendHead", tc.rendHead);
            if (tc.rendEyes != null) {
                for (int i = 0; i < tc.rendEyes.Length; i++) {
                    InspectRenderer(sb, "rendEyes" + i, tc.rendEyes[i]);
                }
            }
            InspectRenderer(sb, "rendEyelashes", tc.rendEyelashes);
        }
        MonoBehaviour[] comps = c.gameObject.GetComponents<MonoBehaviour>();
        for (int i = 0; i < comps.Length; i++) {
            MonoBehaviour mb = comps[i];
            if (mb == null) continue;
            Type tp = mb.GetType();
            string fn = tp.FullName ?? tp.Name;
            if (fn.IndexOf("MaterialEditor", StringComparison.OrdinalIgnoreCase) >= 0 ||
                fn.IndexOf("KoiSkinOverlay", StringComparison.OrdinalIgnoreCase) >= 0) {
                sb.AppendLine("COMP " + fn);
                MethodInfo[] ms = tp.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                for (int j = 0; j < ms.Length; j++) {
                    string mn = ms[j].Name;
                    if (Regex.IsMatch(mn, "^(Set|Get).*Material|^(Set|Get).*Float|^(Set|Get).*Color|^(Set|Get).*Texture|^(Set|Get)RendererProperty")) {
                        ParameterInfo[] ps = ms[j].GetParameters();
                        string[] pnames = new string[ps.Length];
                        for (int k = 0; k < ps.Length; k++) {
                            pnames[k] = ps[k].ParameterType.Name + " " + ps[k].Name;
                        }
                        sb.AppendLine("  M " + mn + "(" + string.Join(", ", pnames) + ")");
                    }
                }
            }
        }
        return sb.ToString();
    }
}
