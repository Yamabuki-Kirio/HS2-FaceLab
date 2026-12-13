using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using AIChara;
using KKABMX.Core;
using UnityEngine;

public sealed partial class FaceLab {
    const float CmPerUnit = 10.5f;
    byte[] savedClothes;
    bool[] savedAccessories;

    static readonly string[][] BodyAbmxGroups = new string[][] {
        new string[] { "cf_J_LegUp00_L", "cf_J_LegUp00_R" },
        new string[] { "cf_J_LegLow01_L", "cf_J_LegLow01_R" },
        new string[] { "cf_J_Spine01", "cf_J_Spine02", "cf_J_Spine03" },
        new string[] { "cf_J_ArmUp00_L", "cf_J_ArmUp00_R", "cf_J_ArmLow01_L", "cf_J_ArmLow01_R" },
        new string[] { "cf_J_Shoulder_L", "cf_J_Shoulder_R" },
    };

    string BodyValues(ChaControl c) {
        int n = c.fileBody.shapeValueBody.Length;
        string[] values = new string[n];
        for (int i = 0; i < n; i++) values[i] = c.GetShapeBodyValue(i).ToString("R", Inv);
        return string.Join(",", values);
    }

    string BodyApply(ChaControl c, string[] args) {
        var vs = args[1].Split(',');
        int n = c.fileBody.shapeValueBody.Length;
        if (vs.Length != n) throw new Exception("body length");
        float[] data = Array.ConvertAll(vs, x => float.Parse(x, Inv));
        for (int j = 0; j < n; j++) {
            float cur = c.GetShapeBodyValue(j);
            if (!(data[j] >= -1f && data[j] <= 2f) && data[j] != cur) throw new ArgumentOutOfRangeException("body[" + j + "]");
        }
        for (int j = 0; j < n; j++) {
            if (data[j] != c.GetShapeBodyValue(j) && !c.SetShapeBodyValue(j, data[j]))
                throw new Exception("body shape " + j);
        }
        c.UpdateShapeBody();
        c.UpdateShapeBodyCalcForce();
        c.ResetDynamicBoneBustAndHip(true);
        return BodyValues(c);
    }

    static float GetAbmxVal(BoneController bc, int groupIdx) {
        string bone = BodyAbmxGroups[groupIdx][0];
        var m = bc.GetModifier(bone, BoneLocation.BodyTop);
        if (m == null) return 1f;
        return groupIdx < 4 ? m.CoordinateModifiers[0].LengthModifier : m.CoordinateModifiers[0].ScaleModifier.x;
    }

    static void SetAbmxVal(BoneController bc, int groupIdx, float v) {
        foreach (string bone in BodyAbmxGroups[groupIdx]) {
            var m = bc.GetModifier(bone, BoneLocation.BodyTop) ?? bc.GetOrAddModifier(bone, BoneLocation.BodyTop);
            var data = m.CoordinateModifiers[0];
            if (groupIdx < 4) {
                data.LengthModifier = v;
            } else {
                var scale = data.ScaleModifier;
                scale.x = v;
                data.ScaleModifier = scale;
            }
            bc.NeedsFullRefresh = true;
        }
    }

    string BodyAbmx(ChaControl c, string[] args) {
        var bc = c.GetComponent<BoneController>();
        if (!bc) throw new Exception("ABMX controller unavailable");
        int count = BodyAbmxGroups.Length;
        float[] current = new float[count];
        for (int i = 0; i < count; i++) current[i] = GetAbmxVal(bc, i);
        if (args.Length > 1) {
            float[] desired = Array.ConvertAll(args[1].Split(','), x => float.Parse(x, Inv));
            if (desired.Length != count) throw new ArgumentException("bodyabmx length");
            for (int i = 0; i < count; i++) {
                if (desired[i] == current[i]) continue;
                float lo = i < 2 ? 0.80f : 0.85f;
                float hi = i < 2 ? 1.20f : 1.15f;
                if (!(desired[i] >= lo && desired[i] <= hi)) throw new ArgumentException("bodyabmx range " + i);
            }
            for (int i = 0; i < count; i++) {
                if (desired[i] != current[i]) SetAbmxVal(bc, i, desired[i]);
            }
            return BodyAbmx(c, new string[] { "bodyabmx" });
        }
        string[] outVals = new string[count];
        for (int i = 0; i < count; i++) outVals[i] = current[i].ToString("R", Inv);
        return string.Join(",", outVals);
    }

    void RestoreClothes(ChaControl c) {
        if (!c) return;
        if (savedClothes != null) {
            for (int i = 0; i < savedClothes.Length; i++) c.SetClothesState(i, savedClothes[i], false);
            c.UpdateClothesStateAll();
            savedClothes = null;
        }
        if (savedAccessories != null) {
            for (int i = 0; i < savedAccessories.Length; i++) c.SetAccessoryState(i, savedAccessories[i]);
            savedAccessories = null;
        }
    }

    string BodyClothes(ChaControl c, string[] args) {
        if (args.Length < 2) throw new ArgumentException("bodyclothes <hide|restore>");
        if (args[1] == "hide") {
            if (savedClothes == null) savedClothes = (byte[])c.fileStatus.clothesState.Clone();
            if (savedAccessories == null) savedAccessories = (bool[])c.fileStatus.showAccessory.Clone();
            c.SetClothesStateAll(2);
            c.UpdateClothesStateAll();
            c.SetAccessoryStateAll(false);
            if (c.objClothes != null) {
                for (int i = 0; i < c.objClothes.Length; i++) {
                    if (c.objClothes[i]) c.objClothes[i].SetActive(false);
                }
            }
            return "hidden";
        }
        if (args[1] == "restore") {
            RestoreClothes(c);
            return "restored";
        }
        throw new ArgumentException("bodyclothes mode");
    }

    static Dictionary<string, Vector3> CollectBonePositions(ChaControl c) {
        var map = new Dictionary<string, Vector3>(StringComparer.Ordinal);
        if (!c.objRoot) return map;
        foreach (var tr in c.objRoot.GetComponentsInChildren<Transform>(true)) {
            if (!map.ContainsKey(tr.name)) map[tr.name] = tr.position;
        }
        return map;
    }

    static float DistCm(Vector3 a, Vector3 b) {
        return Vector3.Distance(a, b) * CmPerUnit;
    }

    static float EllipseCm(float rx, float rz) {
        return (float)(2.0 * Math.PI * Math.Sqrt((rx * rx + rz * rz) / 2.0));
    }

    static Vector3 SideBoob(Vector3 root, Vector3 nip, float yMid, double adj) {
        float dist = Vector3.Distance(root, nip);
        double dy = yMid - root.y;
        double r = Math.Sqrt(Math.Max(0.0, dist * dist - dy * dy));
        double dz = nip.z - root.z;
        double theta = (Math.Abs(dz) < 1e-6 ? Math.Sign(nip.x - root.x) * (Math.PI * 0.5) : Math.Atan((nip.x - root.x) / dz)) + adj;
        return new Vector3(root.x + (float)(r * Math.Sin(theta)), yMid, root.z + (float)(r * Math.Cos(theta)));
    }

    string BodyMeasure(ChaControl c) {
        var b = CollectBonePositions(c);
        float rootY = c.objRoot ? c.objRoot.transform.position.y : 0f;
        Vector3 headTop;
        float heightCm = b.TryGetValue("N_Head_top", out headTop) ? (headTop.y - rootY) * CmPerUnit : -1f;

        float waistCm = -1f;
        Vector3 wL, wR, wF, wB;
        if (b.TryGetValue("N_Waist_L", out wL) && b.TryGetValue("N_Waist_R", out wR) &&
            b.TryGetValue("N_Waist_f", out wF) && b.TryGetValue("N_Waist_b", out wB)) {
            waistCm = EllipseCm(DistCm(wL, wR) * 0.5f, DistCm(wF, wB) * 0.5f);
        }

        float hipCm = -1f;
        Vector3 h1, h2, h3, h5, h6, h7;
        if (b.TryGetValue("cf_J_Legsk_01_00", out h1) && b.TryGetValue("cf_J_Legsk_02_00", out h2) &&
            b.TryGetValue("cf_J_Legsk_03_00", out h3) && b.TryGetValue("cf_J_Legsk_05_00", out h5) &&
            b.TryGetValue("cf_J_Legsk_06_00", out h6) && b.TryGetValue("cf_J_Legsk_07_00", out h7)) {
            hipCm = DistCm(h1, h2) + DistCm(h2, h3) + DistCm(h3, h5) + DistCm(h5, h6) + DistCm(h6, h7) + DistCm(h7, h1);
        }

        float bustCm = -1f;
        Vector3 mL, mR, nL, nR, backL, backR;
        if (b.TryGetValue("cf_J_Mune02_L", out mL) && b.TryGetValue("cf_J_Mune02_R", out mR) &&
            b.TryGetValue("cf_J_Mune_Nip01_L", out nL) && b.TryGetValue("cf_J_Mune_Nip01_R", out nR) &&
            b.TryGetValue("N_Back_L", out backL) && b.TryGetValue("N_Back_R", out backR)) {
            const double halfPi = 1.5707963705062866;
            Vector3 sL = SideBoob(mL, nL, (backL.y + mL.y) * 0.5f, -halfPi);
            Vector3 sR = SideBoob(mR, nR, (backR.y + mR.y) * 0.5f, halfPi);
            bustCm = DistCm(nR, sR) + DistCm(sR, backR) + DistCm(backR, backL) + DistCm(backL, sL) + DistCm(sL, nL) + DistCm(nL, nR);
        }

        return string.Format(
            Inv,
            "height_cm={0:F3} waist_cm={1:F3} hip_cm={2:F3} bust_cm={3:F3} root_y={4:F4} head_top_y={5:F4}",
            heightCm, waistCm, hipCm, bustCm, rootY, b.TryGetValue("N_Head_top", out headTop) ? headTop.y : -1f
        );
    }

    string BodyCapture(ChaControl c, string[] a) {
        string path = Output(a[1]);
        float yaw = a.Length > 2 ? float.Parse(a[2], Inv) : 0f;
        float fov = a.Length > 3 ? float.Parse(a[3], Inv) : 22f;
        int w = a.Length > 4 ? int.Parse(a[4], Inv) : 512;
        int h = a.Length > 5 ? int.Parse(a[5], Inv) : 768;
        if (w < 64 || w > 2048 || h < 64 || h > 2048) throw new ArgumentOutOfRangeException("size");

        var main = Camera.main;
        if (!main) throw new Exception("no main camera");
        var root = c.objRoot.transform;
        var bones = CollectBonePositions(c);
        float baseY = root.position.y;
        Vector3 headTop;
        float topY = bones.TryGetValue("N_Head_top", out headTop) ? headTop.y : (c.objHead.transform.position.y + 1.5f);
        float span = Mathf.Max(topY - baseY, 10f);
        Vector3 target = root.position + root.up * (span * 0.50f);
        float dist = (span * 1.14f * 0.5f) / Mathf.Tan(fov * 0.5f * Mathf.Deg2Rad);
        Vector3 dir = Quaternion.AngleAxis(yaw, root.up) * root.forward;

        var go = new GameObject("FaceLab body camera");
        var rt = RenderTexture.GetTemporary(w, h, 24);
        var old = RenderTexture.active;
        Texture2D tex = null;
        try {
            var cam = go.AddComponent<Camera>();
            cam.CopyFrom(main);
            cam.enabled = false;
            cam.targetTexture = rt;
            cam.aspect = (float)w / h;
            cam.rect = new Rect(0, 0, 1, 1);
            cam.fieldOfView = fov;
            cam.nearClipPlane = 0.05f;
            cam.orthographic = false;
            cam.ResetProjectionMatrix();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.4f, 0.4f, 0.4f);
            go.transform.position = target + dir * dist;
            go.transform.LookAt(target, root.up);
            cam.Render();
            RenderTexture.active = rt;
            tex = new Texture2D(w, h, TextureFormat.RGB24, false);
            tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
            tex.Apply();
            File.WriteAllBytes(path, tex.EncodeToPNG());
            return string.Format(Inv, "span={0:F3} dist={1:F3}", span, dist);
        } finally {
            RenderTexture.active = old;
            if (tex) Destroy(tex);
            Destroy(go);
            RenderTexture.ReleaseTemporary(rt);
        }
    }
}
