using System;
using System.IO;
using AIChara;
using KoiSkinOverlayX;
using UnityEngine;

public sealed partial class FaceLab {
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
        TexType tt;
        if (a[1] == "over") tt = TexType.FaceOver;
        else if (a[1] == "under") tt = TexType.FaceUnder;
        else throw new ArgumentException("faceoverlay <over|under> <name|clear>");
        if (a[2] == "clear") {
            ctrl.SetOverlayTex(null, tt);
            return "cleared " + a[1];
        }
        byte[] bytes = File.ReadAllBytes(P(SafeFile(a[2], ".png")));
        ctrl.SetOverlayTex(bytes, tt);
        return "applied " + a[1] + " " + bytes.Length;
    }
}
