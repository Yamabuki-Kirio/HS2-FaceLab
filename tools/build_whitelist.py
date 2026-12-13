"""Build curated realistic HS2 appearance/hair whitelist from live catalog + local UserData headId=2 cards."""
from collections import Counter
import json
from pathlib import Path
from tools.cards import read, face, msgpack
from tools.client import ROOT, WORK

CAT_MAP = {
    'eyebrowId': 314,
    'eyelashesId': 315,
    'eyeshadowId': 316,
    'pupilId': 317,
    'hlId': 319,
    'cheekId': 320,
    'lipId': 322,
    'hairBackId': 300,
    'hairFrontId': 301,
    'hairSideId': 302,
}


def load_catalog(cat_no):
    path = WORK / f'catalog_{cat_no}.txt'
    out = {}
    for line in path.read_text(encoding='utf8').splitlines():
        if '\t' in line:
            k, v = line.split('\t', 1)
            out[int(k)] = v.strip()
    return out


def main():
    root = ROOT.parent / 'HoneySelect 2/UserData/chara/female'
    counts = {k: Counter() for k in CAT_MAP}
    for p in root.rglob('*.png'):
        try:
            _, b = read(p)
            pm = msgpack.unpackb(b['Parameter'], strict_map_key=False)
            if pm['sex'] != 1:
                continue
            f = face(b)
            # Prioritize headId in (0, 1, 2) cards so realistic items rise to the top
            w = 3 if f['headId'] == 2 else 1
            counts['eyebrowId'][f['eyebrowId']] += w
            counts['eyelashesId'][f['eyelashesId']] += w
            counts['pupilId'][f['pupil'][0]['pupilId']] += w
            counts['hlId'][f['hlId']] += w
            mk = f['makeup']
            counts['eyeshadowId'][mk['eyeshadowId']] += w
            counts['cheekId'][mk['cheekId']] += w
            counts['lipId'][mk['lipId']] += w
            _, _, h_raw = (None, None, None)
            from tools.cards import custom_parts
            hr = msgpack.unpackb(custom_parts(b)[2], strict_map_key=False)['parts']
            counts['hairBackId'][hr[0]['id']] += w
            counts['hairFrontId'][hr[1]['id']] += w
            counts['hairSideId'][hr[2]['id']] += w
        except Exception:
            pass

    out = {}
    for key, cat_no in CAT_MAP.items():
        avail = load_catalog(cat_no)
        # Keep only IDs verified installed in this HS2 instance, sorted by usage popularity
        ranked = [(cid, avail[cid], cnt) for cid, cnt in counts[key].most_common() if cid in avail]
        # Add FDE template defaults explicitly
        if key in ('eyebrowId', 'eyelashesId', 'pupilId', 'hlId', 'lipId'):
            fde_def = {'eyebrowId': 6, 'eyelashesId': 6, 'pupilId': 23, 'hlId': 6, 'lipId': 4}[key]
            if fde_def in avail and all(x[0] != fde_def for x in ranked):
                ranked.insert(0, (fde_def, avail[fde_def], 99))
        # Also include low official base IDs if missing
        for cid in sorted(avail):
            if len(ranked) >= 24:
                break
            if cid < 40 and all(x[0] != cid for x in ranked):
                ranked.append((cid, avail[cid], 0))
        out[key] = [dict(id=cid, name=name, score=cnt) for cid, name, cnt in ranked[:24]]
        print(key, len(out[key]), out[key][:5])

    dst = ROOT / 'models' / 'realistic_assets.json'
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf8')
    print('Saved', dst)


if __name__ == '__main__':
    main()
