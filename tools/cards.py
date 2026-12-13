from pathlib import Path
import msgpack,struct,io
def read(p):
 f=io.BytesIO(Path(p).read_bytes())
 def integer():return struct.unpack('<I',f.read(4))[0]
 def string():
  n=0
  for i in range(5):
   x=f.read(1)[0]
   n|=(x&127)<<(7*i)
   if x<128:return f.read(n).decode()
  raise ValueError()
 if f.read(8)!=b'\x89PNG\r\n\x1a\n':raise ValueError()
 while True:
  n=struct.unpack('>I',f.read(4))[0]
  tag=f.read(4)
  f.seek(n+4,1)
  if tag==b'IEND':break
 end=f.tell()
 integer()
 if string()!='【AIS_Chara】':raise ValueError()
 version=string()
 f.seek(integer(),1)
 user=string()
 uid=string()
 header=msgpack.unpackb(f.read(integer()),strict_map_key=False)
 f.read(8)
 pos=f.tell()
 blocks={}
 for entry in header['lstInfo']:
  f.seek(pos+entry['pos'])
  blocks[entry['name']]=f.read(entry['size'])
 return end,blocks

def custom_parts(blocks):
 data=blocks['Custom']
 n1=int.from_bytes(data[:4],'little')
 face_raw=data[4:4+n1]
 o=4+n1
 n2=int.from_bytes(data[o:o+4],'little')
 body_raw=data[o+4:o+4+n2]
 o2=o+4+n2
 n3=int.from_bytes(data[o2:o2+4],'little')
 hair_raw=data[o2+4:o2+4+n3]
 return face_raw,body_raw,hair_raw

def face(blocks):
 return msgpack.unpackb(custom_parts(blocks)[0],strict_map_key=False)

def body(blocks):
 return msgpack.unpackb(custom_parts(blocks)[1],strict_map_key=False)
if __name__=='__main__':
 root=Path(__file__).resolve().parents[2]/'HoneySelect 2/UserData/chara/female'
 choices=[]
 for p in root.rglob('*.png'):
  try:
   _,b=read(p)
   f=face(b)
   if msgpack.unpackb(b['Parameter'],strict_map_key=False)['sex']!=1:continue
   choices.append((len(b.get('KKEx',b'')),f['headId'],len(f['shapeValueFace']),str(p.relative_to(root))))
  except (ValueError,IndexError,KeyError,struct.error):pass
 print(len(choices))
 for row in sorted(choices)[:8]:print(row)
