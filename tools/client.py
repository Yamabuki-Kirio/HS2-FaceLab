"""One active desktop client, one request at a time."""
import os,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'workspace'

def ready():
    try:
        beat=WORK/'heartbeat.txt'
        return time.time()-beat.stat().st_mtime<6 and beat.read_text().strip() in ('0.4.0','0.5.0','0.6.0')
    except OSError:return False

def request(*args,timeout=35):
    for _ in range(60):
        if ready():break
        time.sleep(.15)
    else:raise RuntimeError('未连接 HS2，请启动游戏并等到标题画面。')
    req=WORK/'request.txt'
    reply=WORK/'reply.txt'
    tmp=WORK/('pending_%s.tmp'%os.getpid())
    if req.exists(): raise RuntimeError('有未处理的游戏请求，请稍后重试')
    reply.unlink(missing_ok=True)
    try:
        tmp.write_text(' '.join(map(str,args)),encoding='utf8')
        tmp.rename(req)
    finally:tmp.unlink(missing_ok=True)
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if reply.exists():
            result=reply.read_text(encoding='utf-8-sig')
            if not result.startswith('ok '):raise RuntimeError(result)
            return result[3:]
        time.sleep(.075)
    req.unlink(missing_ok=True)
    raise TimeoutError('HS2 操作超时 '+str(args[0]))
if __name__=='__main__':print(request(*sys.argv[1:]))
