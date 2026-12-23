"""Display the current estimate on loopback. Never blocks or feeds back to CARLA."""
from viewer import *
import io,threading,sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
latest=None
class Page(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        pic=latest
        if self.path=='/':
            # Keep the live view visually consistent with the print figures.
            # A neutral page margin and a thin rule make the instrument usable
            # in a browser capture without adding a branded dashboard frame.
            blob="""<!doctype html><meta charset=\"utf-8\"><title>PAIRF | Town05</title><style>html,body{margin:0;background:#fff}body{display:grid;place-items:center;min-height:100vh}img{display:block;box-sizing:border-box;width:min(100vw,1600px);height:auto;max-height:100vh;object-fit:contain;border:1px solid #202427;background:#fff}</style><img id=\"v\" alt=\"PAIRF实时风险场与候选机动\"><script>const img=document.querySelector('img');function next(){img.src='/live.jpg?t='+Date.now()}img.onload=img.onerror=()=>setTimeout(next,90);next()</script>""".encode('utf-8')
            mime='text/html'
        elif self.path.startswith('/live.jpg?') and pic:
            blob=pic;mime='image/jpeg'
        else:
            self.send_error(503);return
        self.send_response(200);self.send_header("Cache-Control","no-store");self.send_header("Content-Type",mime);self.send_header("Content-Length",str(len(blob)));self.end_headers();self.wfile.write(blob)
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',int(os.environ.get('VIEW_PORT',8787))),Page)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    lanes()
    file=Path(os.getenv('LIVE_ROOT','/tmp/pairf-view'))/'live.npz'
    print('http://127.0.0.1:%s'%server.server_port,flush=True)
    last=-1
    while True:
        if not file.exists() or file.stat().st_mtime_ns==last:
            time.sleep(.01);continue
        last=file.stat().st_mtime_ns
        start=time.perf_counter()
        with np.load(file) as f:d=dict(f)
        pic,e=panel(d)
        memory=io.BytesIO();pic.save(memory,'JPEG',quality=90)
        latest=memory.getvalue()
        print(int(d['step']),int(d['k']),round(e,6),round((time.perf_counter()-start)*1000,1),flush=True)
