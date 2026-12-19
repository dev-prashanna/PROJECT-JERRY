"""Password-protected, read-only phone camera sharing through an HTTPS tunnel."""
from __future__ import annotations
import argparse
from collections import OrderedDict
import hashlib
import hmac
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlsplit

import cv2
from .reader import DEFAULT_URL_FILE, PhoneCamera

STATE = Path(__file__).resolve().parent / '.share'
LOGIN = '''<!doctype html><html><meta name="viewport" content="width=device-width, initial-scale=1"><title>Camera login</title>
<style>body{font:18px system-ui;background:#101923;color:#eee;max-width:540px;margin:12vh auto;padding:24px}input,button{font:inherit;padding:12px;margin:8px 0;width:100%;box-sizing:border-box}p{color:#abb}</style>
<h1>Private camera</h1><p>Enter the sharing password to view the camera.</p>
<form method="post" action="/login"><input type="password" name="password" autocomplete="current-password" placeholder="Password" required maxlength="256"><button>View camera</button></form></html>'''
VIEWER = '''<!doctype html><html><meta name="viewport" content="width=device-width, initial-scale=1"><title>Shared camera</title>
<style>body{font:17px system-ui;background:#101923;color:#eee;margin:24px}img{display:block;max-width:100%;max-height:80vh;margin:auto}button{padding:10px}p{color:#abb}</style>
<h1>Live camera</h1><p id="state">Connecting to the phone…</p><img id="feed" alt="Waiting for live camera">
<form method="post" action="/logout"><button>Sign out</button></form>
<script>
const image=document.getElementById('feed'),label=document.getElementById('state');
function connect(){image.src='/stream?t='+Date.now()}image.onerror=()=>setTimeout(connect,2500);connect();
async function status(){try{const r=await fetch('/status',{cache:'no-store'});if(r.status===401){location.href='/';return}const s=await r.json();label.textContent=s.live?'Live camera':'Phone offline — start streaming in the phone app.';if(!s.live){image.removeAttribute('src');image.removeAttribute('data-live')}else if(!image.getAttribute('src'))connect()}catch(e){label.textContent='Connection lost';image.removeAttribute('src')}}setInterval(status,2000);status();
</script></html>'''


class ShareServer(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, password, camera, *, port=8765, secure=True):
        if not 1 <= len(password) <= 256:raise ValueError('Password must contain 1–256 characters')
        super().__init__(('127.0.0.1',port), Handler)
        self.camera=camera;self.secure=secure
        self.salt=secrets.token_bytes(32)
        self.password_hash=hashlib.pbkdf2_hmac('sha256',password.encode(),self.salt,200000)
        self.lock=threading.RLock();self.sessions=OrderedDict();self.failures=OrderedDict()
        self.stopping=threading.Event();self.stream_slots=threading.BoundedSemaphore(16)

    def authorized(self, cookie):
        try:
            jar=SimpleCookie();jar.load(cookie or '')
            token=jar['camera_session'].value
        except (KeyError,ValueError):return False
        with self.lock:return self.sessions.get(token,0)>time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup();self.connection.settimeout(10)

    def log_message(self,*_):pass  # Never log cookies, phone URLs or login bodies.

    def reply(self,code,body=b'',kind='text/html; charset=utf-8',cookie=None):
        if isinstance(body,str):body=body.encode()
        self.send_response(code)
        self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer');self.send_header('X-Frame-Options','DENY')
        if cookie:self.send_header('Set-Cookie',cookie)
        self.end_headers();self.wfile.write(body)

    def cookie(self,token,age=28800):
        return f'camera_session={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={age}'+('; Secure' if self.server.secure else '')

    def do_GET(self):
        path=urlsplit(self.path).path
        authorized=self.server.authorized(self.headers.get('Cookie'))
        if path=='/':self.reply(200,VIEWER if authorized else LOGIN);return
        if path not in ('/status','/stream'):self.reply(404,'Not found');return
        if not authorized:self.reply(401,'Password required');return
        if path=='/status':
            d=self.server.camera.diagnostics
            live=bool(d['connected'] and d['latest_age_s'] is not None and d['latest_age_s']<=1.)
            self.reply(200,json.dumps({'live':live}),'application/json');return
        if not self.server.stream_slots.acquire(blocking=False):self.reply(503,'Viewer limit reached');return
        try:
            try:frame=self.server.camera.read(timeout=3,max_age=1.)
            except (TimeoutError,RuntimeError):self.reply(503,'Phone offline');return
            self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers()
            self.connection.settimeout(5)
            while not self.server.stopping.is_set() and self.server.authorized(self.headers.get('Cookie')):
                ok,jpeg=cv2.imencode('.jpg',frame.bgr,[cv2.IMWRITE_JPEG_QUALITY,80])
                if not ok:break
                data=jpeg.tobytes()
                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n');self.wfile.flush()
                frame=self.server.camera.read(timeout=2,max_age=1.,after_id=frame.frame_id)
        except (OSError,TimeoutError,RuntimeError):pass
        finally:self.server.stream_slots.release()

    def do_POST(self):
        path=urlsplit(self.path).path
        origin=self.headers.get('Origin')
        if origin and urlsplit(origin).netloc!=self.headers.get('Host'):
            self.reply(403,'Origin rejected');return
        if path not in ('/login','/logout'):self.reply(404,'Not found');return
        if path=='/logout':
            try:
                jar=SimpleCookie();jar.load(self.headers.get('Cookie',''))
                with self.server.lock:self.server.sessions.pop(jar['camera_session'].value,None)
            except (KeyError,ValueError):pass
            self.reply(200,LOGIN,cookie=self.cookie('',0));return
        try:length=int(self.headers.get('Content-Length','0'))
        except ValueError:self.reply(400,'Invalid request');return
        if not 0<length<=2048:self.reply(400,'Invalid request');return
        if self.headers.get_content_type()!='application/x-www-form-urlencoded':self.reply(415,'Use the login form');return
        # The loopback listener is reached only through our local cloudflared.
        identity=self.headers.get('CF-Connecting-IP') or self.client_address[0]
        now=time.monotonic()
        with self.server.lock:
            attempts=[t for t in self.server.failures.get(identity,[]) if now-t<60]
            if len(attempts)>=5:self.reply(429,'Too many attempts; wait one minute');return
            self.server.failures[identity]=attempts+[now]
            self.server.failures.move_to_end(identity)
            while len(self.server.failures)>1024:self.server.failures.popitem(last=False)
        try:password=parse_qs(self.rfile.read(length).decode(),max_num_fields=2).get('password',[''])[0]
        except (ValueError,UnicodeError):self.reply(400,'Invalid form');return
        if len(password)>256:self.reply(403,'Incorrect password');return
        candidate=hashlib.pbkdf2_hmac('sha256',password.encode(),self.server.salt,200000)
        if not hmac.compare_digest(candidate,self.server.password_hash):self.reply(403,'Incorrect password');return
        token=secrets.token_urlsafe(32)
        with self.server.lock:
            self.server.sessions[token]=now+28800
            while len(self.server.sessions)>256:self.server.sessions.popitem(last=False)
            self.server.failures.pop(identity,None)
        self.reply(200,VIEWER,cookie=self.cookie(token))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url-file',type=Path,default=DEFAULT_URL_FILE)
    parser.add_argument('--password-file',type=Path,default=STATE/'password')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--local',action='store_true',help='Local HTTP only, for testing without a public tunnel')
    args=parser.parse_args()
    def interrupted(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    password=args.password_file.read_text().strip()
    camera=PhoneCamera(url_file=args.url_file)
    server=ShareServer(password,camera,port=args.port,secure=not args.local)
    camera.start();thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    process=None
    try:
        if args.local:
            print(f'Local viewer: http://127.0.0.1:{server.server_port}',flush=True)
        else:
            executable=shutil.which('cloudflared')
            if not executable:raise RuntimeError('cloudflared is required for public sharing')
            STATE.mkdir(mode=0o700,exist_ok=True)
            process=subprocess.Popen([executable,'tunnel','--no-autoupdate','--protocol','http2','--url',f'http://127.0.0.1:{server.server_port}'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in process.stdout:
                with (STATE/'tunnel.log').open('a') as log:log.write(line)
                match=re.search(r'https://[a-z0-9-]+\.trycloudflare\.com',line)
                if match:
                    (STATE/'public_url.txt').write_text(match[0]+'\n')
                    print('Public camera link: '+match[0],flush=True)
            raise RuntimeError('Public tunnel exited')
        while True:time.sleep(1)
    except KeyboardInterrupt:pass
    finally:
        if process:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        server.stopping.set();server.shutdown();server.server_close();camera.close()


if __name__=='__main__':main()
