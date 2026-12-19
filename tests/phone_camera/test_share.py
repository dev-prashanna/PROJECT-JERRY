import http.client
from http.cookies import SimpleCookie
import threading
import unittest
from types import SimpleNamespace
from urllib.parse import urlencode
import numpy as np
from phone_camera.share import ShareServer


class Camera:
    diagnostics={'connected':True,'latest_age_s':.05,'last_error':'private source URL'}
    def read(self,**kwargs):
        if kwargs.get('after_id'):raise TimeoutError('source disconnected')
        return SimpleNamespace(frame_id=1,bgr=np.zeros((20,30,3),np.uint8))


class ShareTests(unittest.TestCase):
    def setUp(self):
        self.server=ShareServer('chosen-password',Camera(),port=0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def tearDown(self):
        self.server.stopping.set();self.server.shutdown();self.server.server_close();self.thread.join(2)
    def request(self,path,method='GET',password=None,cookie=None,origin=None):
        client=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=3)
        headers={};body=None
        if password is not None:body=urlencode({'password':password});headers['Content-Type']='application/x-www-form-urlencoded'
        if cookie:headers['Cookie']=cookie
        if origin:headers['Origin']=origin
        client.request(method,path,body,headers);r=client.getresponse();out=(r.status,dict(r.getheaders()),r.read());client.close();return out
    def login(self):
        code,headers,body=self.request('/login','POST','chosen-password')
        self.assertEqual(code,200)
        self.assertIn('Secure',headers['Set-Cookie']);self.assertIn('HttpOnly',headers['Set-Cookie'])
        jar=SimpleCookie();jar.load(headers['Set-Cookie'])
        return 'camera_session='+jar['camera_session'].value
    def test_video_and_status_require_password_and_controls_are_not_exposed(self):
        self.assertIn(b'Password',self.request('/')[2])
        for path in ['/stream','/status']:self.assertEqual(self.request(path)[0],401)
        for path in ['/torch','/gps','/audio','/face']:
            self.assertEqual(self.request(path,'POST')[0],404)
        self.assertEqual(self.request('/login','POST','wrong')[0],403)
    def test_authenticated_video_is_jpeg_and_status_redacts_source(self):
        cookie=self.login()
        code,_,body=self.request('/status',cookie=cookie)
        self.assertEqual(code,200);self.assertEqual(body,b'{"live": true}')
        code,headers,body=self.request('/stream',cookie=cookie)
        self.assertEqual(code,200);self.assertIn('multipart',headers['Content-Type'])
        self.assertIn(b'\xff\xd8',body)
        self.assertNotIn(b'private',body)
    def test_logout_revokes_cookie_and_forgery_does_not_authorize(self):
        cookie=self.login()
        self.assertEqual(self.request('/logout','POST',cookie=cookie)[0],200)
        self.assertEqual(self.request('/status',cookie=cookie)[0],401)
        self.assertEqual(self.request('/status',cookie='camera_session=forged')[0],401)
    def test_login_rate_limit_and_cross_origin_rejection(self):
        self.assertEqual(self.request('/login','POST','chosen-password',origin='https://unrelated.example')[0],403)
        for _ in range(5):self.assertEqual(self.request('/login','POST','wrong')[0],403)
        self.assertEqual(self.request('/login','POST','chosen-password')[0],429)
    def test_expired_session_and_offline_source_do_not_reuse_frames(self):
        cookie=self.login()
        self.server.camera=SimpleNamespace(diagnostics={'connected':False,'latest_age_s':None})
        self.assertEqual(self.request('/status',cookie=cookie)[2],b'{"live": false}')
        with self.server.lock:
            for token in self.server.sessions:self.server.sessions[token]=0
        self.assertEqual(self.request('/stream',cookie=cookie)[0],401)


if __name__=='__main__':unittest.main()
