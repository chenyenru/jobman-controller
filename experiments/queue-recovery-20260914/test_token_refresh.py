import types,unittest
from unittest.mock import patch
import recover_v6e32 as m


def response(code,body=None):
 return types.SimpleNamespace(status_code=code,ok=200<=code<300,text='x',json=lambda:body or {})


def client(codes):
 c=types.SimpleNamespace(token_deadline=0,tokens=[])
 c.session=types.SimpleNamespace(headers={},request=lambda *a,**k:response(codes.pop(0),{'ok':True}))
 c.refresh_token=types.MethodType(m.Recovery.refresh_token,c)
 c.api=types.MethodType(m.Recovery.api,c)
 return c


class TokenRefresh(unittest.TestCase):
 def setUp(self):
  self.issued=[]
  def run(args,**kw):
   self.issued.append(1);return types.SimpleNamespace(stdout='tok%d\n'%len(self.issued))
  p=patch.object(m.subprocess,'run',run);p.start();self.addCleanup(p.stop)

 def test_expired_token_is_refreshed_and_request_retried(self):
  c=client([401,200])
  self.assertEqual(c.api('POST','x'),{'ok':True});self.assertEqual(len(self.issued),2)
  self.assertEqual(c.session.headers['Authorization'],'Bearer tok2')

 def test_second_401_still_raises(self):
  with self.assertRaises(RuntimeError):client([401,401]).api('GET','x')

 def test_token_reused_within_its_window(self):
  c=client([200,200]);c.api('GET','a');c.api('GET','b');self.assertEqual(len(self.issued),1)

 def test_window_is_short(self):
  c=client([200]);c.api('GET','a');self.assertLessEqual(c.token_deadline-m.time.time(),601)

 def test_not_found_still_none(self):
  self.assertIsNone(client([404]).api('GET','x'))


if __name__=='__main__':unittest.main()
