"""Read the existing task queue using the installed daemon's Unix WebSocket transport."""
import base64,hashlib,json,os,socket,struct,time
SOCKET='/home/rebecca/.codex/app-server-control/app-server-control.sock'
class Client:
 def __enter__(self):
  self.s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.s.settimeout(15);self.s.connect(SOCKET)
  key=base64.b64encode(os.urandom(16)).decode()
  self.s.sendall(('GET / HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: '+key+'\r\nSec-WebSocket-Version: 13\r\n\r\n').encode())
  h=b''
  while not h.endswith(b'\r\n\r\n'):
   h+=self.exact(1)
   if len(h)>8192:raise RuntimeError('oversize handshake')
  expected=base64.b64encode(hashlib.sha1((key+'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest())
  if not h.startswith(b'HTTP/1.1 101') or expected.lower() not in h.lower():raise RuntimeError('handshake rejected')
  self.call(1,'initialize',{'clientInfo':{'name':'rebecca-tpu-monitor','version':'1.0'},'capabilities':{'experimentalApi':True}})
  self.send({'method':'initialized'})
  return self
 def __exit__(self,*_):self.s.close()
 def exact(self,n):
  b=b''
  while len(b)<n:
   x=self.s.recv(n-len(b))
   if not x:raise RuntimeError('daemon connection closed')
   b+=x
  return b
 def frame(self,b,op=1):
  mask=os.urandom(4);n=len(b)
  h=bytes([0x80|op,0x80|(n if n<126 else 126)])+(struct.pack('!H',n) if n>=126 else b'')
  self.s.sendall(h+mask+bytes(v^mask[i%4] for i,v in enumerate(b)))
 def send(self,d):self.frame(json.dumps(d).encode())
 def recv(self):
  data=b''
  while True:
   a,b=self.exact(2);op=a&15;n=b&127
   if n==126:n=struct.unpack('!H',self.exact(2))[0]
   elif n==127:n=struct.unpack('!Q',self.exact(8))[0]
   if n>4*1024*1024:raise RuntimeError('oversize response')
   mask=self.exact(4) if b&128 else None
   body=self.exact(n)
   if mask:body=bytes(v^mask[i%4] for i,v in enumerate(body))
   if op==8:raise RuntimeError('daemon closed WebSocket')
   if op==9:self.frame(body,10);continue
   if op==10:continue
   if op not in (0,1):raise RuntimeError('unexpected frame')
   data+=body
   if a&128:return json.loads(data)
 def call(self,i,method,params):
  self.send({'id':i,'method':method,'params':params})
  deadline=time.monotonic()+20
  while time.monotonic()<deadline:
   d=self.recv()
   if d.get('id')==i:
    if 'error' in d:raise RuntimeError(json.dumps(d['error']))
    return d['result']
  raise TimeoutError(method)
if __name__=='__main__':
 with Client() as c:
  d=c.call(2,'thread/queue/list',{'threadId':'01a0add8-b6be-7263-90c5-85d9cff8d5da','limit':100})
  print(json.dumps(d,indent=2))
