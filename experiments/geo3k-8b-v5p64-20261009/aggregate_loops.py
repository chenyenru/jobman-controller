import collections,re,zlib

def loop_signals(text):
 lines=[re.sub(r'\s+',' ',l).strip() for l in re.split(r'[\n.]',text)]
 lines=[l for l in lines if len(l)>=25]
 top=collections.Counter(lines).most_common(1)
 tail=text[-4000:].encode()
 ratio=len(zlib.compress(tail))/max(1,len(tail))
 return (top[0][1] if top else 0),ratio
