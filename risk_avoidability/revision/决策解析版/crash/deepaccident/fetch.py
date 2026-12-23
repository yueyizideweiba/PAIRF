"""Download only the catalogued label and calibration members of public DeepAccident volumes."""
from pathlib import Path
import requests,struct,gzip,zlib,json,hashlib,time
IDS={4:'1ZcfI7sQoo9zmxYFLrujStwtzc_8NPAcf',8:'1cYHN6KiHzBiRChiUo_hoF8SZyVCXiV6z',10:'1r1nUm_DMu-7-AAe6eelCquHx8fku-dth',11:'1tSR90QIgLLc2-Ycc2J-eAp1Ocq5FbzeJ'}
def get_chunk(base,i,lo,hi,sha):
    cache=base/'cache'/f'{i}_{lo}_{hi}.dat'
    if cache.is_file() and hashlib.sha256(cache.read_bytes()).hexdigest()==sha:return cache.read_bytes()
    url='https://drive.usercontent.google.com/download'
    for n in range(4):
        try:
            r=requests.get(url,params={'id':IDS[i],'export':'download','confirm':'t'},headers={'Range':f'bytes={lo}-{hi}'},timeout=150,stream=True)
            if r.status_code!=206 or not r.headers.get('content-range','').startswith(f'bytes {lo}-{hi}/'):raise ValueError(f'The public archive did not support byte ranges, status {r.status_code}.')
            b=r.content
            if len(b)!=hi-lo+1 or hashlib.sha256(b).hexdigest()!=sha:raise ValueError('Archive range checksum mismatch.')
            cache.parent.mkdir(exist_ok=True)
            cache.write_bytes(b)
            return b
        except (ValueError,requests.RequestException):
            if n==3:raise
            time.sleep(2**n)
def get(base,i):
    cat=gzip.decompress((base/f'{i}.catalog.gz').read_bytes())
    if i in (4,8):(base/f'{i}.catalog').write_bytes(cat)
    for lo,hi,rows in json.loads(cat):
        members=get_chunk(base,i,lo,hi,hashes[f'{i}_{lo}_{hi}.dat'])
        for start,sz,crc,member,compression in rows:
            if Path(member).is_absolute() or '..' in Path(member).parts:raise ValueError(member)
            pos=start-lo
            n,k=struct.unpack_from('<HH',members,pos+26)
            p=pos+30
            if members[pos:pos+4]!=b'PK\x03\x04' or members[p:p+n].decode()!=member:raise ValueError(member)
            p+=n+k
            b=members[p:p+sz]
            if compression==8:b=zlib.decompress(b,-15)
            if zlib.crc32(b)!=crc:raise ValueError('CRC mismatch for '+member)
            dest=base/'raw'/member
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                if dest.read_bytes()!=b:raise RuntimeError('Existing data differ at '+str(dest))
            else:dest.write_bytes(b)
    print(f'Volume {i} verified',flush=True)
if __name__=='__main__':
    hashes=json.loads(Path('chunks.json').read_text())
    for i in IDS:get(Path('confirm') if i<10 else Path('.'),i)
