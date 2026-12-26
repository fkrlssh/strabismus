"""Read AI Hub TS split ZIPs in place. Only the central directory is held in RAM."""
import io
from pathlib import Path
import struct
from typing import NamedTuple
import zipfile
import zlib


class Member(NamedTuple):
    name: str
    offset: int
    compressed: int
    size: int
    crc: int
    method: int


def zip64_offset(extra):
    # TS members are small. Only the local header offset needs a ZIP64 extension.
    stream=io.BytesIO(extra)
    while stream.tell()<len(extra):
        tag,n=struct.unpack('<HH',stream.read(4))
        data=stream.read(n)
        if tag==1:
            return struct.unpack('<Q',data[:8])[0]
    raise zipfile.BadZipFile('Missing ZIP64 offset')


class TSArchive:
    """Supports standalone ZIP or two-part z01 + zip with final-disk directory."""
    def __init__(self,path):
        path=Path(path)
        part=path.with_suffix('.z01')
        self.paths=[part,path] if part.is_file() else [path]
        self.boundary=part.stat().st_size if part.is_file() else 0
        if not self.boundary:
            with zipfile.ZipFile(path) as z:
                self.members=[Member(i.filename,i.header_offset,i.compress_size,i.file_size,
                                     i.CRC,i.compress_type) for i in z.infolist() if not i.is_dir()]
        else:
            self.members=list(self._directory(path))
        self.handles=[]

    def _directory(self,path):
        with path.open('rb') as f:
            f.seek(-22,2)
            sig,disk,cd_disk,_,count,size,offset,comment=struct.unpack('<4s4H2IH',f.read(22))
            if (sig,disk,cd_disk,comment)!=(b'PK\x05\x06',1,1,0):
                raise zipfile.BadZipFile('Expected two TS parts and a final-disk directory')
            if count==65535 or 0xffffffff in (size,offset):
                f.seek(-42,2)
                sig,disk,location,parts=struct.unpack('<4sIQI',f.read(20))
                if (sig,disk,parts)!=(b'PK\x06\x07',1,2):
                    raise zipfile.BadZipFile('Missing ZIP64 locator')
                f.seek(location)
                end=struct.unpack('<4sQ2H2I4Q',f.read(56))
                if end[0]!=b'PK\x06\x06' or end[4:6]!=(1,1):
                    raise zipfile.BadZipFile('Invalid ZIP64 directory')
                count,size,offset=end[-3:]
            if size>256*1024**2 or offset+size>path.stat().st_size:
                raise zipfile.BadZipFile('Invalid directory bounds')
            f.seek(offset)
            data=io.BytesIO(f.read(size))
        for _ in range(count):
            r=struct.unpack(zipfile.structCentralDir,data.read(zipfile.sizeCentralDir))
            if r[0]!=b'PK\x01\x02' or r[15]>1 or 0xffffffff in r[10:12]:
                raise zipfile.BadZipFile('Unexpected central directory entry')
            name=data.read(r[12]).decode('utf-8')
            extra=data.read(r[13])
            data.read(r[14])
            if not name.endswith('/'):
                pos=zip64_offset(extra) if r[18]==0xffffffff else r[18]
                yield Member(name,pos+r[15]*self.boundary,r[10],r[11],r[9],r[6])
        if data.tell()!=size:
            raise zipfile.BadZipFile('Incomplete directory')

    def __enter__(self):
        self.handles=[file.open('rb') for file in self.paths]
        return self

    def __exit__(self,*args):
        for stream in self.handles:
            stream.close()

    def _bytes(self,offset,count):
        data=b''
        if offset<self.boundary:
            n=min(count,self.boundary-offset)
            self.handles[0].seek(offset)
            data=self.handles[0].read(n)
            offset+=n
        if len(data)<count:
            self.handles[-1].seek(offset-self.boundary)
            data+=self.handles[-1].read(count-len(data))
        if len(data)!=count:
            raise zipfile.BadZipFile('Short read')
        return data

    def read(self,m):
        if max(m.compressed,m.size)>64*1024**2 or m.method not in (0,8):
            raise zipfile.BadZipFile('Unexpected compression or size')
        h=struct.unpack('<4s5H3I2H',self._bytes(m.offset,30))
        n,extra=h[-2:]
        if (h[0]!=b'PK\x03\x04' or h[2]&1 or h[3]!=m.method or
                self._bytes(m.offset+30,n)!=m.name.encode('utf-8')):
            raise zipfile.BadZipFile('Invalid TS header')
        blob=self._bytes(m.offset+30+n+extra,m.compressed)
        if m.method==8:
            decoder=zlib.decompressobj(-15)
            blob=decoder.decompress(blob,m.size+1)
            if not decoder.eof:
                raise zipfile.BadZipFile('Incomplete compressed member')
        if len(blob)!=m.size or zlib.crc32(blob)!=m.crc:
            raise zipfile.BadZipFile('Invalid TS member CRC')
        return blob
