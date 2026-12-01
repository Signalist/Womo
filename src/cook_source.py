"""Read only named members of the Cook Inlet publisher archives with CRC validation."""
import argparse
import io
import struct
import zipfile
import zlib
from pathlib import Path

import requests


BASE = "https://mhkdr.openei.org/files/440/"
ROOT = Path("data/packet_value/cook_inlet")


def byte_range(url,first,last):
    tag = f"{first}-{last}" if first is not None else f"-{last}"
    with requests.get(url,params={"byte_range":tag},headers={"Range":"bytes="+tag,"Accept-Encoding":"identity"},
                      timeout=(30,120),stream=True) as response:
        if response.status_code!=206:
            raise OSError(f"Source did not provide a byte range: {response.status_code}")
        span,total=response.headers["Content-Range"].split("/")
        start,end=map(int,span.removeprefix("bytes ").split("-"))
        if first is not None and (start,end)!=(first,last):
            raise OSError("Publisher returned a different byte span")
        value=response.content
        if len(value)!=end-start+1:
            raise OSError("Truncated publisher range")
        return value,int(total)


def directory(archive):
    tail,size=byte_range(BASE+archive,None,65536)
    end=tail.rindex(b"PK\x05\x06")
    _,_,_,_,count,central_size,offset,_=struct.unpack_from("<4s4H2IH",tail,end)
    central=tail[offset-(size-len(tail)):end]
    if len(central)!=central_size:
        central,_=byte_range(BASE+archive,offset,offset+central_size-1)
    # A stand-alone central directory lets zipfile parse names and ZIP64 extras.
    trailer=struct.pack("<4s4H2IH",b"PK\x05\x06",0,0,count,count,len(central),0,0)
    with zipfile.ZipFile(io.BytesIO(central+trailer)) as listing:
        return listing.infolist()


def extract(archive,member,output):
    item=next(i for i in directory(archive) if i.filename==member)
    if output.exists() and output.stat().st_size==item.file_size:
        crc=0
        with output.open("rb") as f:
            for chunk in iter(lambda:f.read(2**20),b""): crc=zlib.crc32(chunk,crc)
        if crc==item.CRC: return output
    head,_=byte_range(BASE+archive,item.header_offset,item.header_offset+29)
    if head[:4]!=b"PK\x03\x04": raise ValueError("Invalid member offset")
    name,extra=struct.unpack_from("<HH",head,26)
    start=item.header_offset+30+name+extra
    output.parent.mkdir(exist_ok=True,parents=True)
    temp=output.with_suffix(".part")
    decompress=zlib.decompressobj(-15) if item.compress_type==zipfile.ZIP_DEFLATED else None
    if item.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED): raise ValueError("Unknown ZIP compression")
    crc=0
    with temp.open("wb") as stream:
        for off in range(0,item.compress_size,8*2**20):
            chunk,_=byte_range(BASE+archive,start+off,start+min(off+8*2**20,item.compress_size)-1)
            data=decompress.decompress(chunk) if decompress else chunk
            crc=zlib.crc32(data,crc)
            stream.write(data)
        if decompress:
            data=decompress.flush();stream.write(data);crc=zlib.crc32(data,crc)
            if not decompress.eof: raise ValueError("Incomplete deflate stream")
    if temp.stat().st_size!=item.file_size or crc!=item.CRC: raise ValueError("Size/CRC mismatch")
    temp.replace(output)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("member",nargs="?")
    a=parser.parse_args()
    if a.member:
        path=extract(a.archive,a.member,ROOT/Path(a.member).name)
        print(path,path.stat().st_size)
    else:
        for info in directory(a.archive):print(info.filename,info.file_size,info.compress_size,hex(info.CRC))
