"""Serialize and reconstruct available-count metadata for the native audit."""

from struct import pack, unpack
import numpy as np


FORMATS=("full","residue","prefix")
COMPLETE_RESIDUE=18%13


def field(count, scheme):
    if scheme=="full":
        return count,5
    label=count%13
    if scheme=="residue":
        return label,4
    # 00 is a leaf. The remaining leaves are 0100 through 1111.
    if label==COMPLETE_RESIDUE:
        return 0,2
    return 4+label-int(label>COMPLETE_RESIDUE),4


def encode(values, scheme):
    counts=np.asarray(values)
    if scheme not in FORMATS:
        raise ValueError("Unknown status framing format.")
    if counts.ndim!=1 or not np.issubdtype(counts.dtype,np.integer) or np.any((counts<0)|(counts>18)):
        raise ValueError("The frame requires a sequence of counts between zero and 18.")
    output=bytearray(pack(">I",len(counts)))
    partial, width, payload_bits=0,0,0
    for count in map(int,counts):
        value, bits=field(count,scheme)
        partial=(partial<<bits)|value
        width+=bits
        payload_bits+=bits
        if width>=8:
            width-=8
            output.append(partial>>width)
            partial&=(1<<width)-1
    if width:
        output.append(partial<<(8-width))
    return bytes(output),payload_bits


def decode(frame, scheme):
    if scheme not in FORMATS or len(frame)<4:
        raise ValueError("Invalid metadata frame.")
    size=unpack(">I",frame[:4])[0]
    payload=frame[4:]
    position=0
    limit=len(payload)*8

    def take(bits):
        nonlocal position
        if position+bits>limit:
            raise ValueError("Incomplete metadata field.")
        value=0
        for i in range(position,position+bits):
            value=(value<<1)|((payload[i//8]>>(7-i%8))&1)
        position+=bits
        return value

    labels=[]
    for _ in range(size):
        if scheme=="full":
            value=take(5)
            if value>18:
                raise ValueError("Count outside the native grid.")
        elif scheme=="residue":
            value=take(4)
            if value>=13:
                raise ValueError("Invalid residue label.")
        else:
            first=take(2)
            if first==0:
                value=COMPLETE_RESIDUE
            else:
                code=(first<<2)+take(2)-4
                value=code+int(code>=COMPLETE_RESIDUE)
        labels.append(value)
    left=limit-position
    if left>=8 or (left and take(left)!=0):
        raise ValueError("Unexpected padding or excess payload.")
    return np.asarray(labels,dtype=np.int64)
