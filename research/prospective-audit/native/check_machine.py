"""Locate b13032's writer arithmetic in the official PE image by its rounding constants."""
from pathlib import Path
import json
import struct
import capstone
import pefile
from capstone.x86 import X86_OP_MEM, X86_REG_RIP

import argparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--dll',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
pe=pefile.PE(str(args.dll))
text=next(s for s in pe.sections if s.Name.rstrip(b'\0')==b'.text')
base=pe.OPTIONAL_HEADER.ImageBase
mapping={}
for s in pe.sections:
    if s.Name.rstrip(b'\0')!=b'.rdata':continue
    data=s.get_data()
    for value in [65535.,12582912.,16.]:
        needle=struct.pack('<f',value)
        for i in range(0,len(data)-3,4):
            if data[i:i+4]==needle: mapping[base+s.VirtualAddress+i]=value
md=capstone.Cs(capstone.CS_ARCH_X86,capstone.CS_MODE_64)
md.detail=True; md.skipdata=True
found=[]
for func in pe.DIRECTORY_ENTRY_EXCEPTION:
    start,end=func.struct.BeginAddress,func.struct.EndAddress
    if not text.VirtualAddress<=start<text.VirtualAddress+text.Misc_VirtualSize: continue
    seq=list(md.disasm(pe.get_data(start,end-start),base+start))
    hits=[]
    for i,ins in enumerate(seq):
        if not ins.id:continue
        for op in ins.operands:
            if op.type==X86_OP_MEM and op.mem.base==X86_REG_RIP:
                ref=op.mem.disp+ins.address+ins.size
                if ref in mapping:
                    hits.append((i,mapping[ref]))
    if not any(k==65535. for _,k in hits) or not any(k==12582912. for _,k in hits):continue
    result={'begin_rva':hex(start),'end_rva':hex(end),'constants':hits,
            'ops':[f'{s.address-base:08x} {s.mnemonic} {s.op_str}' for s in seq if s.id]}
    found.append(result)
args.output.write_text(json.dumps(found,indent=2));print([(x['begin_rva'],x['end_rva']) for x in found])
