"""Physical readers and compact integer/rational and native KLD evaluation."""
from fractions import Fraction as F
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import struct
import zlib

from compiled import HERE,V,np
from plan import HERE as STUDY, RAW, MENUS
from predict import FAMILY,as_fraction
from wire import HEADER,FRAME
from writer import ROW,MASS_UNIT,Q
from certificate import GAMMA,error_terms,guard,interval,row_stats
FRAME_PREFIX=struct.Struct("<8s4sIII32s")
NATIVE_HEADER=struct.Struct("<I")

def unpack_count(data,chunk,positions,source,dll):
    if sha256(data[:-32]).digest()!=data[-32:]:raise ValueError("Bad count checksum")
    magic,style,q,nframes=HEADER.unpack_from(data);i=HEADER.size
    marque,v,c,n,oid=FRAME.unpack_from(data,i);i+=FRAME.size
    if (magic,style,q,nframes,marque,v,c,n,oid.hex())!=(b"QCERT001",0,Q,1,b"BPC1",V,chunk,len(positions),source):
        raise ValueError("Unexpected registered count frame")
    pairs=[struct.unpack_from("<II",data,i+8*k) for k in range(n)];i+=8*n
    if [j for j,_ in pairs]!=positions or any(t>=v for _,t in pairs):raise ValueError("Different source coordinates")
    out=[]
    for j,t in pairs:
        length,=struct.unpack_from("<I",data,i);i+=4
        m,nnz,mode=ROW.unpack_from(data,i);raw=zlib.decompress(data[i+ROW.size:i+length]);i+=length
        if nnz>v:raise ValueError("Too many nonzero entries")
        if mode==0:
            ids=np.empty(nnz,"<i4");values=np.empty(nnz,"<u4");r=np.frombuffer(raw,"u1")
            if not dll.decode_counts(r.ctypes.data,len(r),nnz,v,ids.ctypes.data,values.ctypes.data):
                raise ValueError("Bad ordered count payload")
        elif mode==1:
            dense=np.frombuffer(raw,"u1").reshape(4,v).T.copy().view("<u4").ravel()
            ids=np.flatnonzero(dense).astype("<i4");values=dense[ids]
            if len(ids)!=nnz:raise ValueError("Bad dense count")
        else:raise ValueError("Bad count mode")
        out.append(((t,source,m,ids,values,mode),int(values.sum(dtype="<u8"))))
    if i+36!=len(data):raise ValueError("Unframed count payload")
    return out,struct.unpack_from("<f",data,i)[0]

def attrs(z,grid,dll,crt):
    out=np.empty(3,"<f4")
    d=dll.candidate(V,z.ctypes.data,crt.expf,crt.log,int(grid),out.ctypes.data)
    if d<0:raise ValueError("Non-finite candidate")
    return (d,*map(float,out))

def si128(a,b):
    n=int(a)|(int(b)<<64)
    return n-(1<<128) if n>>127 else n

def calculate(rows,endpoint,arrays,js,menus,public,archive_size,dll,crt):
    n=len(js);acc={};fallbacks=0
    for i,(row,num) in enumerate(rows):
        mass=F(row[2],MASS_UNIT);ids,counts=row[3:5]
        aa={key:attrs(z[i],True,dll,crt) for key,z in arrays.items()}
        bounds={key:error_terms(endpoint,lo,hi,c,mass,V) for key,(_,lo,hi,c) in aa.items()}
        for idx in menus:
            for a,b in combinations(MENUS[idx],2):
                za,zb=arrays[a][i],arrays[b][i]
                da,la,ha,ca=aa[a];db,lb,hb,cb=aa[b];d=max(da,db)
                if d>=61 or max(abs(x) for x in (la,ha,lb,hb))*(1<<d)>2**60:
                    result,eps,absolute=row_stats(za,zb,row,V,endpoint,lambda z:ca if z is za else cb)
                    point,w=result["vocabulary_mean"];fallbacks+=1
                else:
                    buf=np.empty(7,"<u8")
                    dll.contrast(V,za.ctypes.data,zb.ctypes.data,d,len(ids),ids.ctypes.data,counts.ctypes.data,buf.ctypes.data)
                    total=F(si128(buf[0],buf[1]),1<<d);paid=F(si128(buf[2],buf[3]),1<<d)
                    squares=F(int(buf[4])+(int(buf[5])<<64)+(int(buf[6])<<128),1<<(2*d))
                    center=total/V
                    point=mass*(F(ca)-F(cb)+center)+(paid-num*center)/Q;w=squares-total*center
                    assert w>=0
                    eps=bounds[a][0]+bounds[b][0];absolute=bounds[a][1]+bounds[b][1]
                old=acc.get((a,b),(F(0),F(0),F(0)))
                acc[a,b]=old[0]+point,old[1]+w,old[2]+eps+guard(n+2)*absolute
    contrasts={}
    for (a,b),(point,w,eps) in acc.items():
        ci=interval(point/n,w,eps/n,n,FAMILY)
        contrasts[a,b]=(point/n,as_fraction(ci["lower"]),as_fraction(ci["upper"]),eps/n)
    answers={}
    for idx in menus:
        menu=MENUS[idx];base=public[idx];root=menu[0]
        scores={a:(F(0) if a==root else -contrasts[root,a][0]) for a in menu}
        chosen=min(menu,key=lambda a:(scores[a],a))
        def upper(k):
            if k==chosen:return F(0)
            return contrasts[chosen,k][2] if (chosen,k) in contrasts else -contrasts[k,chosen][1]
        worst=max(upper(k) for k in menu if k!=chosen)
        answers[str(idx)]=chosen if chosen!=base and archive_size<=2**19 and worst<GAMMA and upper(base)<-GAMMA else base
    return answers,{a+"/"+b:[str(x) for x in v] for (a,b),v in contrasts.items()},fallbacks

def extract(row,dll,crt,buffers):
    codes=np.frombuffer(row,"<u2",count=V,offset=8);scale,minimum=struct.unpack_from("<ff",row)
    ids,lp,p=buffers
    n=dll.extract_native(V,codes.ctypes.data,scale,minimum,crt.expf,ids.ctypes.data,lp.ctypes.data,p.ctypes.data)
    return tuple(b[:n] for b in buffers)

def buffers():
    return np.empty(V,"<i4"),np.empty(V,"<f4"),np.empty(V,"<f4")

def sparse_record(blob,c,js,targets,source,dll,crt):
    out=bytearray(FRAME_PREFIX.pack(b"KSPARSE1",b"BPC1",V,c,len(js),bytes.fromhex(source)))
    out.extend(b"".join(struct.pack("<II",j,t) for j,t in zip(js,targets)));buf=buffers()
    for i in range(len(js)):
        row=memoryview(blob)[496648*i:496648*(i+1)]
        ids,lp,p=extract(row,dll,crt,buf)
        if 4+12*len(ids)>len(row):
            out.extend(NATIVE_HEADER.pack(0xffffffff));out.extend(row)
        else:
            out.extend(NATIVE_HEADER.pack(len(ids)))
            for x in (ids,lp,p):out.extend(x.tobytes())
    out.extend(sha256(out).digest());return out

def active_rows(blob,mode,c,js,targets,source,dll,crt):
    buf=buffers()
    if mode=="B":
        if len(blob)!=len(js)*496648:raise ValueError("Wrong literal length")
        for i in range(len(js)):yield extract(memoryview(blob)[496648*i:496648*(i+1)],dll,crt,buf)
        return
    if sha256(blob[:-32]).digest()!=blob[-32:]:raise ValueError("Bad compact native checksum")
    tag,m,v,ident,n,oid=FRAME_PREFIX.unpack_from(blob)
    if (tag,m,v,ident,n,oid.hex())!=(b"KSPARSE1",b"BPC1",V,c,len(js),source):raise ValueError("Unexpected archived native frame")
    i=FRAME_PREFIX.size
    for j,t in zip(js,targets):
        if struct.unpack_from("<II",blob,i)!=(j,t):raise ValueError("Different target or position")
        i+=8
    for _ in js:
        k,=NATIVE_HEADER.unpack_from(blob,i);i+=4
        if k==0xffffffff:
            yield extract(memoryview(blob)[i:i+496648],dll,crt,buf);i+=496648
        else:
            if k>V:raise ValueError("Invalid active count")
            x=[np.frombuffer(blob,dtype,count=k,offset=i+off*4*k) for off,dtype in enumerate(("<i4","<f4","<f4"))]
            if k and (x[0][0]<0 or x[0][-1]>=V or np.any(x[0][1:]<=x[0][:-1])):raise ValueError("Invalid active order")
            i+=12*k;yield x
    if i+32!=len(blob):raise ValueError("Unframed active payload")

def native(rows,arrays,menus,dll,crt):
    result={name:[] for name in arrays}
    for i,(ids,lp,p) in enumerate(rows):
        for name,z in arrays.items():
            row=z[i];norm=attrs(row,False,dll,crt)[3]
            kld=dll.exact_kld(len(ids),ids.ctypes.data,lp.ctypes.data,p.ctypes.data,row.ctypes.data,norm)
            result[name].append(kld)
    choices={str(idx):min(MENUS[idx],key=lambda a:(sum(map(F,result[a])),a)) for idx in menus}
    return choices,result
