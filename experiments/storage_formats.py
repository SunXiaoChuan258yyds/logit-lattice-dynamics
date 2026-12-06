"""Physical cache layouts, score measurements and pre-encoding error envelopes."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch

from finite_center import exponential_remainder, fixed_center, probabilities, range_upper
from storage_logits import CACHE, MANIFESTS, OUT, digest, file_sha, write_json

FORMATS = ('u4_64', 'e4m3fn', 'i8', 'bf16', 'f32')


def ceil_f32(values):
    nearest = np.asarray(values, dtype=np.float32)
    return np.where(nearest.astype(np.float64) < values, np.nextafter(nearest, np.float32(np.inf)), nearest)


def half_ulp(values, bits, subnormal):
    magnitude = np.abs(values)
    _, exponent = np.frexp(magnitude)
    return np.where(magnitude == 0, 0., np.exp2(np.maximum(exponent-2-bits, subnormal-1).astype(float)))


def layout(name, y):
    """Prepare grid from FP32-centered values, without rounding to its code points."""
    k = len(y)
    if name == 'u4_64':
        padding = (-k) % 64
        block = np.pad(y, (0,padding), mode='edge').reshape(-1,64)
        lo = block.min(axis=1).astype('<f4')
        scale = ceil_f32((block.max(axis=1)-lo.astype(float))/15).astype('<f4')
        radius = np.where(block == lo[:,None], 0., scale.astype(float)[:,None]/2)
        return (block,lo,scale), radius.ravel()[:k]
    maximum = np.abs(y).max()
    if name == 'i8':
        scale = ceil_f32(np.asarray(maximum/127)).item()
        return scale, np.where(y == 0, 0., scale/2)
    if name == 'e4m3fn':
        exponent = int(np.ceil(np.log2(maximum/448))) if maximum else 0
        scaled = np.ldexp(y, -exponent)
        if np.abs(scaled).max() > 448 or np.any(scaled.astype(np.float32).astype(float) != scaled):
            raise ValueError('FP8 scaling requires finite, exactly scaled FP32 inputs')
        return (scaled,exponent), np.ldexp(half_ulp(scaled,3,-9),exponent)
    if name == 'bf16':
        return None, half_ulp(y,7,-133)
    raise ValueError(name)


def roundtrip(name, y, setup):
    """Round, serialize tag/metadata/codes and reconstruct the logits from these bytes."""
    k = len(y)
    tag = bytes([FORMATS.index(name)])
    if name == 'u4_64':
        block,lo,scale = setup
        steps = np.where(scale == 0, 1., scale.astype(float))
        codes = np.rint((block-lo.astype(float)[:,None])/steps[:,None]).clip(0,15).astype(np.uint8).ravel()[:k]
        nib = np.pad(codes, (0,k%2))
        packed = tag+np.stack((lo,scale),axis=-1).astype('<f4').tobytes()+(nib[::2] | nib[1::2]<<4).tobytes()
        groups = (k+63)//64
        meta = np.frombuffer(packed,dtype='<f4',count=2*groups,offset=1).reshape(-1,2).astype(float)
        pairs = np.frombuffer(packed, dtype=np.uint8,offset=1+groups*8)
        unpacked = np.stack((pairs & 15,pairs>>4),axis=-1).ravel()[:k]
        decoded = np.repeat(meta[:,0],64)[:k] + np.repeat(meta[:,1],64)[:k]*unpacked
    elif name == 'i8':
        codes = np.rint(y/(setup or 1.)).clip(-127,127).astype(np.int8)
        packed = tag+struct.pack('<f',setup)+codes.tobytes()
        decoded = np.frombuffer(packed,dtype=np.int8,offset=5).astype(float)*struct.unpack_from('<f',packed,1)[0]
    elif name == 'e4m3fn':
        scaled, exponent = setup
        code = torch.from_numpy(scaled.astype(np.float32)).cuda().to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
        packed = tag+struct.pack('<h',exponent)+code.tobytes()
        restored = torch.from_numpy(np.frombuffer(packed,dtype=np.uint8,offset=3).copy()).cuda().view(torch.float8_e4m3fn)
        decoded = np.ldexp(restored.float().cpu().numpy().astype(float),struct.unpack_from('<h',packed,1)[0])
    elif name == 'bf16':
        code = torch.from_numpy(y.astype(np.float32)).cuda().bfloat16().view(torch.int16).cpu().numpy()
        packed = tag+code.astype('<i2').tobytes()
        restored = torch.from_numpy(np.frombuffer(packed,dtype='<i2',offset=1).copy()).cuda().view(torch.bfloat16)
        decoded = restored.float().cpu().numpy().astype(float)
    else:
        packed = tag+y.astype('<f4').tobytes()
        decoded = np.frombuffer(packed,dtype='<f4',offset=1).astype(float)
    if not np.isfinite(decoded).all():
        raise ValueError('Nonfinite decoded row')
    return decoded, len(packed)


def timed(func, *args):
    start = time.perf_counter_ns()
    result = func(*args)
    return result, (time.perf_counter_ns()-start)*1e-6


def actual(p, error, label):
    mean = np.sum(p*error)
    divergence = np.log1p(np.sum(p*exponential_remainder(error-mean)))
    return float(divergence), float(divergence+mean-error[label])


def measurements(z, label):
    z = z.astype(float)
    p = probabilities(z)
    center = float(np.float32(np.sum(p*z)))
    centered = z-center
    y = centered.astype(np.float32).astype(float)
    subtract_error = np.abs(y-centered)
    for name in FORMATS:
        if name == 'f32':
            (decoded,size), codec_ms = timed(roundtrip,name,z,None)
            if not np.array_equal(decoded,z):
                raise ValueError('FP32 fallback did not roundtrip')
            yield dict(format=name, nbytes=size, vocabulary=len(z), kl=0., hard=0., lower=0., scan=0.,
                       tangent=0., taylor=0., range=0., uniform=0., radius_excess=0., bound_excess=0.,
                       prep_ms=0., codec_ms=codec_ms, kl_ms=0., scan_ms=0., tangent_ms=0., range_ms=0.)
            continue
        (setup,grid), prep_ms = timed(layout,name,y)
        t = grid+subtract_error
        (decoded,size), codec_ms = timed(roundtrip,name,y,setup)
        error = decoded-centered
        (kl,hard), kl_ms = timed(actual,p,error,label)
        bounds, scan_ms = timed(fixed_center,p,t)
        tangent, tan_ms = timed(lambda: np.sum(p*exponential_remainder(t)))
        specht, range_ms = timed(range_upper,t)
        moment = np.sum(p*t*t)
        taylor = .5*np.exp(2*t.max())*moment
        radius_excess = float((np.abs(error)-t).max())
        bound_excess = kl-min(bounds.upper,tangent,taylor,specht)
        if radius_excess > 1e-10 or bound_excess > 1e-10 or bounds.lower > bounds.upper+1e-10:
            raise ValueError(f'Coverage failure {name}: {radius_excess}, {bound_excess}')
        yield dict(format=name,nbytes=size,vocabulary=len(z),kl=kl,hard=hard,lower=bounds.lower,scan=bounds.upper,
                   tangent=tangent,taylor=taylor,range=specht,uniform=moment/6,radius_excess=radius_excess,
                   bound_excess=bound_excess,prep_ms=prep_ms,codec_ms=codec_ms,kl_ms=kl_ms,scan_ms=scan_ms,
                   tangent_ms=tan_ms,range_ms=range_ms)


def run(model):
    data = np.load(CACHE / f'storage-{model}.npz',allow_pickle=False)
    manifest = json.loads((OUT / f'{model}-run.json').read_text(encoding='utf8'))
    scores = data['scores']
    if digest(scores.tobytes()) != manifest['clean_scores_sha256']:
        raise ValueError('FP32 input digest mismatch')
    labels, positions = data['target'],data['position']
    dest = OUT / f'{model}-rows.csv.gz'
    tmp = dest.with_suffix('.part')
    start = time.perf_counter()
    with tmp.open('wb') as file, gzip.GzipFile(fileobj=file,mode='wb',mtime=0,filename='') as gz, \
            io.TextIOWrapper(gz,encoding='utf8',newline='') as stream:
        writer = None
        for i,key in enumerate(data['article_id']):
            for j,position in enumerate(positions):
                for values in measurements(scores[i,j],labels[i,j]):
                    row = dict(article_id=str(key),position=int(position),**values)
                    if writer is None:
                        writer = csv.DictWriter(stream,fieldnames=list(row),lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
    tmp.replace(dest)
    write_json(OUT / f'{model}-storage.json',dict(rows_sha256=file_sha(dest),
          rows=int(scores.shape[0]*scores.shape[1]),candidates=list(FORMATS),
          elapsed_seconds=time.perf_counter()-start,numpy=np.__version__,torch=str(torch.__version__),
          cuda=torch.version.cuda,device=torch.cuda.get_device_name()))
    print('scored', model, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', nargs='+', choices=MANIFESTS, default=list(MANIFESTS))
    args = ap.parse_args()
    torch.set_num_threads(2)
    for model in args.models:
        run(model)
