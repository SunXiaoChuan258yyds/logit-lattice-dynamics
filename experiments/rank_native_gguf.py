"""Read tensor offsets and audit tied output-head bytes in the native-ranking GGUFs."""
import hashlib
import math
import struct

import numpy as np


def digest_file(path, offset=0, count=None):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        f.seek(offset)
        for chunk in iter(lambda: f.read(1 << 20 if count is None else min(1 << 20, count)), b''):
            digest.update(chunk)
            if count is not None:
                count -= len(chunk)
    if count not in (None, 0):
        raise ValueError('Truncated tensor data')
    return digest.hexdigest()


def inspect(path, *, tensor_table=False, header_only=False):
    scalar = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
    with path.open('rb') as f:
        def number(fmt):
            return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]

        def string():
            return f.read(number('Q')).decode('utf8')

        def metadata(kind):
            if kind == 8:
                return string()
            if kind == 9:
                item, n = number('I'), number('Q')
                if item == 8:
                    for _ in range(n):
                        f.seek(number('Q'), 1)
                else:
                    f.seek(n * struct.calcsize('<'+scalar[item]), 1)
                return None
            return number(scalar[kind])

        if f.read(4) != b'GGUF' or number('I') != 3:
            raise ValueError('Expected GGUF v3')
        nt, nk = number('Q'), number('Q')
        values = {}
        tokenizer_hash = hashlib.sha256()
        for _ in range(nk):
            start = f.tell()
            key = string()
            values[key] = metadata(number('I'))
            if key.startswith('tokenizer.'):
                end = f.tell()
                f.seek(start)
                tokenizer_hash.update(f.read(end-start))
        tensors = {}
        for _ in range(nt):
            name = string()
            shape = tuple(number('Q') for _ in range(number('I')))[::-1]
            tensors[name] = (shape, number('I'), number('Q'))
        alignment = values.get('general.alignment', 32)
        base = (f.tell()+alignment-1)//alignment*alignment
    counts = {}
    for _, kind, _ in tensors.values():
        counts[str(kind)] = counts.get(str(kind), 0) + 1
    header = dict(tokenizer_sha256=tokenizer_hash.hexdigest(), tensors=nt, tensor_types=dict(sorted(counts.items(), key=lambda item: int(item[0]))))
    if header_only:
        return header
    key = 'output.weight' if 'output.weight' in tensors else 'token_embd.weight'
    shape, dtype, relative = tensors[key]
    # (elements per block, stored bytes); these are the types the frozen panel can emit.
    types = {0:('F32',1,4), 1:('F16',1,2), 2:('Q4_0',32,18), 3:('Q4_1',32,20),
             6:('Q5_0',32,22), 7:('Q5_1',32,24), 8:('Q8_0',32,34), 30:('BF16',1,2),
             14:('Q6_K',256,210), 12:('Q4_K',256,144)}
    if tensor_table:
        table={}
        for name,(tensor_shape,tensor_kind,start) in tensors.items():
            label,size,bytes_per=types[tensor_kind]
            count=math.prod(tensor_shape)//size*bytes_per
            table[name]=dict(shape=tensor_shape,type=label,offset=base+start,bytes=count,
                             sha256=digest_file(path,base+start,count))
        return table
    label, block, per_block = types[dtype]
    n = math.prod(shape)//block*per_block
    offset = base + relative
    return dict(tensor=key, tied=('output.weight' not in tensors), shape=list(shape),
                type=label, dtype='bf16_le' if label=='BF16' else label, offset=offset, bytes=n,
                sha256=digest_file(path,offset,n), file=path.name,
                **header)


def load_head(path, head):
    if head['dtype'] != 'bf16_le':
        raise ValueError('Expected the BF16 reference head')
    raw = np.memmap(path, mode='r', offset=head['offset'], shape=tuple(head['shape']), dtype='<u2')
    return (raw.astype(np.uint32) << 16).view(np.float32)
