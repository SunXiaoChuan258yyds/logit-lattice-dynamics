"""Recover an official safetensors archive via a smaller verified serialization."""
import hashlib
import json
import struct

import numpy as np


def recover(packed_path, canonical_header, output_path, expected_sha):
    import torch
    if packed_path.suffix==".safetensors":
        from safetensors.torch import load_file
        weights=load_file(str(packed_path),device="cpu")
    else:
        # The caller first checks the official LFS SHA of this alternative transport.
        weights=torch.load(packed_path,map_location="cpu",weights_only=True)
    count=struct.unpack("<Q",canonical_header[:8])[0]
    header=canonical_header[:8+count]
    fields=json.loads(header[8:])
    fields.pop("__metadata__",None)
    dtypes={"F16":np.float16,"F32":np.float32,"F64":np.float64,"I64":np.int64,
            "I32":np.int32,"I16":np.int16,"I8":np.int8,"U8":np.uint8,"BOOL":np.bool_}
    ordered=sorted(fields.items(),key=lambda item:item[1]["data_offsets"][0])
    target=output_path.with_suffix(".reconstructed")
    output_path.parent.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256()
    with target.open("wb") as f:
        f.write(header)
        sha.update(header)
        for name,field in ordered:
            tensor=weights[name].detach().cpu().numpy()
            if list(tensor.shape)!=field["shape"]:
                raise ValueError(f"Shape mismatch for {name}")
            payload=np.asarray(tensor,dtype=dtypes[field["dtype"]],order="C").tobytes()
            lo,hi=field["data_offsets"]
            if len(payload)!=hi-lo or f.tell()!=len(header)+lo:
                raise ValueError(f"Offset mismatch for {name}")
            f.write(payload)
            sha.update(payload)
    if sha.hexdigest()!=expected_sha:
        raise ValueError("Reconstructed bytes differ from official safetensors SHA-256")
    target.replace(output_path)

