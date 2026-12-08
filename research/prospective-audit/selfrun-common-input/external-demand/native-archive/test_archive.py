"""Cross-check framing, targets, padding and failure atomicity with small independent fixtures."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np
from archive import PREFIX, decode_packet, pack, restore
from build_tool import build


class ArchiveTests(unittest.TestCase):
    def test_two_odd_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); source=base/"source"; packet=base/"archive"; output=base/"output"
            # Context=5: score positions 2 and 3 against target tokens 3 and 4.
            tokens=[0,0,0,2,3, 4,4,4,1,0]
            pre=struct.pack("<8sIii10i",b"_logits_",5,5,2,*tokens)
            # log values [-20,-19,-18,-17,-10]; only the last is active.
            original_words=[0,1,2,3,10,0xface]
            row=lambda words:struct.pack("<ff6H",1.,-20.,*words)
            native=pre+row(original_words)*4
            source.write_bytes(native)
            for mode in ("lossless","effective"):
                a=pack(source,packet,mode)
                b=restore(packet,output)
                self.assertEqual(a,b)
                expected=bytearray(pre)
                for t in [2,3,1,0]:
                    if mode=="lossless":
                        expected.extend(row(original_words))
                    else:
                        codes=[0,0,0,0,10,0xface];codes[t]=original_words[t]
                        expected.extend(row(codes))
                self.assertEqual(output.read_bytes(),expected)
                self.assertEqual(a["archive_bytes"],packet.stat().st_size)
            def rejected(src,dst,action):
                dst.write_bytes(b"previous valid output")
                with self.assertRaises((ValueError,zlib.error)):
                    action(src,dst)
                self.assertEqual(dst.read_bytes(),b"previous valid output")
                self.assertFalse(list(base.glob("*.part")))
            intact=packet.read_bytes()
            for corruption in (intact[:-1],intact+b"x",intact[:-34]+bytes([intact[-34]^1])+intact[-33:]):
                packet.write_bytes(corruption)
                rejected(packet,output,restore)
            packet.write_bytes(intact)
            damaged=bytearray(intact); i=len(PREFIX)+1+len(pre)
            struct.pack_into("<I",damaged,i,0xffffffff); packet.write_bytes(damaged)
            rejected(packet,output,restore)
            for corruption in (native[:-1],native+b"x",native[:20]+struct.pack("<i",-1)+native[24:]):
                source.write_bytes(corruption)
                rejected(source,output,pack)
            source.write_bytes(native)
            with self.assertRaises(ValueError):
                pack(source,source)
            self.assertEqual(source.read_bytes(),native)

    def test_all_packet_modes(self):
        v=9; n=10
        codes=np.array([0,255,0,257,513,0,0,0,4,0xabcd],"<u2")
        mask=codes!=0
        bitmap=np.packbits(mask,bitorder="little").tobytes()
        lanes=codes.view("u1").reshape(n,2).T.tobytes()
        sparse=codes[mask].view("u1").reshape(-1,2).T.tobytes()
        h=struct.pack("<ff",1/16,-20.)
        variants=[codes.tobytes(), zlib.compress(codes.tobytes()), zlib.compress(lanes),
                  zlib.compress(bitmap+sparse)]
        for mode,payload in enumerate(variants):
            self.assertEqual(decode_packet(bytes([mode])+h+payload,v),h+codes.tobytes())
        for body in (b"\x01"+h+zlib.compress(b"x"*(2*n+1)), b"\x01"+h+variants[1]+b"trailer",
                     b"\x03"+h+zlib.compress(bitmap+sparse[:-1])):
            with self.assertRaises(ValueError):
                decode_packet(body,v)

    def test_standalone_zipapp(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            app=root/"portable.pyz"
            build(app)
            root.joinpath("native").write_bytes(struct.pack("<8sIii3iff4H",b"_logits_",3,3,1,0,1,2,1.,-20.,0,2,12,102))
            for cmd in (("pack","--mode","lossless","native","archive"),("restore","archive","out")):
                p=subprocess.run([sys.executable,"-I",str(app),*cmd],cwd=root,capture_output=True)
                self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual((root/"native").read_bytes(),(root/"out").read_bytes())
            # An all-inactive row may have an earlier first maximum under true FMA.
            hdr=struct.pack("<8sIii3i",b"_logits_",3,4,1,0,0,0)
            native=hdr+bytes.fromhex("01f0ff2d000088c100000880ffff0000")
            (root/"native").write_bytes(native)
            for cmd in (("pack","native","archive"),("restore","archive","out")):
                subprocess.run([sys.executable,"-I",str(app),*cmd],cwd=root,
                               check=True,stdout=subprocess.DEVNULL)
            self.assertEqual((root/"out").read_bytes(),native)


if __name__=="__main__":
    unittest.main()
