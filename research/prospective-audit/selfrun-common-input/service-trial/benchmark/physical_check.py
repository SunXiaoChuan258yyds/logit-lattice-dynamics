"""Post-forecast audit of bytes, producer dispatch, every offset and both native headers."""
import argparse
from decimal import Decimal, localcontext
from pathlib import Path
import sys
import tempfile

from forecast import binding, metadata, runtime, save
from packets import KINDS, OffsetHeaderBox, STUDY, admitted, np, r, read_packet, reader, rounding, write_packet
from normalizer import certified_mass
import ucrt_log


def check(work, sealed_path, forecast_path, forecast_lock):
    binding(forecast_path,forecast_lock)
    forecast = r.read(forecast_path)
    binding(sealed_path,forecast["packet_lock"])
    assert forecast["seal_sha256"] == r.digest(sealed_path)
    sealed = r.read(sealed_path)
    v, _, docs, rowsha = metadata(work)
    assert rowsha == forecast["rows_sha256"] == sealed["rows_sha256"]
    assert r.digest(work/"captures/teacher.npy") == sealed["teacher_sha256"]
    z = np.load(work/"captures/teacher.npy",mmap_mode="r",allow_pickle=False)
    env = runtime()
    cpu = Path(env[0].__file__).parent/"lib/torch_cpu.dll"
    assert str(env[0].__version__) == sealed["torch"] and r.digest(cpu) == sealed["torch_library_sha256"]
    assert r.digest(r.QEV) == sealed["qeval_sha256"]
    rounding()
    log = ucrt_log.capture()
    assert log == r.read(ucrt_log.HERE/"ucrt-log-tables.json")
    log_error = ucrt_log.assess(log)
    audit = {}
    row_checks = []
    with r.compiled_writer(r.WRITER,r.ZIG) as (emit,prov), tempfile.TemporaryDirectory(dir=work) as tmp:
        assert admitted(prov) and prov == sealed["writer"]
        for d, ix in docs.items():
            decoded = {}
            for k in KINDS:
                copied = write_packet(Path(tmp),k,d,z[ix],v,rowsha,env,emit)
                assert copied == sealed["files"][d][k]
                assert (Path(tmp)/(d+"."+k)).read_bytes() == (work/"packets"/(d+"."+k)).read_bytes()
                decoded[k] = read_packet(work/"packets",k,d,len(ix),v,rowsha,copied)
            audit[d] = list(ix)
            for j,i in enumerate(ix):
                scale,h,codes,_ = decoded["native"][j]
                ss,hh,prefix,(ids,head) = decoded["mixed"][j]
                assert (ss,hh) == (scale,h) and np.array_equal(prefix,codes>>4)
                true = z[i]
                whole = env[0].from_numpy(true.copy()).log_softmax(-1).numpy()
                center = -whole.max()
                shifted = true-true.max()
                assumed = shifted-center
                assert np.array_equal(assumed.view("<u4"), whole.view("<u4"))
                for selected,values in (decoded["pure"][j][:2],(ids,head)):
                    assert np.array_equal(values.view("<u4"), whole[selected].view("<u4"))
                    mask = np.ones(v,dtype=bool)
                    mask[selected] = False
                    assert whole[mask].max() <= values.min()
                native = reader.HeaderBox("native",scale,h,codes,None,True,True)
                mixed = OffsetHeaderBox(scale,h,prefix,(ids,head),True)
                exact_lo,exact_hi,far = certified_mass(true)
                exact_lo, exact_hi = float(exact_lo), float(exact_hi)
                floor = max(true.min(), np.float32(true.max()-np.float32(16)))
                with localcontext() as ctx:
                    ctx.prec = 75
                    true_peak = (Decimal.from_float(float(true.max()))-Decimal.from_float(float(floor))-16).exp()
                checks = {}
                for k,box in (("native",native),("mixed",mixed)):
                    if box.reason:
                        checks[k] = {"fallback":box.reason}
                        continue
                    mass = box.masses["native" if k=="native" else "offset"]
                    assert mass[0] <= exact_lo <= exact_hi <= mass[1]
                    bits = 8 if k=="native" else 4
                    _,hi,lo = reader.tables(scale,bits)
                    assert Decimal.from_float(float(lo)) <= true_peak <= Decimal.from_float(float(hi[-1]))
                    checks[k] = dict(mass=mass,peak=[float(lo),float(hi[-1])],
                                     mass_slack=min(float(exact_lo)-mass[0],mass[1]-float(exact_hi)))
                row_checks.append(dict(row=i,doc=d,mass_enclosure=[float(exact_lo),float(exact_hi)],
                                       true_peak_decimal=str(true_peak),far_terms=far,candidate_independent=checks,
                                       offset_words_verified=v))
    rounding()
    return dict(forecast_lock=forecast_lock,forecast_sha256=r.digest(forecast_path),
                seal_sha256=r.digest(sealed_path),producer=prov,torch_sha256=r.digest(cpu),
                ucrt_dispatch=log["dispatch"],fegetround=log["fegetround"],log_error_bounds=log_error,
                vocabulary=v,conditional_log_mass_radius=reader.header_radius(6e-6,1e-7,v),
                byte_identical_documents=audit,rows=row_checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work","seal","forecast","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--forecast-lock",required=True)
    a = p.parse_args()
    save(a.out, check(a.work,a.seal,a.forecast,a.forecast_lock))
    print(r.digest(a.out),flush=True)
