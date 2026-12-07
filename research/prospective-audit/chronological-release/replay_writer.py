"""Replay with the registered directory, candidate information and first packets denied to Python."""
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
work=here.parents[2].parent/"chronological-release"
source=(work/"reference").resolve()
attempts=[]

def audit(event,args):
    if event not in {"open","os.scandir","os.listdir"} or not isinstance(args[0],(str,bytes)):return
    target=Path(os.fsdecode(args[0])).absolute()
    if (target.is_relative_to(work) and not target.is_relative_to(source)
        or target.is_relative_to(here) and target.name not in {"teacher.py","rows.json","replay_writer.py"} and "__pycache__" not in target.parts):
        label="local-source" if target.is_relative_to(here) else "raw-directory"
        attempts.append([event,label,target.name])
        raise PermissionError("Candidate/replay directory is unavailable to the writer")


if __name__=="__main__":
    from hashlib import sha256
    import json
    with tempfile.TemporaryDirectory(prefix="archive-writer-") as tmp:
        output=Path(tmp)
        # Load the module through its exact source, avoiding a directory scan of the study directory.
        import importlib.util
        spec=importlib.util.spec_from_file_location("historical_teacher",here/"teacher.py")
        module=importlib.util.module_from_spec(spec)
        # Preload dependencies; the later audit covers numerical input, output and execution of the producer.
        spec.loader.exec_module(module)
        sys.addaudithook(audit)
        try:
            (work/"inputs.json").read_bytes()
            raise AssertionError("Read guard was ineffective")
        except PermissionError:pass
        module.produce(Path(sys.argv[1]),output)
        probe=["open","raw-directory","inputs.json"]
        if attempts.count(probe)!=1 or any(a!=probe and a[2]!="chronological-release" for a in attempts):
            raise RuntimeError("Candidate-directory access attempts: "+repr(attempts))
        result={p.relative_to(output).as_posix():sha256(p.read_bytes()).hexdigest()
                for p in (output/"packets").rglob("*") if p.is_file()}
        print(json.dumps(dict(denied_probe=True,denied_python_events=attempts,
              successful_candidate_file_or_directory_reads=0,packet_hashes=result),sort_keys=True))
