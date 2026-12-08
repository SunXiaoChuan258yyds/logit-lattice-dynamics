"""Enumerate all legal promotion starts and expose one checked GGUF at a time."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import menus


def start_groups(family):
    blocks = menus.BLOCKS[family]
    return {
        label: list(range(index * blocks // 3, (index + 1) * blocks // 3 - 3))
        for index, label in enumerate(menus.LABELS)
    }


class QuantizationFamily:
    def __init__(self, family, *, work=None, census_work=None, references=None, bin_dir=None):
        self.family = family
        self.work = Path(work or menus.BASE / "selfrun-common-input").resolve()
        self.census_work = Path(census_work or self.work / "census").resolve()
        self.bin = Path(bin_dir or menus.BASE / "native-cache/bin").resolve()
        self.reference_path = Path(references or menus.BASE / "publisher-transfer/weights") / (family + "-teacher.gguf")
        first_study = json.loads((HERE.parent / "records/menus.json").read_bytes())["families"][family]
        self.first = first_study["files"]
        self.reference_sha = first_study["reference_sha256"]
        self.groups = start_groups(family)
        self.record_dir = self.census_work / "quantization" / family
        self.active = False
        self.reference = None

    def __enter__(self):
        for name, sha in menus.EXECUTABLES.items():
            if menus.digest_file(self.bin / name) != sha:
                raise ValueError(f"Wrong pinned runtime file: {name}")
        if menus.digest_file(self.reference_path) != self.reference_sha:
            raise ValueError("Reference digest mismatch")
        self.reference = menus.inspect(self.reference_path, tensor_table=True)
        self.record_dir.mkdir(parents=True, exist_ok=True)
        self.anchors = {}
        for label, first in self.first.items():
            path = self.work / "weights" / first["name"]
            if path.stat().st_size != first["bytes"] or menus.digest_file(path) != first["sha256"]:
                raise ValueError(f"Previously registered GGUF differs: {path.name}")
            names = set(menus.names_for(first["promoted_blocks"]))
            self.anchors[label] = menus.verify_candidate(path, self.reference, names)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.active:
            raise RuntimeError("An active GGUF context must finish before the family closes")
        self.reference = None
        self.anchors = {}

    def _record(self, start, label, path, table, digest, temporary, log, seconds):
        layers = list(range(start, start + 4))
        selected = set(menus.names_for(layers))
        first = self.first[label]
        # A different third provides a verified, disjoint anchor for every legal run.
        anchor_label = next(k for k in self.groups if k != label)
        anchor = self.anchors[anchor_label]
        changed = {n for n in self.reference if table[n]["sha256"] != anchor[n]["sha256"]}
        expected = selected | set(menus.names_for(self.first[anchor_label]["promoted_blocks"]))
        if changed != expected or len(changed) != 56:
            raise ValueError("Named weight differences do not match the two promotions")
        amounts = {"model_bytes": path.stat().st_size, "tensor_payload_bytes": sum(t["bytes"] for t in table.values()),
                   "promoted_elements": sum(table[n]["bytes"] // 34 * 32 for n in selected)}
        if (amounts["model_bytes"] != first["bytes"] or amounts["tensor_payload_bytes"] != first["tensor_payload_bytes"]
                or amounts["promoted_elements"] != first["promoted_elements"]):
            raise ValueError("File bytes, tensor bytes or promoted parameter count differ")
        record = {"family": self.family, "start": start, "stratum": label, "promoted_blocks": layers,
                  "promoted_matrices": len(selected), "model_sha256": digest, **amounts, "temporary": temporary,
                  "reference_sha256": self.reference_sha, "tensor_types": dict(sorted(Counter(t["type"] for t in table.values()).items())),
                  "anchor_stratum": anchor_label, "changed_named_tensors_against_anchor": len(changed),
                  "quantizer_sha256": menus.EXECUTABLES["llama-quantize.exe"],
                  "quantizer_impl_sha256": menus.EXECUTABLES["llama-quantize-impl.dll"]}
        receipt_path = self.record_dir / f"start-{start:02d}.json"
        final_log = self.record_dir / f"start-{start:02d}.log"
        if receipt_path.exists():
            original = json.loads(receipt_path.read_bytes())
            if any(original[key] != value for key, value in record.items()) or menus.digest_file(final_log) != original["log_sha256"]:
                raise ValueError("A previously recorded slot or its log changed")
            return original
        if log.resolve() != final_log.resolve():
            shutil.copyfile(log, final_log)
        record.update(log_file=final_log.name, log_sha256=menus.digest_file(final_log),
                      quantization_seconds=seconds, reused_initial_weight=not temporary)
        menus.publish(receipt_path, record)
        return record

    @contextmanager
    def model(self, start):
        if self.reference is None or self.active:
            raise RuntimeError("Enter one family context and complete its preceding model first")
        label = next((k for k, starts in self.groups.items() if start in starts), None)
        if label is None:
            raise ValueError(f"Illegal start for {self.family}: {start}")
        self.active = True
        try:
            first = self.first[label]
            if start == first["promoted_blocks"][0]:
                path = self.work / "weights" / first["name"]
                log = self.work / (self.family + "-" + label + ".log")
                table = self.anchors[label]
                receipt = self._record(start, label, path, table, first["sha256"], False, log, None)
                yield path, receipt
                return
            # No initial-study weight is ever a cleanup target. Scope the single new
            # GGUF and the subprocess scratch log to this invocation's private directory.
            temp_parent = self.census_work / "temporary-weights"
            temp_parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=f"{self.family}-{start:02d}-", dir=temp_parent) as tmp:
                path = Path(tmp) / "model.gguf"
                log = Path(tmp) / "quantize.log"
                layers = list(range(start, start + 4))
                names = menus.names_for(layers)
                options = ["--token-embedding-type", "q4_0", "--output-tensor-type", "q4_0"]
                for name in names:
                    options.extend(["--tensor-type", name + "=q8_0"])
                command = [self.bin / "llama-quantize.exe", *options, self.reference_path, path, "Q4_0", "4"]
                before = time.perf_counter()
                try:
                    with log.open("wb") as stream:
                        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
                    seconds = time.perf_counter() - before
                    table = menus.verify_candidate(path, self.reference, set(names))
                    receipt = self._record(start, label, path, table, menus.digest_file(path), True, log, seconds)
                except Exception:
                    if log.exists():
                        shutil.copyfile(log, self.record_dir / f"start-{start:02d}-failed-{time.time_ns()}.log")
                    raise
                yield path, receipt
        finally:
            self.active = False
