#!/usr/bin/env python3
"""Isolate Jetlink's prepare rewrites from QNN/HTP execution drift.

Runs one or more *prepared* ONNX files (the model.onnx that
CoreMLPreparation.prepare wrote for a layout such as plain / whole /
ane-whole) on onnxruntime's CPU provider, feeding them exactly the way
scripts/verify_parity.py's reference_stateful feeds the unmodified ONNX:
the captured warped frame, the packed scalars, zeros for any graph input
nothing else provides (nav_map / navigation), and each next_state_ output
fed back as its state_ input from this run's own outputs. Feeds are cast
to the dtype and shape each prepared graph declares, so the uint8 -> fp16
image retype (new_img / state_img_q) is handled.

For every prepared model it prints verify_parity.report_slices twice:

  1. prepared-CPU vs raw reference   (out_ref_*.npy in --dir)
     -> drift the prepare rewrites alone introduce, no NPU involved.
  2. link (HTP, out_link_*.npy) vs prepared-CPU
     -> drift left over once prepare is accounted for: QNN/HTP execution,
        graph partitioning / CPU fallback, the wire, state staging.

Reading the pair (see prepare-investigation.md for the full table):
  - (1) fails on lead/plan like the link does, (2) passes:
    prepare is the culprit; ablate plain -> whole -> ane-whole to find
    which rewrite step.
  - (1) passes, (2) fails on lead/plan: prepare is innocent on CPU;
    the drift is in HTP execution of the prepared graph.
  - both fail: both contribute (or the prepared graph only drifts when
    QNN compiles it, e.g. fp32 heads folded back to fp16).

Usage (on a machine with the model, the prepared files and a capture):

    # 1. prepare the three layouts (Swift test harness, env-gated)
    for layout in plain whole ane-whole; do
      JETLINK_PREPARE=$layout:/path/n16_supercombo.onnx:/tmp/prepared-$layout \
        swift test --filter preparesARealModel
    done

    # 2. capture + raw reference as usual, if not already done
    #    (scripts/verify_parity.py capture / reference / compare)

    # 3. this script
    PYTHONPATH=$PWD python3 scripts/parity_prepare_ablation.py \
      --dir /tmp/parity \
      --prepared plain=/tmp/prepared-plain/model.onnx \
      --prepared whole=/tmp/prepared-whole/model.onnx \
      --prepared ane-whole=/tmp/prepared-ane-whole/model.onnx

--repo points at a jetlink checkout; its scripts/verify_parity.py and
jetlink/spec.py are imported from there. Without --repo, the checkout this
script lives in, $JETLINK_REPO, and the current directory are tried, in
order.
PYTHONPATH alone also works if it already contains both the repo root
(for jetlink.spec) and its scripts/ directory (for verify_parity).

Exit status: 0 if every prepared-vs-raw comparison passes every slice,
1 if any prepared model drifts from the raw reference on any slice
(the link comparison is informational and does not affect the status),
2 on usage / input errors.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# small helpers (kept import-light so they can be smoke-tested without ORT)


def parse_prepared(text: str) -> tuple[str, Path]:
  """'LABEL=/path/model.onnx' -> (label, path)."""
  label, sep, path = text.partition("=")
  label, path = label.strip(), path.strip()
  if not sep or not label or not path:
    raise argparse.ArgumentTypeError(
      f"--prepared wants LABEL=path, got {text!r} "
      "(e.g. --prepared ane-whole=/tmp/prepared-ane-whole/model.onnx)")
  return label, Path(path).expanduser()


def frame_indices(directory: Path, prefix: str) -> list[int]:
  """Sorted frame numbers of <prefix><i>.npy files in directory."""
  pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.npy$")
  indices = []
  for entry in directory.iterdir():
    match = pattern.match(entry.name)
    if match:
      indices.append(int(match.group(1)))
  return sorted(indices)


def load_frames(directory: Path, prefix: str, indices: list[int]) -> list[np.ndarray]:
  return [np.load(directory / f"{prefix}{i}.npy").reshape(-1).astype(np.float32)
          for i in indices]


def truncated(a: list[np.ndarray], b: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
  """Both frame lists cut to their common length, as verify_parity.compare does."""
  return ([x[:min(len(x), len(y))] for x, y in zip(a, b, strict=False)],
          [y[:min(len(x), len(y))] for x, y in zip(a, b, strict=False)])


def find_repo(explicit: str | None) -> Path | None:
  """A jetlink checkout containing scripts/verify_parity.py, or None."""
  candidates = []
  if explicit:
    candidates.append(Path(explicit).expanduser())
  if os.environ.get("JETLINK_REPO"):
    candidates.append(Path(os.environ["JETLINK_REPO"]).expanduser())
  candidates += [Path(__file__).resolve().parent.parent, Path.cwd()]
  for candidate in candidates:
    if (candidate / "scripts" / "verify_parity.py").is_file():
      return candidate
  return None


def import_verify_parity(repo: Path | None):
  """Import the repo's verify_parity (and, through it, jetlink.spec)."""
  if repo is not None:
    for entry in (str(repo), str(repo / "scripts")):
      if entry not in sys.path:
        sys.path.insert(0, entry)
  try:
    import verify_parity
  except ImportError as error:
    raise SystemExit(
      f"cannot import verify_parity ({error}); pass --repo /path/to/jetlink "
      "or set PYTHONPATH to the repo root and its scripts/ directory") from error
  return verify_parity


# --------------------------------------------------------------------------
# running a prepared model the way reference_stateful runs the raw one


def _static_shape(name: str, shape) -> tuple[int, ...]:
  dims = []
  for dim in shape:
    if not isinstance(dim, int) or dim < 0:
      raise SystemExit(
        f"graph input {name!r} has non-static shape {shape}; "
        "this script needs the static shapes the driving models export")
    dims.append(dim)
  return tuple(dims)


def run_prepared(vp, spec, model_path: Path, directory: Path,
                 indices: list[int]) -> list[np.ndarray]:
  """Prepared ONNX on ORT CPU, fed like verify_parity.reference_stateful.

  Returns the driving output of every frame as a flat float32 vector.
  State feedback comes from this run's own next_state_ outputs, missing
  inputs are zero-filled, and every feed is cast to the dtype/shape the
  prepared graph declares (new_img / state_img_q may be fp16 here where
  the raw graph wanted uint8; 0..255 is exact in fp16).
  """
  try:
    import onnxruntime as ort
  except ImportError as error:
    raise SystemExit(
      "onnxruntime is not installed in this Python; run on the machine "
      "where verify_parity.py reference works") from error

  if not model_path.is_file():
    raise SystemExit(f"prepared model not found: {model_path}")
  sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
  dtypes = vp._ort_feed_dtypes(sess)
  shapes = {i.name: _static_shape(i.name, i.shape) for i in sess.get_inputs()}
  output_names = [o.name for o in sess.get_outputs()]
  if vp.DRIVING_OUTPUT not in output_names:
    raise SystemExit(
      f"{model_path}: no {vp.DRIVING_OUTPUT!r} output (has {output_names}); "
      "is this a prepared driving model?")

  print("  inputs: " + ", ".join(
    f"{name}{list(shapes[name])}:{np.dtype(dtypes[name]).name}"
    for name in shapes))

  outputs: list[np.ndarray] = []
  if spec.stateful:
    state = {name: np.zeros(shapes[name], dtypes[name])
             for name in spec.state_pairs if name in shapes}
    missing_state = [name for name in spec.state_pairs if name not in shapes]
    if missing_state:
      raise SystemExit(f"{model_path}: state input(s) {missing_state} not in graph")
    for i in indices:
      warped = np.load(directory / f"in_warped_{i}.npy")
      packed = np.load(directory / f"in_packed_{i}.npy")
      feed = {"new_img": warped, **state,
              **{name: packed[at] for name, (at, _) in spec.packed_layout.items()}}
      # Inputs the server zero-fills itself are zeros here too:
      # nav_map / navigation for the nav-input models.
      for name in sorted(set(dtypes) - set(feed)):
        feed[name] = np.zeros(shapes[name], dtype=dtypes[name])
      feed = _cast_feed(feed, dtypes, shapes, model_path)
      outs = dict(zip(output_names, sess.run(None, feed), strict=True))
      out = np.asarray(outs[vp.DRIVING_OUTPUT], np.float32).reshape(-1)
      outputs.append(out)
      print(f"  frame {i}: {out.shape[0]} values, "
            f"finite={bool(np.all(np.isfinite(out)))}")
      state = {}
      for name, nxt in spec.state_pairs.items():
        if nxt not in outs:
          raise SystemExit(f"{model_path}: no {nxt!r} output to feed back as {name!r}")
        state[name] = outs[nxt]
  else:
    # Queued graph: mirror verify_parity.reference's queue feeding.
    from jetlink.queues import PolicyQueues
    queues = PolicyQueues(spec)
    queues.reset()
    for i in indices:
      warped = np.load(directory / f"in_warped_{i}.npy")
      packed = np.load(directory / f"in_packed_{i}.npy")
      feed = queues.step(warped, packed)
      for name in sorted(set(dtypes) - set(feed)):
        feed[name] = np.zeros(shapes[name], dtype=dtypes[name])
      feed = _cast_feed(feed, dtypes, shapes, model_path)
      outs = dict(zip(output_names, sess.run(None, feed), strict=True))
      out = np.asarray(outs[vp.DRIVING_OUTPUT], np.float32).reshape(-1)
      outputs.append(out)
      print(f"  frame {i}: {out.shape[0]} values, "
            f"finite={bool(np.all(np.isfinite(out)))}")
      queues.after_run({vp.DRIVING_OUTPUT: out})
  return outputs


def _cast_feed(feed: dict, dtypes: dict, shapes: dict, model_path: Path) -> dict:
  extra = sorted(set(feed) - set(dtypes))
  if extra:
    print(f"  note: dropping feed(s) the prepared graph does not take: {extra}")
  missing = sorted(set(dtypes) - set(feed))
  if missing:
    raise SystemExit(f"{model_path}: no value for graph input(s) {missing}")
  return {k: np.ascontiguousarray(feed[k], dtype=dtypes[k]).reshape(shapes[k])
          for k in dtypes}


# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--dir", required=True,
                      help="parity capture dir: spec.json, in_warped_*.npy, "
                           "in_packed_*.npy, out_link_*.npy, out_ref_*.npy")
  parser.add_argument("--prepared", action="append", required=True,
                      type=parse_prepared, metavar="LABEL=PATH",
                      help="a prepared model.onnx, repeatable, e.g. "
                           "plain=/tmp/prepared-plain/model.onnx")
  parser.add_argument("--repo",
                      help="jetlink checkout to import verify_parity from "
                           "(default: this script's checkout, $JETLINK_REPO, cwd)")
  parser.add_argument("--spec", help="model spec json; overrides <dir>/spec.json")
  parser.add_argument("--save-dir",
                      help="also save each prepared run's outputs here as "
                           "<label>_out_<i>.npy")
  args = parser.parse_args(argv)

  directory = Path(args.dir).expanduser()
  if not directory.is_dir():
    parser.error(f"--dir {directory} is not a directory")
  labels = [label for label, _ in args.prepared]
  if len(set(labels)) != len(labels):
    parser.error(f"duplicate --prepared labels: {labels}")

  vp = import_verify_parity(find_repo(args.repo))
  from jetlink.spec import ModelSpec

  spec_path = Path(args.spec).expanduser() if args.spec else directory / "spec.json"
  if not spec_path.is_file():
    parser.error(f"no spec at {spec_path}; run verify_parity.py capture first "
                 "or pass --spec")
  spec = ModelSpec.load(spec_path)

  indices = frame_indices(directory, "in_warped_")
  if not indices:
    parser.error(f"no in_warped_*.npy in {directory}; run capture first")
  for prefix in ("in_packed_", "out_link_", "out_ref_"):
    have = frame_indices(directory, prefix)
    if have != indices:
      parser.error(f"{prefix}*.npy frames {have} do not match in_warped_ frames "
                   f"{indices} in {directory}"
                   + ("; run verify_parity.py reference first"
                      if prefix == "out_ref_" else ""))
  link = load_frames(directory, "out_link_", indices)
  raw_ref = load_frames(directory, "out_ref_", indices)
  print(f"{len(indices)} frames from {directory}; "
        f"spec stateful={spec.stateful}, slices={sorted(spec.output_slices)}")

  save_dir = Path(args.save_dir).expanduser() if args.save_dir else None
  if save_dir:
    save_dir.mkdir(parents=True, exist_ok=True)

  any_prepared_drift = False
  for label, model_path in args.prepared:
    print(f"\n=== prepared {label}: {model_path} ===")
    prepared = run_prepared(vp, spec, model_path, directory, indices)
    if save_dir:
      safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
      for i, out in zip(indices, prepared, strict=True):
        np.save(save_dir / f"{safe}_out_{i}.npy", out)

    print(f"\n-- {label} prepared-CPU vs raw reference "
          "(prepare rewrites alone; no NPU) --")
    a, b = truncated(prepared, raw_ref)
    passed = vp.report_slices(spec, a, b)
    failed = sorted(name for name, ok in passed.items() if not ok)
    print(f"{label} vs raw: {'OK, every slice passes' if not failed else 'FAIL ' + ', '.join(failed)}")
    any_prepared_drift |= bool(failed)

    print(f"\n-- link (HTP) vs {label} prepared-CPU "
          "(drift prepare does not explain) --")
    a, b = truncated(link, prepared)
    passed = vp.report_slices(spec, a, b)
    failed = sorted(name for name, ok in passed.items() if not ok)
    print(f"link vs {label}: {'OK, every slice passes' if not failed else 'FAIL ' + ', '.join(failed)}")

  print("\nsummary: " + (
    "at least one prepared model drifts from the raw reference on CPU; "
    "prepare rewrites contribute (see per-layout results above)"
    if any_prepared_drift else
    "every prepared model matches the raw reference on CPU; "
    "the link drift is not explained by prepare alone"))
  return 1 if any_prepared_drift else 0


if __name__ == "__main__":
  sys.exit(main())
