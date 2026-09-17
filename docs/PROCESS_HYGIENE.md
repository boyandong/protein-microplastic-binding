# Process management and cross-project hygiene

**Scope: every session in this workspace.** This is an engineering-safety rule, not a
scientific one, and it is permanent. It exists because a near-miss already happened.

## The rule

> **Never terminate a process by name. Always print the full command line and the
> executable path first, and confirm the process belongs to this repository.**

```powershell
# CORRECT — inspect before acting
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*tools/stage0_verify.py*' } |
  ForEach-Object {
    "PID $($_.ProcessId)"
    "  path: $($_.CommandLine)"
  }
# Only then, having read the output, terminate specific PIDs.

# WRONG — matches another project's work
Stop-Process -Name python -Force
Get-Process python | Stop-Process
```

## Why: a concrete near-miss

During `MORINGA-STAGE0-20260917-TRUNK-VERIFICATION`, a stale verifier process had to be
cleaned up. It was matched with `*stage0_verify*`, which was **safe only by luck**.

On the same machine, a different project
(`C:\Users\董伯言\Desktop\EMG-project-hla-emg`) was running six live training processes:

```
tools\run_stage0_v1.py --tag stage0v1-20260917 --seeds 0 --epochs 20 ...
tools\run_stage0_v1.py --tag stage0v1-20260917 --seeds 1 --epochs 20 ...
tools\run_stage0_v1.py --tag stage0v1-20260917 --seeds 2 --epochs 20 ...
```

A pattern as loose as `*stage0*` would have killed three training runs in a project this
session does not own. The word `stage0` appears in both projects' tool names. A blanket
`Stop-Process -Name python` would have done the same, and there was no way to recover the
lost work.

Later in the same session the same machine was also running
`trunk_diag_normalization.py`, `trunk_overfit_sanity.py` and a `braindecode` environment
executing `audit/phase3b/20_verify_phase3b.py`.

## Rules in full

1. **Inspect before terminating.** Full command line, executable path, start time, parent.
   A process is only a candidate if its path is inside this repository.
2. **Never kill by name.** Not `python`, not `pwsh`, not a glob on a tool name.
3. **Check for orphaned children.** On Windows, killing a wrapper can leave children
   holding file locks. If a write is blocked, find the holder rather than deleting the file.
4. **Treat a file lock as evidence.** It usually means another process of this project is
   still running — frequently one started from superseded code. Find it and stop it
   deliberately.
5. **Expect contention.** Runtimes on this machine are load-dependent: gate `S` was
   observed at 513 s and 2317 s with identical results. Do not read a long runtime as a
   hang, and never tune a timeout to a single observation.
6. **Do not clean up other lanes.** Unfamiliar files, artifacts and worktrees may belong to
   a parallel lane. Leave them.

## Application to this repository's own tooling

Long-running tools write to `outputs/<stage>/`. Two runs of the same tool will contend for
the same paths and one will overwrite the other's artifacts. Before starting a run, confirm
no run of the same tool is active — by command line, per rule 1.
