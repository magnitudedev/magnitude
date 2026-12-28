import { dlopen, FFIType, type Pointer } from "bun:ffi"

// A Windows job object holds a command's whole process tree: every process the shell starts joins its job,
// even after its parent has exited, so terminating the job ends them all. `taskkill /T` walks parent links
// instead and misses a process whose parent is gone.

const PROCESS_TERMINATE = 0x0001
const PROCESS_SET_QUOTA = 0x0100

type Kernel32 = ReturnType<typeof open>

const open = () => dlopen("kernel32.dll", {
  CreateJobObjectW: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.ptr },
  OpenProcess: { args: [FFIType.u32, FFIType.i32, FFIType.u32], returns: FFIType.ptr },
  AssignProcessToJobObject: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  TerminateJobObject: { args: [FFIType.ptr, FFIType.u32], returns: FFIType.i32 },
  CloseHandle: { args: [FFIType.ptr], returns: FFIType.i32 },
}).symbols

let kernel32: Kernel32 | undefined

/** A job holding one command's process tree. */
export interface WindowsJob {
  readonly terminate: () => void
  readonly close: () => void
}

/**
 * Puts a just-started process into a new job, or gives none when Windows refuses. The process is assigned
 * as soon as it starts; the shell takes far longer to start than that before it runs anything of its own.
 */
export const jobFor = (pid: number): WindowsJob | undefined => {
  kernel32 ??= open()
  const api = kernel32
  const job = api.CreateJobObjectW(null, null)
  if (job === null) return undefined
  const target = api.OpenProcess(PROCESS_TERMINATE | PROCESS_SET_QUOTA, 0, pid)
  const assigned = target !== null && api.AssignProcessToJobObject(job, target) !== 0
  if (target !== null) api.CloseHandle(target)
  if (!assigned) {
    api.CloseHandle(job)
    return undefined
  }
  let handle: Pointer | null = job
  return {
    terminate: () => {
      if (handle !== null) api.TerminateJobObject(handle, 1)
    },
    close: () => {
      if (handle !== null) api.CloseHandle(handle)
      handle = null
    },
  }
}
