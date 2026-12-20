# blog_hv_vmm

`blog_hv_vmm` (`hypervisor/`) is the standalone `no_std` AMD-V (SVM) virtual machine monitor library for [blog_hv](https://github.com/A1-exe/blog_hv). Two binaries link against it: `uefi-loader`, which boots Windows and Linux directly underneath the hypervisor, and the [fuzzing kernel](https://github.com/A1-exe/blog_hv_kernel).

## Module Layout

| Files | Responsibility |
| --- | --- |
| `svm/vmcb.rs`, `svm/vmrun.rs`, `svm/paging.rs`, `svm/mod.rs` | VMCB structures, `MSRPM`/`IOPM`, `FXSAVE`/`XSAVE`-preserving guest entry and exit, and 4-level nested page tables |
| `svm/passthrough.rs`, `svm/lapic.rs`, `svm/ap_trampoline.rs`, `svm/live_registers.rs` | Transparent multicore OS execution, `EFER.SVME` shadowing, `CPUID` filtering, LAPIC IPI trapping, and AP bring-up |
| `svm/snapshot.rs`, `svm/static_snapshot.rs`, `svm/preload.rs` | NPT Copy-on-Write snapshotting, the `.bhs` (`BLOGSNAP`) static snapshot format, and preloaded boot handoff |
| `svm/fuzzer.rs`, `svm/corpus.rs`, `svm/mutator.rs` | Lock-free per-core fuzzing loop, input mutation, shared corpus, and coverage feedback |
| `svm/fatal.rs`, `svm/exceptions.rs`, `svm/records.rs` | Non-exception fatal crash detection, guest OS exception forwarding, and per-run configuration records |
| `net/mod.rs`, `net/report.rs`, `net/uplink.rs` | Reliable UDP crash reporting and statistics uplink |
| `utils/mod.rs` | Physical memory traits, frame copy helpers, and the LIFO `ScratchFramePool` |

## Testing

The unit and integration test suite needs neither a virtual machine nor an AMD processor:

```sh
cargo test
```

## References

- AMD64 Architecture Programmer's Manual, Volume 2: System Programming
- [orange_slice](https://github.com/gamozolabs/orange_slice)
- [falkervisor_grilled_cheese](https://github.com/gamozolabs/falkervisor_grilled_cheese)
- [amd_hypervisor](https://github.com/not-matthias/amd_hypervisor/tree/main)
- [SimpleSvm](https://github.com/tandasat/SimpleSvm)
- [SimpleVisor](https://github.com/ionescu007/SimpleVisor)
