//! Minimal `no_std` AMD-V (SVM) hypervisor library.
//!
//! Provides SVM capability detection, VMCB structures, 4-level guest and nested
//! page table setup, and the `VMRUN` world-switch loop.

#![no_std]

pub mod net;
pub mod svm;
pub mod utils;
