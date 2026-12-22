use crate::{
    events::{MlDsaNttEvent, PrecompileEvent},
    vm::syscall::SyscallRuntime,
    ExecutionMode, SyscallCode, TrapError,
};

pub(crate) fn ml_dsa_ntt<'a, M: ExecutionMode, RT: SyscallRuntime<'a, M>>(
    rt: &mut RT,
    code: SyscallCode,
    ptr: u64,
    direction: u64,
) -> Result<Option<u64>, TrapError> {
    assert!(ptr.is_multiple_of(8) && direction <= 1);
    let clk = rt.core().clk();
    let (page_prot_records, trap) = rt.read_write_slice_check(ptr, 128);
    let mut memory_records = Vec::new();
    if trap.is_none() {
        let _ = rt.mr_slice_unsafe(128);
        memory_records = rt.mw_slice_without_prot(ptr, 128);
    }
    if RT::TRACING {
        let (local_mem_access, local_page_prot_access) = rt.postprocess_precompile();
        let event = PrecompileEvent::MlDsaNtt(MlDsaNttEvent {
            memory_records,
            page_prot_records,
            local_mem_access,
            local_page_prot_access,
        });
        let syscall = rt.syscall_event(
            clk,
            code,
            ptr,
            direction,
            rt.core().next_pc(),
            rt.core().exit_code(),
            None,
            None,
            trap,
        );
        rt.add_precompile_event(code, syscall, event);
    }
    if let Some(err) = trap {
        return Err(err);
    }
    Ok(None)
}

pub(crate) fn ml_dsa_mac<'a, M: ExecutionMode, RT: SyscallRuntime<'a, M>>(
    rt: &mut RT,
    code: SyscallCode,
    ptr: u64,
    arg: u64,
) -> Result<Option<u64>, TrapError> {
    assert!(ptr.is_multiple_of(4096) && arg == 0);
    let clk = rt.core().clk();
    let (page_prot_records, trap) = rt.read_write_slice_check(ptr, 481);
    let (inputs, outputs) = if trap.is_some() {
        (Vec::new(), Vec::new())
    } else {
        let inputs = rt.mr_slice_without_prot(ptr, 224);
        let _ = rt.mr_slice_unsafe(256);
        (inputs, rt.mw_slice_without_prot(ptr + 1792, 257))
    };
    if RT::TRACING {
        let (local_mem_access, local_page_prot_access) = rt.postprocess_precompile();
        let memory = crate::events::MlDsaMacEvent {
            inputs,
            outputs,
            page_prot_records,
            local_mem_access,
            local_page_prot_access,
        };
        let event = PrecompileEvent::MlDsaMac(memory);
        let sys = rt.syscall_event(
            clk,
            code,
            ptr,
            arg,
            rt.core().next_pc(),
            rt.core().exit_code(),
            None,
            None,
            trap,
        );
        rt.add_precompile_event(code, sys, event);
    }
    trap.map_or(Ok(None), Err)
}
