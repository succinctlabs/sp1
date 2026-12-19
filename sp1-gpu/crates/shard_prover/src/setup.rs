use std::sync::Arc;

use sp1_hypercube::SP1PcsProof;
use sp1_hypercube::ShardContextImpl;
use tokio::sync::Mutex;

use slop_challenger::IopCtx;
use slop_multilinear::MultilinearPcsVerifier;
use sp1_gpu_basefold::DeviceGrindingChallenger;
use sp1_gpu_cudart::TaskScope;
use sp1_gpu_jagged_tracegen::setup_tracegen_permit;
use sp1_gpu_jagged_tracegen::CudaShardProverData;
use sp1_gpu_utils::{Ext, Felt, JaggedTraceMle};
use sp1_hypercube::{
    air::{MachineAir, MachineProgram},
    prover::{PreprocessedData, ProverSemaphore, ProvingKey},
    septic_digest::SepticDigest,
    MachineVerifyingKey, UntrustedConfig,
};

use crate::{CudaShardProver, CudaShardProverComponents, CudaShardProverInner};

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>> CudaShardProverInner<GC, PC>
where
    GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
    GC::Challenger: slop_challenger::FieldChallenger<
        <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
    >,
    SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
    TaskScope: sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
{
    /// Setup from a program with a specific initial global cumulative sum.
    pub async fn setup_with_initial_global_cumulative_sum(
        self: Arc<Self>,
        program: Arc<<PC::Air as MachineAir<GC::F>>::Program>,
        initial_global_cumulative_sum: SepticDigest<GC::F>,
        setup_permits: ProverSemaphore,
    ) -> (
        PreprocessedData<
            ProvingKey<GC, ShardContextImpl<GC, PC::C, PC::Air>, CudaShardProver<GC, PC>>,
        >,
        MachineVerifyingKey<GC>,
    ) {
        let pc_start = program.pc_start();
        let untrusted_config = program.untrusted_config();

        let buffer = self.get_buffer().await;

        let (preprocessed_data, permit) = setup_tracegen_permit(
            &self.machine,
            program,
            &buffer,
            self.max_trace_size,
            self.basefold_prover.log_height,
            self.max_log_row_count,
            setup_permits,
            &self.backend,
        )
        .await;

        let inner = self.clone();
        let (pk, vk) = tokio::task::spawn_blocking(move || {
            inner.setup_from_preprocessed_data_and_traces(
                pc_start,
                initial_global_cumulative_sum,
                preprocessed_data,
                untrusted_config,
            )
        })
        .await
        .unwrap();

        // Proofs with the key read it on other streams.
        self.backend.synchronize().await.unwrap();
        let pk = Mutex::new(pk);

        let pk = ProvingKey { vk: vk.clone(), preprocessed_data: pk };

        let pk = Arc::new(pk);

        (PreprocessedData { pk, permit }, vk)
    }

    /// Setup from preprocessed data and traces.
    pub fn setup_from_preprocessed_data_and_traces(
        &self,
        pc_start: [GC::F; 3],
        initial_global_cumulative_sum: SepticDigest<GC::F>,
        preprocessed_traces: JaggedTraceMle<Felt, TaskScope>,
        untrusted_config: UntrustedConfig<GC::F>,
    ) -> (CudaShardProverData<GC, PC::Air>, MachineVerifyingKey<GC>) {
        // Commit to the preprocessed traces, if there are any.
        // On high-VRAM GPUs (>= 28 GiB, e.g. RTX 5090 32 GiB), keep the shared preprocessed
        // codeword when it is small (<= 256 MiB) so every core/recursion shard skips per-shard
        // query-subtree NTT recomputation on round 0.
        let preprocessed_polys = preprocessed_traces
            .preprocessed_virtual_tensor(self.basefold_prover.log_height)
            .sizes()[0];
        let lg_ext =
            self.basefold_prover.log_height + self.basefold_prover.config.log_blowup() as u32;
        let preprocessed_codeword_bytes = preprocessed_polys
            .saturating_mul(1usize << (lg_ext as usize))
            .saturating_mul(std::mem::size_of::<Felt>());
        let keep_preprocessed_codeword = self.drop_ldes
            && preprocessed_codeword_bytes > 0
            && preprocessed_codeword_bytes <= (256usize << 20)
            && sp1_gpu_cudart::cuda_memory_info().is_ok_and(|(_, total)| total >= 28usize << 30);
        let drop_preprocessed_ldes = self.drop_ldes && !keep_preprocessed_codeword;
        let (preprocessed_commit, preprocessed_data) = sp1_gpu_commit::commit_multilinears(
            &preprocessed_traces,
            self.max_log_row_count,
            true,
            drop_preprocessed_ldes,
            &self.basefold_prover,
        )
        .unwrap();

        let vk = MachineVerifyingKey {
            pc_start,
            initial_global_cumulative_sum,
            preprocessed_commit,
            untrusted_config,
        };

        let pk = CudaShardProverData::new(preprocessed_traces, Arc::new(preprocessed_data));

        (pk, vk)
    }
}
