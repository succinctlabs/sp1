use core::fmt;
use std::{future::Future, sync::Arc};

use anyhow::{anyhow, Result};
use futures_util::future::FutureExt;
use hashbrown::{HashMap, HashSet};
use mti::prelude::{MagicTypeIdExt, V7};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use tokio::sync::{Mutex, OwnedSemaphorePermit, RwLock};
use tracing::Instrument;

use crate::utils::{await_blocking, await_scoped_vec};

/// Reservation of space in the artifact store for one in-flight shard.
///
/// Held from `upload()` until the downstream consumer deletes the artifact;
/// dropping releases the reservation. Stores without a memory ceiling (S3,
/// in-memory) return [`ShardPermit::noop`] so producers can call
/// `acquire_shard_permit` uniformly.
pub struct ShardPermit {
    // Dropping releases the underlying semaphore slot.
    _guard: Option<OwnedSemaphorePermit>,
}

impl ShardPermit {
    /// Zero-cost permit for stores without a memory ceiling.
    pub const fn noop() -> Self {
        Self { _guard: None }
    }

    /// Wrap a real semaphore permit from a memory-bounded store.
    pub const fn new(guard: OwnedSemaphorePermit) -> Self {
        Self { _guard: Some(guard) }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ArtifactType {
    UnspecifiedArtifactType,
    Program,
    Stdin,
    Proof,
    Groth16Circuit,
    PlonkCircuit,
    PrivateStdin,
}

impl fmt::Display for ArtifactType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnspecifiedArtifactType => write!(f, "UnspecifiedArtifactType"),
            Self::Program => write!(f, "Program"),
            Self::Stdin => write!(f, "Stdin"),
            Self::Proof => write!(f, "Proof"),
            Self::Groth16Circuit => write!(f, "Groth16Circuit"),
            Self::PlonkCircuit => write!(f, "PlonkCircuit"),
            Self::PrivateStdin => write!(f, "PrivateStdin"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Eq, PartialEq, Hash)]
pub struct Artifact(pub String);

impl Artifact {
    pub fn to_id(self) -> String {
        self.0
    }
}

impl From<String> for Artifact {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl fmt::Display for Artifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Artifact({})", self.0)
    }
}

pub trait ArtifactId: Send + Sync {
    fn id(&self) -> &str;
}

impl ArtifactId for Artifact {
    fn id(&self) -> &str {
        &self.0
    }
}

impl ArtifactId for String {
    fn id(&self) -> &str {
        self
    }
}

pub struct ArtifactBatch(Vec<Artifact>);

impl ArtifactBatch {
    pub async fn upload<T: Serialize + Send + Sync>(
        &self,
        client: &impl ArtifactClient,
        items: &[T],
    ) -> Result<()> {
        await_scoped_vec(self.0.iter().zip(items).map(|(artifact, item)| {
            let client = client.clone();
            let artifact = artifact.clone();
            async move { client.upload(&artifact, item).await }
        }))
        .await?;
        Ok(())
    }

    pub async fn download<T: DeserializeOwned + Send + Sync + 'static>(
        &self,
        client: &impl ArtifactClient,
    ) -> Result<Vec<T>> {
        let result = await_scoped_vec(self.0.iter().map(|artifact| {
            let client = client.clone();
            let artifact = artifact.clone();
            async move { client.download::<T>(&artifact).await }
        }))
        .await?
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        Ok(result)
    }

    pub fn to_vec(self) -> Vec<Artifact> {
        self.0
    }
}

impl From<ArtifactBatch> for Vec<Artifact> {
    fn from(val: ArtifactBatch) -> Self {
        val.0
    }
}

impl From<Vec<Artifact>> for ArtifactBatch {
    fn from(value: Vec<Artifact>) -> Self {
        Self(value)
    }
}

pub trait ArtifactClient: Send + Sync + Clone + 'static {
    fn upload_raw(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
        data: Vec<u8>,
    ) -> impl Future<Output = Result<()>> + Send;

    fn download_raw(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
    ) -> impl Future<Output = Result<Vec<u8>>> + Send;

    fn exists(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
    ) -> impl Future<Output = Result<bool>> + Send;

    fn delete(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
    ) -> impl Future<Output = Result<()>> + Send;

    fn delete_batch(
        &self,
        artifacts: &[impl ArtifactId],
        artifact_type: ArtifactType,
    ) -> impl Future<Output = Result<()>> + Send;

    /// Reserve space for an in-flight shard artifact. Default: no-op.
    /// Memory-bounded stores (Redis) override to return a real permit sized
    /// from their memory ceiling; hold it until the consumer deletes the
    /// artifact, then drop to release.
    fn acquire_shard_permit(
        &self,
        _artifact: &impl ArtifactId,
    ) -> impl Future<Output = ShardPermit> + Send {
        async { ShardPermit::noop() }
    }

    fn try_delete(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
    ) -> impl Future<Output = Result<()>> + Send {
        async move {
            if let Err(e) = self.delete(artifact, artifact_type).await {
                tracing::warn!("Failed to delete artifact {}: {:?}", artifact.id(), e);
            }
            Ok(())
        }
    }

    fn try_delete_batch(
        &self,
        artifacts: &[impl ArtifactId],
        artifact_type: ArtifactType,
    ) -> impl Future<Output = Result<()>> + Send {
        async move {
            if let Err(e) = self.delete_batch(artifacts, artifact_type).await {
                tracing::warn!("Failed to delete artifact batch: {:?}", e);
            }
            Ok(())
        }
    }

    fn upload_with_type<T: Serialize + Send + Sync>(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
        item: T,
    ) -> impl Future<Output = Result<()>> + Send {
        async move {
            let data = await_blocking(move || {
                let data = bincode::serialize(&item);
                drop(item);
                data
            })
            .instrument(tracing::trace_span!("serialize"))
            .await
            .unwrap()?;
            self.upload_raw(artifact, artifact_type, data).await
        }
    }

    fn download_with_type<T: DeserializeOwned + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
    ) -> impl Future<Output = Result<T>> + Send {
        async move {
            let bytes = self.download_raw(artifact, artifact_type).await?;
            let deserialized =
                tokio::task::spawn_blocking(move || bincode::deserialize(&bytes)).await??;
            Ok(deserialized)
        }
    }

    // TODO: this should not be a result.
    fn create_artifact(&self) -> Result<Artifact> {
        Ok("artifact".create_type_id::<V7>().to_string().into())
    }

    fn create_artifacts(&self, count: usize) -> Result<ArtifactBatch> {
        Ok((0..count)
            .map(|_| "artifact".create_type_id::<V7>().to_string().into())
            .collect::<Vec<_>>()
            .into())
    }

    /// Returns `true` when this store keeps artifacts in process memory rather than serializing
    /// over a network/disk transport.
    fn is_in_memory(&self) -> bool {
        false
    }

    /// Access the local store when both endpoints can move typed values without serialization.
    fn local_store(&self) -> Option<&InMemoryArtifactClient> {
        None
    }

    /// Upload an owned, cloneable value. In-memory stores retain the typed value directly without
    /// bincode round-tripping; remote stores fall back to [`upload_with_type`](Self::upload_with_type).
    fn upload_owned_with_type<T: Serialize + Clone + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
        item: T,
    ) -> impl Future<Output = Result<()>> + Send {
        self.upload_with_type(artifact, artifact_type, item)
    }

    fn upload_owned<T: Serialize + Clone + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
        item: T,
    ) -> impl Future<Output = Result<()>> + Send {
        self.upload_owned_with_type(artifact, ArtifactType::UnspecifiedArtifactType, item)
    }

    fn upload<T: Serialize + Send + Sync>(
        &self,
        artifact: &impl ArtifactId,
        item: T,
    ) -> impl Future<Output = Result<()>> + Send {
        self.upload_with_type(artifact, ArtifactType::UnspecifiedArtifactType, item)
    }

    fn upload_proof<T: Serialize + Send + Sync>(
        &self,
        artifact: &impl ArtifactId,
        item: T,
    ) -> impl Future<Output = Result<()>> + Send {
        self.upload_with_type(artifact, ArtifactType::Proof, item)
    }

    fn upload_program(
        &self,
        artifact: &impl ArtifactId,
        item: Vec<u8>,
    ) -> impl Future<Output = Result<()>> + Send {
        self.upload_owned_with_type(artifact, ArtifactType::Program, item)
    }

    fn download<T: DeserializeOwned + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
    ) -> impl Future<Output = Result<T>> + Send {
        self.download_with_type(artifact, ArtifactType::UnspecifiedArtifactType)
    }

    /// Consume a single-use artifact, moving it out without cloning when stored in-memory.
    /// Remote/durable artifact stores fall back to [`download`](Self::download).
    fn take_or_download<T: DeserializeOwned + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
    ) -> impl Future<Output = Result<T>> + Send {
        self.download(artifact)
    }

    fn download_program(
        &self,
        artifact: &impl ArtifactId,
    ) -> impl Future<Output = Result<Vec<u8>>> + Send {
        self.download_with_type(artifact, ArtifactType::Program)
    }

    fn download_stdin<T: DeserializeOwned + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
    ) -> impl Future<Output = Result<T>> + Send {
        self.download_with_type(artifact, ArtifactType::Stdin)
    }

    fn download_stdin_bytes(
        &self,
        artifact: &impl ArtifactId,
    ) -> impl Future<Output = Result<Vec<u8>>> + Send {
        self.download_with_type(artifact, ArtifactType::Stdin)
    }

    /// Add task reference for an artifact
    fn add_ref(
        &self,
        _artifact: &impl ArtifactId,
        _task_id: &str,
    ) -> impl Future<Output = Result<()>> + Send {
        // Default implementation does nothing (for non-Redis clients)
        async { Ok(()) }.boxed()
    }

    /// Remove task reference and delete artifact if no references remain
    fn remove_ref(
        &self,
        _artifact: &impl ArtifactId,
        _artifact_type: ArtifactType,
        _task_id: &str,
    ) -> impl Future<Output = Result<bool>> + Send {
        async { Ok(false) }.boxed()
    }
}

/// A proof-scoped index of live in-memory artifacts, shared between the local
/// worker client (which records a proof's artifacts as it submits tasks) and
/// [`InMemoryArtifactClient`] (which drops them as they are deleted). Because the
/// deleter maintains it, it only ever holds artifacts that are still live - so it
/// stays bounded - and `take` returns whatever a proof leaked so it can be freed.
#[derive(Clone, Default)]
pub struct ProofArtifacts(Arc<std::sync::Mutex<ProofArtifactsInner>>);

#[derive(Default)]
struct ProofArtifactsInner {
    by_proof: HashMap<String, HashSet<String>>,
    of_artifact: HashMap<String, String>,
}

impl ProofArtifacts {
    /// Record `artifact` as belonging to `proof`.
    pub fn track(&self, proof: &str, artifact: &str) {
        let mut g = self.0.lock().unwrap();
        g.by_proof.entry(proof.to_owned()).or_default().insert(artifact.to_owned());
        g.of_artifact.insert(artifact.to_owned(), proof.to_owned());
    }

    /// Drop `artifact` from the index (called when it is deleted).
    pub fn untrack(&self, artifact: &str) {
        let mut g = self.0.lock().unwrap();
        if let Some(proof) = g.of_artifact.remove(artifact) {
            if let Some(set) = g.by_proof.get_mut(&proof) {
                set.remove(artifact);
                if set.is_empty() {
                    g.by_proof.remove(&proof);
                }
            }
        }
    }

    /// Remove and return the artifacts still tracked for `proof` (the ones it
    /// leaked - everything else was already deleted and untracked).
    pub fn take(&self, proof: &str) -> HashSet<String> {
        let mut g = self.0.lock().unwrap();
        let ids = g.by_proof.remove(proof).unwrap_or_default();
        for id in &ids {
            g.of_artifact.remove(id);
        }
        ids
    }

    /// Total number of tracked (live) artifacts across all proofs.
    pub fn len(&self) -> usize {
        self.0.lock().unwrap().of_artifact.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone)]
struct TypedArtifact {
    value: Arc<dyn std::any::Any + Send + Sync>,
    clone_fn: fn(&dyn std::any::Any) -> Box<dyn std::any::Any + Send + Sync>,
    serialize_fn: fn(&dyn std::any::Any) -> Result<Vec<u8>>,
}

#[derive(Clone)]
enum StoredArtifact {
    Bytes(Arc<Vec<u8>>),
    Typed(TypedArtifact),
}

#[derive(Clone)]
pub struct InMemoryArtifactClient {
    artifacts: Arc<RwLock<HashMap<String, StoredArtifact>>>,
    refs: Arc<Mutex<HashMap<String, HashSet<String>>>>,
    index: ProofArtifacts,
    shard_permits: Option<Arc<tokio::sync::Semaphore>>,
}

impl fmt::Debug for InMemoryArtifactClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "InMemoryArtifactClient")
    }
}

impl InMemoryArtifactClient {
    pub fn new() -> Self {
        Self::with_index(ProofArtifacts::default())
    }

    /// Create a client whose deletions also prune `index`. Share one index with
    /// the local worker client so a proof's artifacts drop out as they go.
    pub fn with_index(index: ProofArtifacts) -> Self {
        Self {
            artifacts: Arc::new(RwLock::new(HashMap::new())),
            refs: Arc::new(Mutex::new(HashMap::new())),
            index,
            shard_permits: None,
        }
    }

    /// Like [`with_index`](Self::with_index), plus a bounded in-flight shard permit semaphore
    /// to cap peak host memory when task queues are deeper than the worker pool.
    pub fn with_index_and_shard_permits(index: ProofArtifacts, max_inflight_shards: usize) -> Self {
        Self {
            artifacts: Arc::new(RwLock::new(HashMap::new())),
            refs: Arc::new(Mutex::new(HashMap::new())),
            index,
            shard_permits: Some(Arc::new(tokio::sync::Semaphore::new(max_inflight_shards.max(1)))),
        }
    }

    /// Take a typed value only if the stored type matches. Leave other entries intact so
    /// the caller can still use the normal typed or serialized download path.
    pub async fn take_if_typed<T: Clone + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
    ) -> Option<T> {
        let mut artifacts = self.artifacts.write().await;
        let id = artifact.id();
        if !matches!(artifacts.get(id), Some(StoredArtifact::Typed(entry)) if entry.value.is::<T>())
        {
            return None;
        }
        let Some(StoredArtifact::Typed(entry)) = artifacts.remove(id) else {
            unreachable!("typed artifact checked under the same lock");
        };
        drop(artifacts);
        self.index.untrack(id);
        let value = Arc::downcast::<T>(entry.value).expect("checked artifact type");
        Some(Arc::unwrap_or_clone(value))
    }

    async fn stored_entry(&self, artifact: &impl ArtifactId) -> Result<StoredArtifact> {
        let artifacts = self.artifacts.read().await;
        artifacts.get(artifact.id()).cloned().ok_or_else(|| anyhow!("artifact not found"))
    }

    async fn shared_bytes(&self, artifact: &impl ArtifactId) -> Result<Arc<Vec<u8>>> {
        match self.stored_entry(artifact).await? {
            StoredArtifact::Bytes(bytes) => Ok(bytes),
            StoredArtifact::Typed(typed) => {
                let bytes =
                    tokio::task::spawn_blocking(move || (typed.serialize_fn)(typed.value.as_ref()))
                        .await??;
                Ok(Arc::new(bytes))
            }
        }
    }
}

impl Default for InMemoryArtifactClient {
    fn default() -> Self {
        Self::new()
    }
}

impl ArtifactClient for InMemoryArtifactClient {
    fn local_store(&self) -> Option<&InMemoryArtifactClient> {
        Some(self)
    }

    fn is_in_memory(&self) -> bool {
        true
    }

    async fn upload_owned_with_type<T: Serialize + Clone + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
        _artifact_type: ArtifactType,
        item: T,
    ) -> Result<()> {
        fn clone_typed<T: Clone + Send + Sync + 'static>(
            any: &dyn std::any::Any,
        ) -> Box<dyn std::any::Any + Send + Sync> {
            let val = any.downcast_ref::<T>().expect("typed artifact type mismatch");
            Box::new(val.clone())
        }
        fn serialize_typed<T: Serialize + 'static>(any: &dyn std::any::Any) -> Result<Vec<u8>> {
            let val = any.downcast_ref::<T>().expect("typed artifact type mismatch");
            Ok(bincode::serialize(val)?)
        }
        let typed = TypedArtifact {
            value: Arc::new(item),
            clone_fn: clone_typed::<T>,
            serialize_fn: serialize_typed::<T>,
        };
        let mut artifacts = self.artifacts.write().await;
        artifacts.insert(artifact.id().to_string(), StoredArtifact::Typed(typed));
        Ok(())
    }

    async fn upload_raw(
        &self,
        artifact: &impl ArtifactId,
        _artifact_type: ArtifactType,
        data: Vec<u8>,
    ) -> Result<()> {
        let mut artifacts = self.artifacts.write().await;
        artifacts.insert(artifact.id().to_string(), StoredArtifact::Bytes(Arc::new(data)));
        Ok(())
    }

    async fn download_raw(
        &self,
        artifact: &impl ArtifactId,
        _artifact_type: ArtifactType,
    ) -> Result<Vec<u8>> {
        Ok(self.shared_bytes(artifact).await?.as_ref().clone())
    }

    async fn download_with_type<T: DeserializeOwned + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
        _artifact_type: ArtifactType,
    ) -> Result<T> {
        match self.stored_entry(artifact).await? {
            StoredArtifact::Typed(typed) => {
                if typed.value.is::<T>() {
                    let cloned = (typed.clone_fn)(typed.value.as_ref());
                    let val = *cloned.downcast::<T>().expect("typed artifact downcast failed");
                    return Ok(val);
                }
                let bytes =
                    tokio::task::spawn_blocking(move || (typed.serialize_fn)(typed.value.as_ref()))
                        .await??;
                Ok(tokio::task::spawn_blocking(move || bincode::deserialize(&bytes)).await??)
            }
            StoredArtifact::Bytes(bytes) => {
                // Keep the stored bytes alive while decoding, without copying them or holding the lock.
                Ok(tokio::task::spawn_blocking(move || bincode::deserialize(bytes.as_slice()))
                    .await??)
            }
        }
    }

    async fn take_or_download<T: DeserializeOwned + Send + Sync + 'static>(
        &self,
        artifact: &impl ArtifactId,
    ) -> Result<T> {
        let entry = {
            let mut artifacts = self.artifacts.write().await;
            artifacts.remove(artifact.id()).ok_or_else(|| anyhow!("artifact not found"))?
        };
        self.index.untrack(artifact.id());
        match entry {
            StoredArtifact::Typed(typed) => {
                if typed.value.is::<T>() {
                    match Arc::downcast::<T>(typed.value) {
                        Ok(arc_t) => match Arc::try_unwrap(arc_t) {
                            Ok(val) => return Ok(val),
                            Err(arc_t) => {
                                let cloned = (typed.clone_fn)(arc_t.as_ref());
                                return Ok(*cloned
                                    .downcast::<T>()
                                    .expect("typed artifact downcast failed"));
                            }
                        },
                        Err(_) => unreachable!("is::<T>() already verified"),
                    }
                }
                let bytes =
                    tokio::task::spawn_blocking(move || (typed.serialize_fn)(typed.value.as_ref()))
                        .await??;
                Ok(tokio::task::spawn_blocking(move || bincode::deserialize(&bytes)).await??)
            }
            StoredArtifact::Bytes(bytes) => {
                Ok(tokio::task::spawn_blocking(move || bincode::deserialize(bytes.as_slice()))
                    .await??)
            }
        }
    }

    async fn exists(
        &self,
        artifact: &impl ArtifactId,
        _artifact_type: ArtifactType,
    ) -> Result<bool> {
        let artifacts = self.artifacts.read().await;
        Ok(artifacts.contains_key(artifact.id()))
    }

    async fn delete(&self, artifact: &impl ArtifactId, _artifact_type: ArtifactType) -> Result<()> {
        self.artifacts.write().await.remove(artifact.id());
        self.index.untrack(artifact.id());
        Ok(())
    }

    async fn delete_batch(
        &self,
        artifacts: &[impl ArtifactId],
        _artifact_type: ArtifactType,
    ) -> Result<()> {
        // Drop bytes first under the tokio lock, then prune the (independent)
        // proof-artifact index. Splitting the critical sections keeps the tokio
        // write lock from being held while we churn the index's std mutex.
        {
            let mut artifact_map = self.artifacts.write().await;
            for artifact in artifacts {
                artifact_map.remove(artifact.id());
            }
        }
        for artifact in artifacts {
            self.index.untrack(artifact.id());
        }
        Ok(())
    }

    async fn add_ref(&self, artifact: &impl ArtifactId, task_id: &str) -> Result<()> {
        self.refs
            .lock()
            .await
            .entry(artifact.id().to_string())
            .or_default()
            .insert(task_id.to_string());
        Ok(())
    }

    async fn remove_ref(
        &self,
        artifact: &impl ArtifactId,
        artifact_type: ArtifactType,
        task_id: &str,
    ) -> Result<bool> {
        let mut ref_count = 0;
        self.refs.lock().await.entry(artifact.id().to_string()).and_modify(|refs| {
            refs.remove(task_id);
            ref_count = refs.len();
        });
        if ref_count == 0 {
            self.refs.lock().await.remove(artifact.id());
            self.delete(artifact, artifact_type).await?;
            return Ok(true);
        }
        Ok(false)
    }

    async fn acquire_shard_permit(&self, _artifact: &impl ArtifactId) -> ShardPermit {
        match &self.shard_permits {
            Some(sem) => match Arc::clone(sem).acquire_owned().await {
                Ok(permit) => ShardPermit::new(permit),
                Err(_) => ShardPermit::noop(),
            },
            None => ShardPermit::noop(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_memory_artifact_snapshots_survive_replacement_and_deletion() {
        tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(async {
            let client = InMemoryArtifactClient::new();
            let artifact = client.create_artifact().unwrap();
            let original = vec![17u8; 4096];
            client.upload(&artifact, &original).await.unwrap();
            assert_eq!(client.download::<Vec<u8>>(&artifact).await.unwrap(), original);

            let snapshot = client.shared_bytes(&artifact).await.unwrap();
            let mut raw = client
                .download_raw(&artifact, ArtifactType::UnspecifiedArtifactType)
                .await
                .unwrap();
            raw.fill(0);
            assert_eq!(client.download::<Vec<u8>>(&artifact).await.unwrap(), original);

            client.upload(&artifact, vec![23u8; 16]).await.unwrap();
            assert_eq!(client.download::<Vec<u8>>(&artifact).await.unwrap(), vec![23u8; 16]);
            client.delete(&artifact, ArtifactType::UnspecifiedArtifactType).await.unwrap();
            assert!(client.download::<Vec<u8>>(&artifact).await.is_err());
            assert_eq!(bincode::deserialize::<Vec<u8>>(snapshot.as_slice()).unwrap(), original);
        });
    }
}
