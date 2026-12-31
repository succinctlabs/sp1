use serde::{Deserialize, Serialize};
use sp1_prover_types::{network_base_types::ProofMode, Artifact, ArtifactType};

use crate::worker::TaskError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControllerInputs {
    pub elf: Artifact,
    pub stdin_artifact: Artifact,
    pub mode: ProofMode,
    pub cycle_limit: Option<u64>,
    pub proof_nonce: Option<Artifact>,
    pub metadata: ControllerInputMetadata,
}

impl ControllerInputs {
    /// Encode these inputs into the positional artifact slice parsed by [`Self::try_from`].
    pub fn into_artifacts(self) -> Result<Vec<Artifact>, TaskError> {
        let mut inputs = vec![
            self.elf,
            self.stdin_artifact,
            Artifact((self.mode as i32).to_string()),
            Artifact(self.cycle_limit.map(|limit| limit.to_string()).unwrap_or_default()),
            self.proof_nonce.unwrap_or_else(|| Artifact(String::new())),
        ];
        if self.metadata != ControllerInputMetadata::default() {
            let metadata = serde_json::to_string(&self.metadata).map_err(|e| {
                TaskError::Fatal(anyhow::anyhow!(
                    "failed to serialize ControllerInputMetadata for inputs[5]: {e}"
                ))
            })?;
            inputs.push(Artifact(metadata));
        }
        Ok(inputs)
    }
}

impl TryFrom<&[String]> for ControllerInputs {
    type Error = TaskError;

    fn try_from(inputs: &[String]) -> Result<Self, Self::Error> {
        let inputs = inputs.iter().map(|x| Artifact(x.clone())).collect::<Vec<_>>();
        Self::try_from(inputs.as_slice())
    }
}

impl TryFrom<&[Artifact]> for ControllerInputs {
    type Error = TaskError;

    fn try_from(inputs: &[Artifact]) -> Result<Self, Self::Error> {
        #[allow(clippy::get_first)]
        let elf = inputs.get(0).cloned().ok_or_else(|| {
            TaskError::Fatal(anyhow::anyhow!("ControllerInputs inputs[0] (elf) is required"))
        })?;
        let stdin_artifact = inputs.get(1).cloned().ok_or_else(|| {
            TaskError::Fatal(anyhow::anyhow!("ControllerInputs inputs[1] (stdin) is required"))
        })?;
        let mode = {
            let input = inputs.get(2).cloned().ok_or_else(|| {
                TaskError::Fatal(anyhow::anyhow!("ControllerInputs inputs[2] (mode) is required"))
            })?;
            let parsed = input.to_id().parse::<i32>().map_err(|e| TaskError::Fatal(e.into()))?;
            ProofMode::try_from(parsed).map_err(|e| TaskError::Fatal(e.into()))?
        };
        let cycle_limit = inputs.get(3).and_then(|a| a.clone().to_id().parse::<u64>().ok());
        let proof_nonce = match inputs.get(4) {
            Some(Artifact(s)) if !s.is_empty() => Some(Artifact(s.clone())),
            _ => None,
        };
        let metadata = match inputs.get(5) {
            Some(Artifact(s)) if !s.is_empty() => serde_json::from_str(s),
            _ => Ok(Default::default()),
        }
        .map_err(|e| {
            TaskError::Fatal(anyhow::anyhow!(
                "failed to deserialize ControllerTaskMetadata from inputs[5]: {e}"
            ))
        })?;
        Ok(Self { elf, stdin_artifact, mode, cycle_limit, proof_nonce, metadata })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ControllerInputMetadata {
    #[serde(default)]
    pub stdin_private: bool,
    // TODO: Consider moving cycle_limit and other fields in here in the future
}

impl ControllerInputMetadata {
    pub fn stdin_artifact_type(&self) -> ArtifactType {
        if self.stdin_private {
            ArtifactType::PrivateStdin
        } else {
            ArtifactType::Stdin
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controller_inputs_round_trip() {
        let cases = [
            (
                "defaults (no cycle limit, no proof nonce)",
                ControllerInputs {
                    elf: Artifact::from("elf-id".to_string()),
                    stdin_artifact: Artifact::from("stdin-id".to_string()),
                    mode: ProofMode::Compressed,
                    cycle_limit: None,
                    proof_nonce: None,
                    metadata: ControllerInputMetadata::default(),
                },
            ),
            (
                "proof nonce without cycle limit",
                ControllerInputs {
                    elf: Artifact::from("elf-id".to_string()),
                    stdin_artifact: Artifact::from("stdin-id".to_string()),
                    mode: ProofMode::Groth16,
                    cycle_limit: None,
                    proof_nonce: Some(Artifact::from("nonce-id".to_string())),
                    metadata: ControllerInputMetadata::default(),
                },
            ),
            (
                "cycle limit and proof nonce",
                ControllerInputs {
                    elf: Artifact::from("elf-id".to_string()),
                    stdin_artifact: Artifact::from("stdin-id".to_string()),
                    mode: ProofMode::Core,
                    cycle_limit: Some(1_000_000),
                    proof_nonce: Some(Artifact::from("nonce-id".to_string())),
                    metadata: ControllerInputMetadata::default(),
                },
            ),
            (
                "cycle limit and private stdin metadata without proof nonce",
                ControllerInputs {
                    elf: Artifact::from("elf-id".to_string()),
                    stdin_artifact: Artifact::from("stdin-id".to_string()),
                    mode: ProofMode::Plonk,
                    cycle_limit: Some(500),
                    proof_nonce: None,
                    metadata: ControllerInputMetadata { stdin_private: true },
                },
            ),
        ];

        for (label, expected) in cases {
            let artifacts = expected.clone().into_artifacts().unwrap();
            assert_eq!(
                artifacts[3].0,
                expected.cycle_limit.map(|l| l.to_string()).unwrap_or_default(),
                "{label}: inputs[3] should hold cycle_limit"
            );
            assert_eq!(
                artifacts[4].0,
                expected.proof_nonce.as_ref().map(|a| a.0.as_str()).unwrap_or(""),
                "{label}: inputs[4] should hold proof_nonce"
            );

            let from_artifacts = ControllerInputs::try_from(artifacts.as_slice()).unwrap();
            assert_eq!(from_artifacts, expected, "{label}: &[Artifact] round-trip");

            let strings: Vec<String> = artifacts.into_iter().map(Artifact::to_id).collect();
            let from_strings = ControllerInputs::try_from(strings.as_slice()).unwrap();
            assert_eq!(from_strings, expected, "{label}: &[String] round-trip");
        }
    }
}
