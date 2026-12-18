//! # Network Signer
//!
//! Local private keys are supported by `network-core`. The `network` and `aws-kms` features also
//! support AWS KMS signing.

use std::sync::Arc;

use alloy_primitives::Address;
use alloy_signer::{Signature, Signer, SignerSync};
#[cfg(feature = "aws-kms")]
use alloy_signer_aws::{AwsSigner, AwsSignerError};
use alloy_signer_local::{LocalSignerError, PrivateKeySigner};
#[cfg(feature = "aws-kms")]
use aws_sdk_kms::error::DisplayErrorContext;

/// Wrapper for AWS KMS errors with detailed formatting.
#[cfg(feature = "aws-kms")]
#[derive(Debug)]
pub struct AwsKmsError(pub Box<AwsSignerError>);

#[cfg(feature = "aws-kms")]
impl std::fmt::Display for AwsKmsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.as_ref() {
            AwsSignerError::Sign(sdk_error) => {
                write!(f, "AWS KMS signing failed: {}", DisplayErrorContext(sdk_error))
            }
            AwsSignerError::GetPublicKey(sdk_error) => {
                write!(f, "AWS KMS GetPublicKey failed: {}", DisplayErrorContext(sdk_error))
            }
            other => write!(f, "AWS KMS error: {other}"),
        }
    }
}

#[cfg(feature = "aws-kms")]
impl std::error::Error for AwsKmsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}

#[cfg(feature = "aws-kms")]
impl From<Box<AwsSignerError>> for AwsKmsError {
    fn from(err: Box<AwsSignerError>) -> Self {
        AwsKmsError(err)
    }
}

/// Errors that can occur when using the network signer.
#[derive(Debug, thiserror::Error)]
pub enum NetworkSignerError {
    /// An error occurred while using the AWS KMS signer.
    #[cfg(feature = "aws-kms")]
    #[error(transparent)]
    AwsKms(#[from] AwsKmsError),

    /// An error occurred while using the local signer.
    #[error("Local signer error: {0}")]
    Local(#[from] LocalSignerError),

    /// An error occurred while parsing the private key.
    #[error("Parse error: {0}")]
    Parse(String),

    /// An error occurred while signing the message.
    #[error("Signing error: {0}")]
    Signing(#[from] alloy_signer::Error),

    /// An error occurred while parsing the KMS ARN.
    #[cfg(feature = "aws-kms")]
    #[error("Invalid KMS ARN format: {0}")]
    InvalidKmsArn(String),
}

/// Unified signer for local private keys and optional AWS KMS support.
#[derive(Clone, Debug)]
pub enum NetworkSigner {
    /// Local private key signer.
    Local(PrivateKeySigner),
    /// AWS KMS signer.
    #[cfg(feature = "aws-kms")]
    Aws(AwsSigner),
}

impl NetworkSigner {
    /// Create a local signer from a private key string.
    pub fn local(private_key: &str) -> Result<Self, NetworkSignerError> {
        let signer = private_key
            .parse::<PrivateKeySigner>()
            .map_err(|e| NetworkSignerError::Parse(e.to_string()))?;
        Ok(NetworkSigner::Local(signer))
    }

    /// Create an AWS KMS signer with automatic region detection from the KMS ARN.
    ///
    /// Available with `aws-kms`, which is included in `network`.
    #[cfg(feature = "aws-kms")]
    pub async fn aws_kms(key_id: &str) -> Result<Self, NetworkSignerError> {
        // Extract the region.
        let region = extract_region_from_kms_arn(key_id)?;

        // Create KMS client with the extracted region.
        let config = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .region(aws_config::Region::new(region))
            .load()
            .await;
        let kms_client = aws_sdk_kms::Client::new(&config);

        let signer = AwsSigner::new(kms_client, key_id.to_string(), None)
            .await
            .map_err(|e| AwsKmsError(Box::new(e)))?;
        Ok(NetworkSigner::Aws(signer))
    }

    /// Get the address of the signer.
    #[must_use]
    pub fn address(&self) -> Address {
        match self {
            NetworkSigner::Local(signer) => Signer::address(signer),
            #[cfg(feature = "aws-kms")]
            NetworkSigner::Aws(signer) => Signer::address(signer),
        }
    }

    /// Sign an arbitrary message per EIP-191.
    pub async fn sign_message(&self, message: &[u8]) -> Result<Signature, NetworkSignerError> {
        match self {
            NetworkSigner::Local(signer) => {
                signer.sign_message_sync(message).map_err(NetworkSignerError::Signing)
            }
            #[cfg(feature = "aws-kms")]
            NetworkSigner::Aws(signer) => {
                signer.sign_message(message).await.map_err(NetworkSignerError::Signing)
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum SignerSource {
    Existing(NetworkSigner),
    Dynamic(Arc<dyn Signer + Send + Sync>),
}

impl From<NetworkSigner> for SignerSource {
    fn from(signer: NetworkSigner) -> Self {
        Self::Existing(signer)
    }
}

impl SignerSource {
    #[must_use]
    pub(crate) fn address(&self) -> Address {
        match self {
            Self::Existing(signer) => signer.address(),
            Self::Dynamic(signer) => signer.address(),
        }
    }

    pub(crate) async fn sign_message(
        &self,
        message: &[u8],
    ) -> Result<Signature, NetworkSignerError> {
        match self {
            Self::Existing(signer) => signer.sign_message(message).await,
            Self::Dynamic(signer) => {
                signer.sign_message(message).await.map_err(NetworkSignerError::Signing)
            }
        }
    }
}

impl From<String> for NetworkSigner {
    fn from(private_key: String) -> Self {
        NetworkSigner::local(&private_key).expect("Failed to parse private key")
    }
}

impl From<&str> for NetworkSigner {
    fn from(private_key: &str) -> Self {
        NetworkSigner::local(private_key).expect("Failed to parse private key")
    }
}

/// Extract AWS region from a KMS ARN-formatted string.
#[cfg(feature = "aws-kms")]
fn extract_region_from_kms_arn(arn: &str) -> Result<String, NetworkSignerError> {
    let parts: Vec<&str> = arn.split(':').collect();
    if parts.len() < 6 || parts[0] != "arn" || parts[1] != "aws" || parts[2] != "kms" {
        return Err(NetworkSignerError::InvalidKmsArn(format!(
            "Expected format: arn:aws:kms:REGION:account:key/key-id, got: {arn}"
        )));
    }
    Ok(parts[3].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn local_signer_signs_message() {
        let signer = NetworkSigner::local(
            "0000000000000000000000000000000000000000000000000000000000000001",
        )
        .unwrap();
        let message = b"SP1 network request";

        let signature = signer.sign_message(message).await.unwrap();

        assert_eq!(signature.recover_address_from_msg(message).unwrap(), signer.address());
    }

    #[cfg(feature = "network")]
    #[tokio::test]
    async fn network_feature_includes_kms_signer() {
        let result = NetworkSigner::aws_kms("not-an-arn").await;

        assert!(matches!(result, Err(NetworkSignerError::InvalidKmsArn(_))));
    }
}
