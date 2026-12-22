use crate::BenchEntry;
use reqwest::Client;
use serde_json::json;
use std::{collections::BTreeMap, fmt::Write};

pub fn post_to_github_pr_sync(
    owner: &str,
    repo: &str,
    pr_number: &str,
    token: &str,
    message: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(post_to_github_pr(owner, repo, pr_number, token, message))
}

/// Posts the provided message on the provided PR on Github.
pub async fn post_to_github_pr(
    owner: &str,
    repo: &str,
    pr_number: &str,
    token: &str,
    message: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new();
    let base_url = format!("https://api.github.com/repos/{owner}/{repo}");

    // Get all comments on the PR.
    let comments_url = format!("{base_url}/issues/{pr_number}/comments");
    let comments_response = client
        .get(&comments_url)
        .header("Authorization", format!("token {token}"))
        .header("User-Agent", "sp1-perf-bot")
        .send()
        .await?;

    let comments: Vec<serde_json::Value> = comments_response.json().await?;

    // Look for an existing comment from our bot.
    let bot_comment = comments.iter().find(|comment| {
        comment["user"]["login"]
            .as_str()
            .map(|login| login == "github-actions[bot]")
            .unwrap_or(false)
    });

    if let Some(existing_comment) = bot_comment {
        // Update the existing comment.
        let comment_url = existing_comment["url"].as_str().unwrap();
        let response = client
            .patch(comment_url)
            .header("Authorization", format!("token {token}"))
            .header("User-Agent", "sp1-perf-bot")
            .json(&json!({
                "body": message
            }))
            .send()
            .await?;

        if !response.status().is_success() {
            return Err(format!("Failed to update comment: {:?}", response.text().await?).into());
        }
    } else {
        // Create a new comment.
        let response = client
            .post(&comments_url)
            .header("Authorization", format!("token {token}"))
            .header("User-Agent", "sp1-perf-bot")
            .json(&json!({
                "body": message
            }))
            .send()
            .await?;

        if !response.status().is_success() {
            return Err(format!("Failed to post comment: {:?}", response.text().await?).into());
        }
    }

    Ok(())
}

fn valid_sha256(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn cycle_diff(old: &BenchEntry, new: &BenchEntry) -> String {
    let (Some(old_run), Some(new_run)) = (&old.benchmark, &new.benchmark) else {
        return "Input unknown".into();
    };
    if !old_run.input_sha256.eq_ignore_ascii_case(&new_run.input_sha256) {
        return "Inputs differ".into();
    }
    if old.cycles == 0 {
        return "Zero baseline".into();
    }

    let delta = i128::from(new.cycles) - i128::from(old.cycles);
    let percent = delta as f64 / old.cycles as f64 * 100.0;
    format!("{delta:+} ({percent:+.4}%)")
}

/// Compare cycle counts only for tests with matching guest inputs.
pub fn pretty_comparison(
    old: Vec<BenchEntry>,
    new: Vec<BenchEntry>,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut pairs = BTreeMap::new();
    for (side, entries) in [&old, &new].into_iter().enumerate() {
        for entry in entries {
            if let Some(run) = &entry.benchmark {
                if !valid_sha256(&run.input_sha256) || !valid_sha256(&run.elf_sha256) {
                    return Err(format!("Invalid SHA-256 digest for {}", entry.name).into());
                }
            }
            let pair = pairs.entry(&entry.name).or_insert([None; 2]);
            if pair[side].replace(entry).is_some() {
                let source = ["old", "new"][side];
                return Err(
                    format!("Duplicate benchmark in {source} results: {}", entry.name).into()
                );
            }
        }
    }

    let mut output = String::from("| Test | Old | New | Diff |\n| --- | ---: | ---: | ---: |\n");
    for (name, pair) in pairs {
        match pair {
            [Some(old), Some(new)] => {
                let diff = cycle_diff(old, new);
                writeln!(output, "| {name} | {} | {} | {diff} |", old.cycles, new.cycles)?;
            }
            [Some(old), None] => writeln!(output, "| {name} | {} | — | Removed |", old.cycles)?,
            [None, Some(new)] => writeln!(output, "| {name} | — | {} | Added |", new.cycles)?,
            [None, None] => unreachable!("each test came from at least one run"),
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Benchmark;

    fn entry(name: &str, cycles: u64) -> BenchEntry {
        BenchEntry {
            name: name.into(),
            cycles,
            benchmark: Some(Benchmark {
                seed: 42,
                input_sha256: "a".repeat(64),
                elf_sha256: "b".repeat(64),
            }),
        }
    }

    #[test]
    fn compares_identical_inputs_even_when_the_elf_changes() {
        let old = vec![entry("slower", 100), entry("faster", 80)];
        let mut faster = entry("faster", 60);
        let run = faster.benchmark.as_mut().unwrap();
        run.elf_sha256 = "c".repeat(64);
        run.seed = 43;
        let new = vec![faster, entry("slower", 120)];

        let output = pretty_comparison(old, new).unwrap();
        assert_eq!(
            output.lines().skip(2).collect::<Vec<_>>(),
            ["| faster | 80 | 60 | -20 (-25.0000%) |", "| slower | 100 | 120 | +20 (+20.0000%) |"]
        );
    }

    #[test]
    fn keeps_the_exact_cycle_change_for_large_counts() {
        let old = entry("large", u64::MAX);
        let new = entry("large", 0);
        assert_eq!(cycle_diff(&old, &new), format!("-{} (-100.0000%)", u64::MAX));
    }

    #[test]
    fn explains_why_a_percentage_is_unavailable() {
        let old = vec![entry("removed", 10), entry("changed", 20), entry("zero", 0)];
        let mut changed = entry("changed", 30);
        changed.benchmark.as_mut().unwrap().input_sha256 = "d".repeat(64);
        let new = vec![changed, entry("zero", 10), entry("added", 40)];

        let output = pretty_comparison(old, new).unwrap();
        assert_eq!(
            output.lines().skip(2).collect::<Vec<_>>(),
            [
                "| added | — | 40 | Added |",
                "| changed | 20 | 30 | Inputs differ |",
                "| removed | 10 | — | Removed |",
                "| zero | 0 | 10 | Zero baseline |",
            ]
        );
    }

    #[test]
    fn historical_measurements_cannot_establish_equal_inputs() {
        let historical =
            || serde_json::from_str::<BenchEntry>(r#"{"name":"test","cycles":10}"#).unwrap();
        for new in [entry("test", 20), historical()] {
            let output = pretty_comparison(vec![historical()], vec![new]).unwrap();
            assert!(output.contains("Input unknown"));
            assert!(!output.contains('%'));
        }
    }

    #[test]
    fn rejects_duplicate_names_on_either_side() {
        let duplicates = || vec![entry("same", 10), entry("same", 20)];
        assert!(pretty_comparison(duplicates(), vec![]).is_err());
        assert!(pretty_comparison(vec![], duplicates()).is_err());
    }

    #[test]
    fn rejects_malformed_digests() {
        let mut old = entry("test", 10);
        old.benchmark.as_mut().unwrap().input_sha256.clear();
        assert!(pretty_comparison(vec![old], vec![]).is_err());

        let mut new = entry("test", 20);
        new.benchmark.as_mut().unwrap().elf_sha256 = "z".repeat(64);
        assert!(pretty_comparison(vec![], vec![new]).is_err());
    }
}
