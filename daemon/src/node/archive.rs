//! Bounded GNU tar output shared by runtime and compilation-cache archives.
use std::path::Path;
use std::process::Stdio;

use anyhow::{Context, Result, ensure};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

pub async fn capture(mut command: Command, archive: &Path, budget: u64) -> Result<()> {
    let mut child = command.stdout(Stdio::piped()).kill_on_drop(true).spawn()?;
    let mut input = child
        .stdout
        .take()
        .context("tar stdout")?
        .take(budget.saturating_add(1));
    let mut output = tokio::fs::File::create(archive).await?;
    let copied = tokio::io::copy(&mut input, &mut output).await?;
    if copied > budget {
        child.kill().await?;
        anyhow::bail!("archive exceeded checkpoint byte budget {budget}");
    }
    ensure!(
        child.wait().await?.success(),
        "archive checkpoint files failed"
    );
    output.flush().await?;
    Ok(())
}
