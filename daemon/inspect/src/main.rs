use anyhow::Result;
use clap::Parser;
use snapshotd_inspect::cli::{self, InspectArgs};

#[derive(Parser)]
#[command(
    name = "snapshotd-inspect",
    about = "Inspect snapshotd CRIU + CUDA checkpoints"
)]
struct Cli {
    #[command(flatten)]
    args: InspectArgs,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    cli::run(cli.args).await
}
