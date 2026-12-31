use gaze3d_server::config::AppConfig;
use gaze3d_server::routes::build_router;
use gaze3d_server::state::AppState;
use std::net::SocketAddr;
use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("gaze3d_server=info,tower_http=info")),
        )
        .init();

    let config = AppConfig::from_env();
    tokio::fs::create_dir_all(&config.upload_dir).await?;
    tokio::fs::create_dir_all(&config.output_dir).await?;

    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    info!(
        addr = %addr,
        root = %config.project_root.display(),
        max_jobs = config.max_concurrent_jobs,
        "Starting GAZE 3D Studio (Rust/Axum)"
    );

    let state = AppState::new(config);
    let app = build_router(state);

    let listener = TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    info!("Server shut down cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("Received Ctrl+C, draining active connections...");
}
