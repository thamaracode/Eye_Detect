use crate::config::AppConfig;
use crate::models::JobRecord;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::{RwLock, Semaphore};

/// Shared concurrent application state managed by Tokio & Axum.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    pub jobs: Arc<RwLock<HashMap<String, JobRecord>>>,
    pub worker_permits: Arc<Semaphore>,
}

impl AppState {
    pub fn new(config: AppConfig) -> Self {
        let permits = config.max_concurrent_jobs;
        Self {
            config: Arc::new(config),
            jobs: Arc::new(RwLock::new(HashMap::new())),
            worker_permits: Arc::new(Semaphore::new(permits)),
        }
    }
}
